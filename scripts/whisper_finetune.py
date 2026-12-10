"""Fine-tune Whisper-small on the official train split, for ASR (--task transcribe) or E2E speech translation
(--task translate). One script for both (D-004). Seq2SeqTrainer; dev is used for checkpoint selection, test is never
touched here (score the result afterwards with scripts/whisper_infer.py --split test).

Usage (GPU needed):
    # 1. timing run: a few steps, tiny dev subset, to read sec/step and the projected time per epoch
    python scripts/whisper_finetune.py --task transcribe --output-dir /content/drive/MyDrive/TEDxTN/asr_timing \\
        --max-steps 60 --eval-steps 30 --save-steps 30 --eval-limit 64
    # 2. the real run; re-running the same command resumes from the last checkpoint
    python scripts/whisper_finetune.py --task transcribe --output-dir /content/drive/MyDrive/TEDxTN/asr_ft \\
        --max-steps <N>

Output folder: checkpoint-*/ (at most --save-total-limit, the best one is never deleted), eval_predictions/step-N.csv
(dev predictions of every evaluation), config.json, timing.json, log_history.json, summary.json and best/ (best
model + processor, ready for `whisper_infer.py --model <output-dir>/best`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from src import runs, whisper  # noqa: E402
from src.segments import TASKS, WHISPER_MAX_LABEL_TOKENS, load_segments, train_filter_mask  # noqa: E402

# --------------------------------------------------------------------------- #
# THE RECIPE: defaults agreed 2026-12-06 (D-007). Every entry is a command-line flag (--learning-rate etc.).
# --------------------------------------------------------------------------- #
RECIPE = {
    "model": whisper.DEFAULT_MODEL,
    "language": whisper.DEFAULT_LANGUAGE,
    "learning_rate": 1e-5,          # linear decay to 0 over max_steps
    "warmup_steps": 100,
    "train_batch_size": 16,         # per device; effective batch = 16 x 2 = 32
    "gradient_accumulation_steps": 2,
    "eval_batch_size": 16,
    "gradient_checkpointing": True,
    "eval_steps": 250,              # eval on the FULL dev split, greedy
    "save_steps": 250,
    "save_total_limit": 2,          # newest + best are never deleted; ~2.9 GB each (model + optimizer)
    "logging_steps": 25,
    "gen_max_new_tokens": 225,      # same as whisper_infer.py, so dev numbers match the inference script
    "seed": 42,
    "num_workers": 2,
}
# dev metric used to pick the best checkpoint: (name returned by DevEvaluator, higher is better)
BEST_METRIC = {"transcribe": ("wer_norm", False), "translate": ("bleu_ours", True)}


class DevEvaluator:
    """compute_metrics for the Trainer: decode, save the dev predictions, score them with src.scoring.

    The Trainer predicts the dev set in order, so prediction i belongs to dev row i. References are the raw official
    texts from the dataset (not decoded labels). The same `runs.score_predictions` is used by whisper_infer.py.
    """

    def __init__(self, dev, tokenizer, task: str, output_dir: Path):
        self.dev, self.tokenizer, self.task = dev, tokenizer, task
        self.out_dir = output_dir / "eval_predictions"
        self.trainer = None   # set after the Trainer exists, to read the current step

    def __call__(self, eval_pred) -> dict:
        ids = np.asarray(eval_pred.predictions)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        ids = np.where(ids < 0, pad_id, ids)
        hyps = [h.strip() for h in self.tokenizer.batch_decode(ids, skip_special_tokens=True)]
        if len(hyps) != len(self.dev):
            raise RuntimeError(f"{len(hyps)} predictions for {len(self.dev)} dev segments")
        preds = runs.predictions_frame(self.dev.df, hyps)
        runs.write_predictions(preds, self.out_dir / f"step-{self.trainer.state.global_step}.csv")
        scores = runs.score_predictions(preds, self.task)["scores"]
        if self.task == "transcribe":
            a = scores["asr"]
            return {"wer_norm": a["normalized"]["wer"], "cer_norm": a["normalized"]["cer"],
                    "wer_raw": a["raw"]["wer"], "cer_raw": a["raw"]["cer"], "n_empty_hyp": scores["n_empty_hyp"]}
        b = scores["bleu"]
        return {"bleu_ours": b["ours"]["bleu"], "bleu_paper": b["paper"]["bleu"], "chrf_ours": b["ours"]["chrf"],
                "n_empty_hyp": scores["n_empty_hyp"]}


class StepTimer(TrainerCallback):
    """Seconds per optimizer step, measured between steps and skipping the ones that include an eval or a save."""

    def __init__(self) -> None:
        self.last: float | None = None
        self.skip_next = False
        self.durations: list[float] = []

    def on_step_end(self, args, state, control, **kwargs):
        now = time.monotonic()
        if self.last is not None and not self.skip_next:
            self.durations.append(now - self.last)
        self.skip_next = False
        self.last = now

    def on_evaluate(self, args, state, control, **kwargs):
        self.skip_next = True

    def on_save(self, args, state, control, **kwargs):
        self.skip_next = True

    def summary(self, steps_per_epoch: int, max_steps: int) -> dict:
        d = self.durations[3:] or self.durations   # the first steps include warm-up
        if not d:
            return {"n_timed_steps": 0}
        sec = float(np.mean(d))
        return {"n_timed_steps": len(d), "sec_per_step": round(sec, 3), "steps_per_epoch": steps_per_epoch,
                "hours_per_epoch": round(sec * steps_per_epoch / 3600, 2),
                "hours_for_max_steps": round(sec * max_steps / 3600, 2),
                "note": "excludes evaluation and checkpoint-saving time"}


def pick_resume_checkpoint(output_dir: Path, mode: str, hub_model_id: str | None) -> str | None:
    """`auto`: continue from the newest checkpoint in output_dir (or from the hub's last-checkpoint if there is none
    and we push to the hub). `none`: start fresh, but only if output_dir has no checkpoint (never overwrite)."""
    last = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if mode == "none":
        if last is not None:
            raise SystemExit(f"{output_dir} already has checkpoints (latest: {last}). "
                             "Use --resume auto to continue it, or a different --output-dir.")
        return None
    if last is None and hub_model_id:
        try:
            from huggingface_hub import snapshot_download

            snapshot_download(hub_model_id, allow_patterns=["last-checkpoint/*"], local_dir=output_dir)
            if (output_dir / "last-checkpoint" / "trainer_state.json").exists():
                last = str(output_dir / "last-checkpoint")
                print(f"resuming from the hub checkpoint of {hub_model_id}")
        except Exception as e:   # no repo / no checkpoint yet: start fresh
            print(f"no hub checkpoint to resume from ({type(e).__name__}); starting fresh")
    return last


def parse_args() -> argparse.Namespace:
    r = RECIPE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--output-dir", type=Path, required=True, help="on Colab/Kaggle: a folder on Drive / /kaggle/working")
    ap.add_argument("--max-steps", type=int, required=True, help="no default: set it after the timing run")
    ap.add_argument("--model", default=r["model"])
    ap.add_argument("--language", default=r["language"])
    ap.add_argument("--learning-rate", type=float, default=r["learning_rate"])
    ap.add_argument("--warmup-steps", type=int, default=r["warmup_steps"])
    ap.add_argument("--train-batch-size", type=int, default=r["train_batch_size"])
    ap.add_argument("--gradient-accumulation-steps", type=int, default=r["gradient_accumulation_steps"])
    ap.add_argument("--eval-batch-size", type=int, default=r["eval_batch_size"])
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=r["gradient_checkpointing"])
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--eval-steps", type=int, default=r["eval_steps"])
    ap.add_argument("--save-steps", type=int, default=r["save_steps"])
    ap.add_argument("--save-total-limit", type=int, default=r["save_total_limit"])
    ap.add_argument("--logging-steps", type=int, default=r["logging_steps"])
    ap.add_argument("--gen-max-new-tokens", type=int, default=r["gen_max_new_tokens"])
    ap.add_argument("--seed", type=int, default=r["seed"])
    ap.add_argument("--num-workers", type=int, default=r["num_workers"])
    ap.add_argument("--resume", choices=("auto", "none"), default="auto")
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="evaluate on the first N dev segments only (timing/smoke runs; recorded; do not use for real runs)")
    ap.add_argument("--train-limit", type=int, default=None, help="train on the first N kept segments only (smoke test)")
    ap.add_argument("--push-to-hub", action="store_true",
                    help="private repo, hub_strategy=checkpoint; token from the HF_TOKEN environment variable")
    ap.add_argument("--hub-model-id", default=None, help="e.g. <user>/tedxtn-whisper-small-asr")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t_start = time.monotonic()
    output_dir = args.output_dir.resolve()   # absolute, so the Trainer's best-checkpoint path always matches
    if args.save_steps != args.eval_steps:
        # the best checkpoint can only be kept if every evaluated step is also a saved step
        raise SystemExit("--save-steps must equal --eval-steps")
    if args.max_steps % args.eval_steps:
        print(f"WARNING: --max-steps {args.max_steps} is not a multiple of --eval-steps {args.eval_steps}; "
              "the last steps are saved but not evaluated")
    if args.push_to_hub and not (args.hub_model_id and os.environ.get("HF_TOKEN")):
        raise SystemExit("--push-to-hub needs --hub-model-id and the HF_TOKEN environment variable")
    if args.eval_limit:
        print(f"WARNING: --eval-limit {args.eval_limit}: best-checkpoint selection uses a dev SUBSET")

    resume = pick_resume_checkpoint(output_dir, args.resume, args.hub_model_id if args.push_to_hub else None)
    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 == "auto" else args.fp16 == "on"
    if fp16 and not use_cuda:
        raise SystemExit("--fp16 on needs a CUDA GPU")
    whisper.set_seed(args.seed)

    processor = whisper.load_processor(args.model, args.language, args.task)
    model = whisper.load_model(args.model, args.language, args.task, num_beams=1,
                               max_new_tokens=args.gen_max_new_tokens)

    # ---- data: official splits as-is; filters apply to train only ----
    train_all = load_segments("train", args.task)
    lengths = whisper.label_lengths(processor.tokenizer, train_all.df["text"].tolist())
    keep, filter_counts = train_filter_mask(train_all.df["duration"], lengths)
    train = train_all.subset(np.flatnonzero(keep)).head(args.train_limit)
    dev = load_segments("dev", args.task)
    dev_max_label = max(whisper.label_lengths(processor.tokenizer, dev.df["text"].tolist()))
    if dev_max_label > WHISPER_MAX_LABEL_TOKENS:
        raise SystemExit(f"a dev label has {dev_max_label} tokens > {WHISPER_MAX_LABEL_TOKENS}; dev is never filtered")
    dev_eval = dev.head(args.eval_limit)
    print(f"train: {len(train)} segments (filters: {filter_counts}); dev eval: {len(dev_eval)} of {len(dev)}")
    if train_all.report.n_official_without_audio:
        print(f"WARNING: {train_all.report.n_official_without_audio} official train segments have no audio")

    # ---- trainer ----
    metric, greater_is_better = BEST_METRIC[args.task]
    steps_per_epoch = math.ceil(len(train) / (args.train_batch_size * args.gradient_accumulation_steps))
    print(f"steps per epoch: {steps_per_epoch}; max_steps {args.max_steps} = {args.max_steps / steps_per_epoch:.2f} epochs")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_steps,
        per_device_train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_eval_batch_size=args.eval_batch_size,
        fp16=fp16,
        activation_checkpointing=args.gradient_checkpointing,   # transformers 5 name of gradient_checkpointing
        use_cache=False,   # no KV cache while training; generation turns it back on through generation_config
        eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        logging_steps=args.logging_steps,
        predict_with_generate=True,   # decoding settings come from model.generation_config (see whisper.load_model)
        metric_for_best_model=metric, greater_is_better=greater_is_better, load_best_model_at_end=True,
        seed=args.seed, dataloader_num_workers=args.num_workers,
        remove_unused_columns=False, report_to="none",
        push_to_hub=args.push_to_hub, hub_model_id=args.hub_model_id, hub_strategy="checkpoint",
        hub_private_repo=True,   # no hub_token argument: it would be pickled into training_args.bin
    )
    evaluator = DevEvaluator(dev_eval, processor.tokenizer, args.task, output_dir)
    timer = StepTimer()
    collator = whisper.SpeechCollator(processor, model.config.decoder_start_token_id)
    trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=dev_eval,
                             data_collator=collator, processing_class=processor, compute_metrics=evaluator,
                             callbacks=[timer])
    evaluator.trainer = trainer

    # ---- config.json (a resumed run keeps the original and adds its own file) ----
    output_dir.mkdir(parents=True, exist_ok=True)
    config = runs.base_config(
        vars(args), model=args.model, model_commit=whisper.resolved_commit(args.model), task=args.task,
        language=args.language, decoding=whisper.generation_params(model), fp16=fp16, seed=args.seed,
        best_metric={"name": metric, "greater_is_better": greater_is_better},
        recipe_defaults=RECIPE, training_args=json.loads(training_args.to_json_string()),
        data={"train": train_all.report.as_dict(), "train_filters": filter_counts, "n_train_used": len(train),
              "dev": dev.report.as_dict(), "n_dev_eval": len(dev_eval), "eval_limit": args.eval_limit,
              "train_limit": args.train_limit},
        steps_per_epoch=steps_per_epoch, resumed_from=resume, **whisper.device_info())
    config_path = output_dir / "config.json"
    if config_path.exists():
        config_path = output_dir / f"config_resume_{runs.utc_now().replace(':', '')}.json"
    runs.write_json(config_path, config)

    trainer.train(resume_from_checkpoint=resume)

    # ---- after training: the Trainer has reloaded the best checkpoint (load_best_model_at_end) ----
    trainer.save_model(str(output_dir / "best"))
    processor.save_pretrained(output_dir / "best")
    state = trainer.state
    runs.write_json(output_dir / "log_history.json", state.log_history)
    timing = timer.summary(steps_per_epoch, args.max_steps)
    runs.write_json(output_dir / "timing.json", timing)
    runs.write_json(output_dir / "summary.json", runs.finish_config({
        "global_step": state.global_step, "best_model_checkpoint": state.best_model_checkpoint,
        "best_metric": {"name": metric, "value": state.best_metric}, "timing": timing}, t_start))
    print(f"\ndone: step {state.global_step}, best dev {metric} = {state.best_metric} at {state.best_model_checkpoint}")
    print(f"timing: {timing}")
    print(f"best model saved to {output_dir / 'best'}")


if __name__ == "__main__":
    main()

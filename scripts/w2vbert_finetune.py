"""Fine-tune w2v-BERT 2.0 + CTC (characters) on the official train split for ASR (D-013). Dev is used for checkpoint
selection (normalized WER of greedy CTC decoding); test is never touched here (score the result afterwards with
scripts/ctc_infer.py --split test).

Usage (GPU needed; the agreed recipe is 2 x T4 with DDP: 8 per device x 2 GPUs x 2 accumulation = 32):
    torchrun --nproc_per_node 2 scripts/w2vbert_finetune.py --output-dir /kaggle/working/runs/w2vbert_ft
    python scripts/w2vbert_finetune.py --output-dir runs/w2vbert_ft --gradient-accumulation-steps 4   # 1 GPU, same batch

Not resumable: the output folder must not hold checkpoints (use --overwrite to delete an earlier run there).

Output folder: checkpoint-*/ (model only, at most --save-total-limit; the best one is never deleted),
eval_predictions/step-N.csv (dev predictions of every evaluation), vocab.json, config.json, timing.json,
log_history.json, summary.json and best/ (best model + processor, ready for `ctc_infer.py --model <output-dir>/best`).
Only the main process writes files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import Trainer, TrainerCallback, TrainingArguments  # noqa: E402
from transformers.trainer_pt_utils import LengthGroupedSampler  # noqa: E402
from transformers.trainer_utils import get_last_checkpoint  # noqa: E402

from src import ctc, runs, whisper  # noqa: E402
from src.segments import load_segments, train_filter_mask  # noqa: E402

# --------------------------------------------------------------------------- #
# THE RECIPE: defaults agreed in D-013. Every entry is a command-line flag (--learning-rate etc.).
# --------------------------------------------------------------------------- #
RECIPE = {
    "model": ctc.DEFAULT_MODEL,
    "learning_rate": 5e-5,          # linear decay to 0 over max_steps
    "warmup_steps": 500,
    "weight_decay": 0.0,
    "per_device_train_batch_size": 4,   # 8 ran out of T4 memory at step 17 (Kaggle run 1, 8 Dec): batches of long
    "gradient_accumulation_steps": 4,   # clips build batch x heads x T x T position biases. Effective 4 x 2 GPUs x 4 = 32
    "per_device_eval_batch_size": 8,
    "group_by_length": True,        # batches of similar duration: less padding (run 1 took ~6.5 s/step, ~9 h for 5000
                                    # steps) and the longest batch comes first, so a memory problem shows at step 1
    "max_steps": 5000,              # ~10 epochs at 491 steps/epoch
    "gradient_checkpointing": True,
    "eval_steps": 500,              # eval on the FULL dev split, greedy CTC decoding
    "save_steps": 500,
    "save_total_limit": 2,          # newest + best are never deleted; ~2.3 GB each (model only)
    "logging_steps": 25,
    "min_char_count": ctc.DEFAULT_MIN_CHAR_COUNT,   # characters rarer than this in the train labels -> [UNK]
    # model: Wav2Vec2BertForCTC with the adapter (25 output frames/s); the encoder's own regularisation is kept off
    # (attention/hidden/feat-proj dropout 0, no layerdrop) except light time masking (SpecAugment-style)
    "ctc_loss_reduction": "mean",
    "ctc_zero_infinity": True,      # a few train labels need more frames than the audio has (see config.json); their
                                    # loss would be inf, which zero_infinity turns into 0 instead of NaN
    "layerdrop": 0.0,
    "mask_time_prob": 0.05,
    "attention_dropout": 0.0,
    "hidden_dropout": 0.0,
    "feat_proj_dropout": 0.0,
    "final_dropout": 0.1,           # model default, not part of D-013's list: dropout before the CTC head
    "seed": 42,
    "num_workers": 2,
    "max_hours": 9.0,               # time guard: Kaggle kills a session after 12 h and the output is lost
}
BEST_METRIC = ("wer_norm", False)   # (name returned by DevEvaluator, higher is better)
# The Whisper ASR fine-tune (results/m2_whisper/logs/asr_ft.log, line 3) trained on 15,698 of the 15,702 official train
# segments: 4 dropped for being longer than 30 s, 0 for Whisper's 448-token label limit. We train on the same set:
# the duration rule alone (no label-length rule here) must give exactly these counts, otherwise we stop.
WHISPER_ASR_TRAIN_FILTER = {"n_before": 15702, "n_over_duration": 4, "n_over_label_len": 0, "n_kept": 15698}


class DevEvaluator:
    """compute_metrics for the Trainer: decode greedily, save the dev predictions (main process only), score them.

    The Trainer predicts the dev set in order, also under DDP, so prediction i belongs to dev row i (checked by
    the length assert here and by tests/test_w2vbert_finetune.py). References are the raw official texts from the
    dataset; the scoring is `runs.score_predictions`, the same code path as ctc_infer.py.
    """

    def __init__(self, dev, id_to_token: dict[int, str], output_dir: Path):
        self.dev, self.id_to_token = dev, id_to_token
        self.out_dir = output_dir / "eval_predictions"
        self.trainer = None   # set after the Trainer exists, to read the current step

    def __call__(self, eval_pred) -> dict:
        hyps = ctc.greedy_decode(np.asarray(eval_pred.predictions), self.id_to_token)
        if len(hyps) != len(self.dev):
            raise RuntimeError(f"{len(hyps)} predictions for {len(self.dev)} dev segments")
        preds = runs.predictions_frame(self.dev.df, hyps)
        if self.trainer.is_world_process_zero():
            runs.write_predictions(preds, self.out_dir / f"step-{self.trainer.state.global_step}.csv")
        scores = runs.score_predictions(preds, "transcribe")["scores"]
        a = scores["asr"]
        return {"wer_norm": a["normalized"]["wer"], "cer_norm": a["normalized"]["cer"],
                "wer_raw": a["raw"]["wer"], "cer_raw": a["raw"]["cer"], "n_empty_hyp": scores["n_empty_hyp"]}


class CTCTrainer(Trainer):
    """Trainer whose evaluation predictions have no characters after the end of a clip.

    The frames behind a clip's end are computed from padding and could emit stray characters; they are turned into
    blanks before the Trainer's argmax (`preprocess_logits_for_metrics`).

    With `train_lengths` (one number per train item, e.g. durations), training batches are grouped by length
    (`LengthGroupedSampler`). The built-in `train_sampling_strategy="group_by_length"` cannot be used: with our dataset
    it would load every clip just to measure it. The sampler's generator is seeded, so every DDP process draws the same
    order and accelerate's sharding gives each process its own batches.
    """

    def __init__(self, *args, train_lengths=None, length_seed: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self.train_lengths = None if train_lengths is None else [float(x) for x in train_lengths]
        self.length_seed = length_seed

    def _get_train_sampler(self, train_dataset=None):
        if self.train_lengths is None:
            return super()._get_train_sampler(train_dataset)
        return LengthGroupedSampler(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                                    lengths=self.train_lengths,
                                    generator=torch.Generator().manual_seed(self.length_seed))

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, logits, labels = super().prediction_step(model, inputs, prediction_loss_only, ignore_keys)
        if logits is not None:
            plain = self.accelerator.unwrap_model(model)
            lengths = ctc.output_lengths(plain, inputs["attention_mask"].to(logits.device))
            logits = ctc.blank_out_padding(logits, lengths, plain.config.pad_token_id)
        return loss, logits, labels


class TimeLimit(TrainerCallback):
    """Stop training cleanly after `max_hours` (checked after every optimizer step).

    Kaggle ends a session after 12 h and then nothing is saved. When the limit is hit, one last evaluation + save runs
    (so the best-checkpoint choice includes the latest weights), training stops, and the script continues as after a
    normal end: best model reloaded, saved to best/, inference on dev and test. summary.json records the stop.
    """

    def __init__(self, max_hours: float):
        self.max_s = max_hours * 3600
        self.t0 = time.monotonic()
        self.stopped_at_step = None

    def _over_limit(self) -> bool:
        """True once the limit is passed on ANY process: under DDP every process must stop at the same step,
        otherwise the one still training waits forever for the other in the next gradient sync."""
        over = time.monotonic() - self.t0 > self.max_s
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else "cpu"
            flag = torch.tensor([1.0 if over else 0.0], device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            over = bool(flag.item())
        return over

    def on_step_end(self, args, state, control, **kwargs):
        if self.stopped_at_step is None and self._over_limit():
            self.stopped_at_step = state.global_step
            control.should_evaluate = control.should_save = control.should_training_stop = True
        return control


def argmax_logits(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """preprocess_logits_for_metrics: keep only the argmax ids (on the GPU), not the (frames x vocab) logits."""
    return logits.argmax(dim=-1)


def reuse_step_timer():
    """StepTimer of whisper_finetune.py (same timing.json as the Whisper runs); loaded by path, scripts/ is no package."""
    path = Path(__file__).with_name("whisper_finetune.py")
    spec = importlib.util.spec_from_file_location("whisper_finetune", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.StepTimer


def check_train_set(filter_counts: dict) -> None:
    """Stop unless the filter reproduces the Whisper ASR run's training set (see WHISPER_ASR_TRAIN_FILTER)."""
    got = {k: filter_counts[k] for k in WHISPER_ASR_TRAIN_FILTER}
    if got != WHISPER_ASR_TRAIN_FILTER:
        raise SystemExit(f"the train set differs from the Whisper ASR fine-tune's: expected {WHISPER_ASR_TRAIN_FILTER}, "
                         f"got {got}")


def prepare_output_dir(output_dir: Path, overwrite: bool, is_main: bool) -> None:
    """Refuse to start in a folder that already has checkpoints (runs are not resumable), unless --overwrite."""
    last = get_last_checkpoint(str(output_dir)) if output_dir.is_dir() else None
    if last is None and not (output_dir / "best").exists():
        return
    if not overwrite:
        raise SystemExit(f"{output_dir} already has checkpoints or a best/ folder (latest checkpoint: {last}). "
                         "w2vbert_finetune.py cannot resume: use a new --output-dir or pass --overwrite.")
    if is_main:
        for path in [*output_dir.glob("checkpoint-*"), output_dir / "best", output_dir / "eval_predictions"]:
            shutil.rmtree(path, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    r = RECIPE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True, help="on Kaggle: a folder in /kaggle/working")
    ap.add_argument("--model", default=r["model"], help="hub name or local folder of the pretrained encoder")
    ap.add_argument("--max-steps", type=int, default=r["max_steps"])
    ap.add_argument("--learning-rate", type=float, default=r["learning_rate"])
    ap.add_argument("--warmup-steps", type=int, default=r["warmup_steps"])
    ap.add_argument("--weight-decay", type=float, default=r["weight_decay"])
    ap.add_argument("--per-device-train-batch-size", type=int, default=r["per_device_train_batch_size"])
    ap.add_argument("--gradient-accumulation-steps", type=int, default=r["gradient_accumulation_steps"])
    ap.add_argument("--per-device-eval-batch-size", type=int, default=r["per_device_eval_batch_size"])
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=r["gradient_checkpointing"])
    ap.add_argument("--group-by-length", action=argparse.BooleanOptionalAction, default=r["group_by_length"],
                    help="batches of similar duration (seeded LengthGroupedSampler)")
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--eval-steps", type=int, default=r["eval_steps"])
    ap.add_argument("--save-steps", type=int, default=r["save_steps"])
    ap.add_argument("--save-total-limit", type=int, default=r["save_total_limit"])
    ap.add_argument("--logging-steps", type=int, default=r["logging_steps"])
    ap.add_argument("--min-char-count", type=int, default=r["min_char_count"],
                    help="characters seen fewer times than this in the train labels map to [UNK]")
    ap.add_argument("--ctc-loss-reduction", default=r["ctc_loss_reduction"])
    ap.add_argument("--ctc-zero-infinity", action=argparse.BooleanOptionalAction, default=r["ctc_zero_infinity"])
    ap.add_argument("--layerdrop", type=float, default=r["layerdrop"])
    ap.add_argument("--mask-time-prob", type=float, default=r["mask_time_prob"])
    ap.add_argument("--attention-dropout", type=float, default=r["attention_dropout"])
    ap.add_argument("--hidden-dropout", type=float, default=r["hidden_dropout"])
    ap.add_argument("--feat-proj-dropout", type=float, default=r["feat_proj_dropout"])
    ap.add_argument("--final-dropout", type=float, default=r["final_dropout"])
    ap.add_argument("--seed", type=int, default=r["seed"])
    ap.add_argument("--num-workers", type=int, default=r["num_workers"])
    ap.add_argument("--max-hours", type=float, default=r["max_hours"],
                    help="stop training cleanly after this many hours (0 = no limit)")
    ap.add_argument("--overwrite", action="store_true", help="delete checkpoints/best/eval_predictions of an earlier run")
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="evaluate on the first N dev segments only (smoke tests; recorded; do not use for real runs)")
    ap.add_argument("--train-limit", type=int, default=None, help="train on the first N kept segments only (smoke test)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t_start = time.monotonic()
    output_dir = args.output_dir.resolve()   # absolute, so the Trainer's best-checkpoint path always matches
    is_main = int(os.environ.get("RANK", "0")) == 0
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.save_steps != args.eval_steps:
        # the best checkpoint can only be kept if every evaluated step is also a saved step
        raise SystemExit("--save-steps must equal --eval-steps")
    if args.max_steps % args.eval_steps:
        print(f"WARNING: --max-steps {args.max_steps} is not a multiple of --eval-steps {args.eval_steps}; "
              "the last steps are saved but not evaluated")
    effective_batch = args.per_device_train_batch_size * world_size * args.gradient_accumulation_steps
    if effective_batch != 32:
        print(f"WARNING: effective batch is {effective_batch} "
              f"({args.per_device_train_batch_size} x {world_size} process(es) x {args.gradient_accumulation_steps}), "
              "not the agreed 32")
    if args.eval_limit:
        print(f"WARNING: --eval-limit {args.eval_limit}: best-checkpoint selection uses a dev SUBSET")
    if args.train_limit:
        print(f"WARNING: --train-limit {args.train_limit}: training on a SUBSET of the train split")
    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 == "auto" else args.fp16 == "on"
    if fp16 and not use_cuda:
        raise SystemExit("--fp16 on needs a CUDA GPU")
    prepare_output_dir(output_dir, args.overwrite, is_main)
    whisper.set_seed(args.seed)

    # ---- data: official splits as-is; the filter applies to train only ----
    train_all = load_segments("train", "transcribe")
    keep, filter_counts = train_filter_mask(train_all.df["duration"], np.zeros(len(train_all)))   # duration rule only
    check_train_set(filter_counts)
    train = train_all.subset(np.flatnonzero(keep)).head(args.train_limit)
    dev = load_segments("dev", "transcribe")
    dev_eval = dev.head(args.eval_limit)
    print(f"train: {len(train)} segments (filters: {filter_counts}); dev eval: {len(dev_eval)} of {len(dev)}")
    if train_all.report.n_official_without_audio:
        print(f"WARNING: {train_all.report.n_official_without_audio} official train segments have no audio")

    # ---- vocabulary: characters of the cleaned train labels actually used (same on every process) ----
    vocab, vocab_info = ctc.build_vocab([ctc.clean_label(t) for t in train.texts], args.min_char_count)
    print(f"vocabulary: {vocab_info['vocab_size']} tokens; to [UNK] (< {args.min_char_count} times): {vocab_info['unk_chars']}")
    processor = ctc.build_processor(args.model, vocab)
    model = ctc.load_model(args.model, **ctc.model_kwargs(vars(args), len(vocab), vocab[ctc.PAD_TOKEN]))
    cfg = model.config
    frames = [ctc.estimate_output_frames(d, cfg.adapter_stride, cfg.adapter_kernel_size, cfg.num_adapter_layers)
              for d in train.df["duration"]]
    needed = [ctc.min_ctc_frames(ids) for ids in processor.tokenizer([ctc.clean_label(t) for t in train.texts])["input_ids"]]
    n_infeasible = int(sum(n > f for n, f in zip(needed, frames)))
    print(f"train labels needing more CTC frames than the audio has (estimate): {n_infeasible}")

    # ---- trainer ----
    steps_per_epoch = math.ceil(len(train) / effective_batch)
    print(f"steps per epoch: {steps_per_epoch}; max_steps {args.max_steps} = {args.max_steps / steps_per_epoch:.2f} epochs")
    metric, greater_is_better = BEST_METRIC
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        fp16=fp16,
        activation_checkpointing=args.gradient_checkpointing,   # transformers 5 name of gradient_checkpointing
        eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        save_only_model=True,   # no optimizer state (~7 GB per checkpoint); that is why a run cannot be resumed
        logging_steps=args.logging_steps,
        metric_for_best_model=metric, greater_is_better=greater_is_better, load_best_model_at_end=True,
        seed=args.seed, dataloader_num_workers=args.num_workers,
        remove_unused_columns=False, report_to="none",
    )
    evaluator = DevEvaluator(dev_eval, ctc.id_to_token_map(processor), output_dir)
    timer = reuse_step_timer()()
    time_limit = TimeLimit(args.max_hours) if args.max_hours > 0 else None
    trainer = CTCTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=dev_eval,
                         data_collator=ctc.CTCCollator(processor), processing_class=processor,
                         compute_metrics=evaluator, callbacks=[timer] + ([time_limit] if time_limit else []),
                         preprocess_logits_for_metrics=argmax_logits,
                         train_lengths=train.df["duration"].tolist() if args.group_by_length else None,
                         length_seed=args.seed)
    evaluator.trainer = trainer

    # ---- vocab.json + config.json (main process only) ----
    if is_main:
        output_dir.mkdir(parents=True, exist_ok=True)
        ctc.write_vocab(vocab, output_dir / "vocab.json")
        config = runs.base_config(
            vars(args), model=args.model, model_commit=whisper.resolved_commit(args.model), task="transcribe",
            fp16=fp16, seed=args.seed, world_size=world_size, effective_batch_size=effective_batch,
            best_metric={"name": metric, "greater_is_better": greater_is_better},
            recipe_defaults=RECIPE, training_args=json.loads(training_args.to_json_string()),
            model_config=ctc.model_info(model), vocab=vocab_info,
            data={"train": train_all.report.as_dict(), "train_filters": filter_counts, "n_train_used": len(train),
                  "matches_whisper_asr_train_set": filter_counts["n_kept"] == WHISPER_ASR_TRAIN_FILTER["n_kept"],
                  "n_train_labels_longer_than_audio_frames_est": n_infeasible,
                  "dev": dev.report.as_dict(), "n_dev_eval": len(dev_eval), "eval_limit": args.eval_limit,
                  "train_limit": args.train_limit},
            steps_per_epoch=steps_per_epoch, **whisper.device_info())
        runs.write_json(output_dir / "config.json", config)

    trainer.train()

    # ---- after training: the Trainer has reloaded the best checkpoint (load_best_model_at_end) ----
    trainer.save_model(str(output_dir / "best"))   # every process calls it; only the main one writes
    state = trainer.state
    if trainer.is_world_process_zero():
        processor.save_pretrained(output_dir / "best")   # feature extractor + tokenizer (vocab.json)
        runs.write_json(output_dir / "log_history.json", state.log_history)
        timing = timer.summary(steps_per_epoch, args.max_steps)
        timing["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if use_cuda else None
        runs.write_json(output_dir / "timing.json", timing)
        runs.write_json(output_dir / "summary.json", runs.finish_config({
            "global_step": state.global_step, "best_model_checkpoint": state.best_model_checkpoint,
            "best_metric": {"name": metric, "value": state.best_metric}, "timing": timing,
            "stopped_by_time_limit_at_step": time_limit.stopped_at_step if time_limit else None}, t_start))
        if time_limit and time_limit.stopped_at_step is not None:
            print(f"WARNING: stopped by --max-hours {args.max_hours} at step {time_limit.stopped_at_step} "
                  f"of {args.max_steps}")
        print(f"\ndone: step {state.global_step}, best dev {metric} = {state.best_metric} at {state.best_model_checkpoint}")
        print(f"timing: {timing}")
        print(f"best model saved to {output_dir / 'best'}")


if __name__ == "__main__":
    main()

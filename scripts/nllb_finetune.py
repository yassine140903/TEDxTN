"""Fine-tune NLLB-200-distilled-600M on the official train text pairs (Tunisian transcription -> English translation).

This is the MT half of the "fair cascade": it learns from exactly the pairs the end-to-end Whisper speech-translation
fine-tune saw (same segments, same references), so cascade vs end-to-end compares like with like. Seq2SeqTrainer;
dev is used for checkpoint selection (best dev BLEU "ours"), test is never touched here. Score the result afterwards
with scripts/mt_translate.py, which works unchanged on the saved folder:

    python scripts/nllb_finetune.py --output-dir /kaggle/working/runs/nllb600m_ft
    python scripts/mt_translate.py --family nllb --model /kaggle/working/runs/nllb600m_ft/best --split dev \\
        --source oracle --run-name mt_nllb600m-ft_oracle_dev

Training pairs: `st_segments("train")` minus segments longer than 30 s. That is the set the Whisper ST fine-tune used
(15,692 -> 15,688; its log line: filters n_over_duration 4, n_over_label_len 0), so the script fails if the count
differs from --expected-train-pairs. Text needs no audio, so the count is the same on a machine without the audio.

Output folder: checkpoint-*/ (model weights only, at most --save-total-limit; the best one is never deleted),
eval_predictions/step-N.csv (dev predictions of every evaluation), config.json, timing.json, log_history.json,
summary.json and best/ (best model + tokenizer). No resuming: refuses a folder with earlier results unless --overwrite.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # whisper_finetune (DevEvaluator, StepTimer)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments  # noqa: E402
from transformers.models.m2m_100.modeling_m2m_100 import shift_tokens_right  # noqa: E402

from src import runs, whisper  # noqa: E402
from src.data import KEY, st_segments  # noqa: E402
from src.segments import train_filter_mask  # noqa: E402
from whisper_finetune import BEST_METRIC, DevEvaluator, StepTimer  # noqa: E402

# --------------------------------------------------------------------------- #
# THE RECIPE: agreed 2026-12-08. Every entry is a command-line flag (--learning-rate etc.).
# --------------------------------------------------------------------------- #
RECIPE = {
    "model": "facebook/nllb-200-distilled-600M",
    "src_lang": "aeb_Arab",
    "tgt_lang": "eng_Latn",
    "max_steps": 2500,              # ~5 epochs at 491 steps/epoch (same as the Whisper fine-tunes)
    "learning_rate": 5e-5,          # AdamW, linear decay to 0 over max_steps
    "warmup_steps": 200,
    "weight_decay": 0.01,
    "label_smoothing": 0.1,
    "train_batch_size": 8,          # per device; effective batch = 8 x 4 = 32 (one GPU per run); 16 x 2 risks
    "gradient_accumulation_steps": 4,   # T4 out-of-memory on the 256k-word output layer
    "eval_batch_size": 8,           # 32 ran out of T4 memory at the first eval (Kaggle run 1, 8 Dec): the eval loss
                                    # builds batch x length x 256k logits next to ~10 GB of weights + AdamW states
    "eval_steps": 250,              # eval on the FULL dev split, greedy
    "save_steps": 250,
    "save_total_limit": 2,          # newest + best are never deleted; weights only (save_only_model), ~2.5 GB each
    "logging_steps": 25,
    "max_source_tokens": 256,       # longer inputs are truncated (same as mt_translate.py)
    "max_target_tokens": 256,
    "gen_max_new_tokens": 200,      # same as mt_translate.py, so dev numbers match the inference script
    "num_beams": 1,                 # greedy, like every other system here (D-007)
    "max_duration_s": 30.0,         # train pairs longer than this are dropped, as in the Whisper ST fine-tune
    "expected_train_pairs": 15688,  # what the Whisper ST fine-tune trained on; the script fails on any other count
    "seed": 42,
    "num_workers": 0,               # tokenization is cheap, done in the main process
}
TASK = "translate"
# artifacts of an earlier run: their presence in the output folder blocks a new run unless --overwrite
RUN_ARTIFACTS = ("best", "eval_predictions", "config.json", "log_history.json", "summary.json", "timing.json")


# --------------------------------------------------------------------------- #
# Data (pure helpers first, so they can be tested without a model)
# --------------------------------------------------------------------------- #

def train_pairs(seg: pd.DataFrame, max_duration_s: float) -> tuple[pd.DataFrame, dict]:
    """The official train pairs to learn from: `st_segments` rows with duration <= `max_duration_s`.

    This reproduces the Whisper ST filter (`train_filter_mask`, whose label-length rule never fired on this data, see
    the module docstring): the same helper decides, so "longer than 30 s" means exactly the same thing. Row order is
    the official one (the Trainer shuffles). Returns (pairs, counts).
    """
    keep, c = train_filter_mask(seg["duration"], np.zeros(len(seg), dtype=int), max_duration=max_duration_s)
    counts = {k: c[k] for k in ("n_before", "n_over_duration", "n_dropped", "n_kept", "max_duration_s")}
    return seg[keep].reset_index(drop=True), counts


class PairDataset:
    """Map-style dataset of text pairs. `df`: official key, `duration`, `src` (transcription), `text` (reference
    translation), one row per item. `text` is what DevEvaluator scores against: raw official text, never decoded labels."""

    def __init__(self, df: pd.DataFrame):
        self.df = df[KEY + ["duration", "src", "text"]].reset_index(drop=True)
        self.src, self.text = self.df["src"].tolist(), self.df["text"].tolist()

    @classmethod
    def from_segments(cls, seg: pd.DataFrame) -> "PairDataset":
        """From `st_segments` rows (columns transcription, translation)."""
        return cls(seg.rename(columns={"transcription": "src", "translation": "text"}))

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        return {"src": self.src[i], "text": self.text[i]}

    def head(self, n: int | None) -> "PairDataset":
        """First n pairs (smoke tests); the whole dataset if n is None."""
        return self if n is None else PairDataset(self.df.head(n))


class PairCollator:
    """List of {"src", "text"} items -> input_ids, attention_mask, labels, decoder_input_ids.

    The tokenizer adds the language codes: `src_lang` in front of the source, `tgt_lang` (through `text_target`) in
    front of the label. Labels are padded with -100 (ignored by the loss). `decoder_input_ids` are the labels shifted
    right behind `decoder_start_token_id` (</s> for NLLB), so the decoder starts from </s>, then `eng_Latn`: the same
    start `generate` forces with forced_bos_token_id. They are made here because with label smoothing the Trainer
    removes `labels` before the forward pass, and the model then cannot derive them itself.
    """

    def __init__(self, tokenizer, max_source_tokens: int, max_target_tokens: int, decoder_start_token_id: int):
        self.tok, self.max_source, self.max_target = tokenizer, max_source_tokens, max_target_tokens
        self.decoder_start_token_id = decoder_start_token_id

    def __call__(self, items: list[dict]) -> dict:
        batch = self.tok([i["src"] for i in items], max_length=self.max_source, truncation=True, padding=True,
                         return_tensors="pt")
        labels = self.tok(text_target=[i["text"] for i in items], max_length=self.max_target, truncation=True,
                          padding=True, return_tensors="pt")["input_ids"]
        batch["labels"] = labels.masked_fill(labels == self.tok.pad_token_id, whisper.IGNORE_INDEX)
        batch["decoder_input_ids"] = shift_tokens_right(labels, self.tok.pad_token_id, self.decoder_start_token_id)
        return batch


def truncation_stats(tokenizer, ds: PairDataset, max_source: int, max_target: int) -> dict:
    """How many sources / labels exceed the token limits (they are truncated), and the longest ones."""
    src = [len(x) for x in tokenizer(ds.src)["input_ids"]]
    tgt = [len(x) for x in tokenizer(text_target=ds.text)["input_ids"]]
    return {"max_source_tokens_seen": int(max(src)), "n_source_truncated": int(sum(n > max_source for n in src)),
            "max_target_tokens_seen": int(max(tgt)), "n_target_truncated": int(sum(n > max_target for n in tgt))}


def prepare_output_dir(output_dir: Path, overwrite: bool) -> None:
    """No resuming here: refuse a folder that holds an earlier run (checkpoints or results) unless `overwrite`, in
    which case the old artifacts are deleted so they cannot mix with the new ones (a stale checkpoint-N would
    confuse the Trainer's rotation, a stale eval_predictions/step-N.csv would look like part of this run)."""
    stale = sorted(p for p in output_dir.glob("checkpoint-*")) if output_dir.is_dir() else []
    stale += [output_dir / n for n in RUN_ARTIFACTS if (output_dir / n).exists()]
    if stale and not overwrite:
        raise SystemExit(f"{output_dir} already has {[p.name for p in stale]}. Pass --overwrite to replace them "
                         "(this run cannot resume), or use a different --output-dir.")
    for p in stale:
        shutil.rmtree(p) if p.is_dir() else p.unlink()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args() -> argparse.Namespace:
    r = RECIPE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--output-dir", type=Path, required=True, help="e.g. /kaggle/working/runs/nllb600m_ft")
    ap.add_argument("--model", default=r["model"])
    ap.add_argument("--src-lang", default=r["src_lang"])
    ap.add_argument("--tgt-lang", default=r["tgt_lang"])
    ap.add_argument("--max-steps", type=int, default=r["max_steps"])
    ap.add_argument("--learning-rate", type=float, default=r["learning_rate"])
    ap.add_argument("--warmup-steps", type=int, default=r["warmup_steps"])
    ap.add_argument("--weight-decay", type=float, default=r["weight_decay"])
    ap.add_argument("--label-smoothing", type=float, default=r["label_smoothing"])
    ap.add_argument("--train-batch-size", type=int, default=r["train_batch_size"])
    ap.add_argument("--gradient-accumulation-steps", type=int, default=r["gradient_accumulation_steps"])
    ap.add_argument("--eval-batch-size", type=int, default=r["eval_batch_size"])
    ap.add_argument("--eval-steps", type=int, default=r["eval_steps"])
    ap.add_argument("--save-steps", type=int, default=r["save_steps"])
    ap.add_argument("--save-total-limit", type=int, default=r["save_total_limit"])
    ap.add_argument("--logging-steps", type=int, default=r["logging_steps"])
    ap.add_argument("--max-source-tokens", type=int, default=r["max_source_tokens"])
    ap.add_argument("--max-target-tokens", type=int, default=r["max_target_tokens"])
    ap.add_argument("--gen-max-new-tokens", type=int, default=r["gen_max_new_tokens"])
    ap.add_argument("--num-beams", type=int, default=r["num_beams"])
    ap.add_argument("--max-duration-s", type=float, default=r["max_duration_s"])
    ap.add_argument("--expected-train-pairs", type=int, default=r["expected_train_pairs"],
                    help="fail if the filtered train set has another size (0 = no check)")
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--seed", type=int, default=r["seed"])
    ap.add_argument("--num-workers", type=int, default=r["num_workers"])
    ap.add_argument("--overwrite", action="store_true", help="delete an earlier run in --output-dir and start over")
    ap.add_argument("--eval-limit", type=int, default=None,
                    help="evaluate on the first N dev segments only (smoke tests; recorded; do not use for real runs)")
    ap.add_argument("--train-limit", type=int, default=None, help="train on the first N kept pairs only (smoke test)")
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
    if args.eval_limit:
        print(f"WARNING: --eval-limit {args.eval_limit}: best-checkpoint selection uses a dev SUBSET")
    if args.train_limit:
        print(f"WARNING: --train-limit {args.train_limit}: training on a SUBSET of the train pairs")
    prepare_output_dir(output_dir, args.overwrite)   # before any download or GPU work
    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 == "auto" else args.fp16 == "on"
    if fp16 and not use_cuda:
        raise SystemExit("--fp16 on needs a CUDA GPU")
    whisper.set_seed(args.seed)

    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    # ---- data: official train pairs (filter as in the Whisper ST fine-tune), full dev ----
    pairs, filter_counts = train_pairs(st_segments("train"), args.max_duration_s)
    if args.expected_train_pairs and len(pairs) != args.expected_train_pairs and not args.train_limit:
        raise SystemExit(f"{len(pairs)} train pairs after the filter, expected {args.expected_train_pairs} (the "
                         f"Whisper ST fine-tune trained on that many). Counts: {filter_counts}. Check the data, "
                         "or pass --expected-train-pairs 0 if the difference is intended.")
    train = PairDataset.from_segments(pairs).head(args.train_limit)
    dev = PairDataset.from_segments(st_segments("dev"))
    dev_eval = dev.head(args.eval_limit)
    print(f"train: {len(train)} pairs (filter: {filter_counts}); dev eval: {len(dev_eval)} of {len(dev)}")

    tok = AutoTokenizer.from_pretrained(args.model, src_lang=args.src_lang, tgt_lang=args.tgt_lang)
    tgt_id = tok.convert_tokens_to_ids(args.tgt_lang)
    if tgt_id is None or tgt_id == tok.unk_token_id or tok.convert_tokens_to_ids(args.src_lang) == tok.unk_token_id:
        raise SystemExit(f"unknown language code {args.src_lang!r} / {args.tgt_lang!r} for {args.model}")
    trunc = {"train": truncation_stats(tok, train, args.max_source_tokens, args.max_target_tokens),
             "dev": truncation_stats(tok, dev, args.max_source_tokens, args.max_target_tokens)}
    print(f"token lengths and truncation: {trunc}")

    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    gc = model.generation_config    # decoding for the dev evaluations; mt_translate.py sets the same on its own
    gc.forced_bos_token_id = tgt_id
    gc.num_beams, gc.do_sample, gc.max_new_tokens, gc.use_cache = args.num_beams, False, args.gen_max_new_tokens, True

    # ---- trainer ----
    metric, greater_is_better = BEST_METRIC[TASK]
    steps_per_epoch = math.ceil(len(train) / (args.train_batch_size * args.gradient_accumulation_steps))
    print(f"steps per epoch: {steps_per_epoch}; max_steps {args.max_steps} = {args.max_steps / steps_per_epoch:.2f} epochs")
    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="linear",
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        label_smoothing_factor=args.label_smoothing,
        per_device_train_batch_size=args.train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_eval_batch_size=args.eval_batch_size,
        fp16=fp16,
        use_cache=False,   # no KV cache while training; generation turns it back on through generation_config
        eval_strategy="steps", eval_steps=args.eval_steps,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=args.save_total_limit,
        save_only_model=True,   # a full checkpoint with optimizer state is ~7 GB: too big for Kaggle's disk
        logging_steps=args.logging_steps,
        predict_with_generate=True,   # decoding settings come from model.generation_config (set above)
        metric_for_best_model=metric, greater_is_better=greater_is_better, load_best_model_at_end=True,
        seed=args.seed, dataloader_num_workers=args.num_workers,
        remove_unused_columns=False, report_to="none", push_to_hub=False,
    )
    evaluator = DevEvaluator(dev_eval, tok, TASK, output_dir)
    timer = StepTimer()
    collator = PairCollator(tok, args.max_source_tokens, args.max_target_tokens, model.config.decoder_start_token_id)
    trainer = Seq2SeqTrainer(model=model, args=training_args, train_dataset=train, eval_dataset=dev_eval,
                             data_collator=collator, processing_class=tok, compute_metrics=evaluator,
                             callbacks=[timer])
    evaluator.trainer = trainer

    # ---- config.json ----
    output_dir.mkdir(parents=True, exist_ok=True)
    config = runs.base_config(
        vars(args), model=args.model, model_commit=whisper.resolved_commit(args.model), task=TASK,
        src_lang=args.src_lang, tgt_lang=args.tgt_lang,
        decoding={"num_beams": args.num_beams, "do_sample": False, "max_new_tokens": args.gen_max_new_tokens,
                  "forced_bos_token_id": tgt_id, "input_max_tokens": args.max_source_tokens},
        fp16=fp16, seed=args.seed, best_metric={"name": metric, "greater_is_better": greater_is_better},
        recipe_defaults=RECIPE, training_args=json.loads(training_args.to_json_string()),
        data={"train_source": "st_segments('train') minus segments longer than max_duration_s (= the Whisper ST "
                              "fine-tune's train set)",
              "train_filter": filter_counts, "n_train_used": len(train), "n_dev": len(dev), "n_dev_eval": len(dev_eval),
              "eval_limit": args.eval_limit, "train_limit": args.train_limit, "truncation": trunc},
        steps_per_epoch=steps_per_epoch, **whisper.device_info())
    runs.write_json(output_dir / "config.json", config)

    trainer.train()

    # ---- after training: the Trainer has reloaded the best checkpoint (load_best_model_at_end) ----
    trainer.save_model(str(output_dir / "best"))
    tok.save_pretrained(output_dir / "best")
    state = trainer.state
    runs.write_json(output_dir / "log_history.json", state.log_history)
    timing = timer.summary(steps_per_epoch, args.max_steps)
    runs.write_json(output_dir / "timing.json", timing)
    summary = runs.finish_config({
        "global_step": state.global_step, "best_model_checkpoint": state.best_model_checkpoint,
        "best_metric": {"name": metric, "value": state.best_metric}, "timing": timing}, t_start)
    runs.write_json(output_dir / "summary.json", summary)
    runs.write_json(output_dir / "config.json", runs.finish_config(config, t_start))   # adds the wall time
    print(f"\ndone: step {state.global_step}, best dev {metric} = {state.best_metric} at {state.best_model_checkpoint}")
    print(f"timing: {timing}")
    print(f"best model saved to {output_dir / 'best'}")


if __name__ == "__main__":
    main()

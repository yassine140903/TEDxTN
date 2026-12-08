"""Run a fine-tuned w2v-BERT 2.0 + CTC model (the best/ folder of scripts/w2vbert_finetune.py) on the dev and/or test
split and score it. Greedy CTC decoding, ASR only.

Usage (from the repo root; a GPU makes it fast, fp16 is used on CUDA):
    python scripts/ctc_infer.py --model runs/w2vbert_ft/best --split dev,test --run-name ft_w2vbert_transcribe

Per split it writes `<results-dir>/<run-name>_<split>/` with predictions.csv, config.json, scores.json, per_utterance.csv
and per_talk.csv: a normal run folder (see `src/runs.py`), written by the same code as scripts/whisper_infer.py.
Existing run folders are never overwritten without --overwrite, and that is checked before the model is loaded.
The test split is only ever read here, never trained on.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # to import whisper_infer (parse_splits)

import torch  # noqa: E402

from src import ctc, runs, whisper  # noqa: E402
from src.segments import load_segments  # noqa: E402
from whisper_infer import parse_splits  # noqa: E402

TASK = "transcribe"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", type=Path, required=True, help="a fine-tuned folder, e.g. runs/w2vbert_ft/best")
    ap.add_argument("--split", action="append", required=True, help="dev and/or test; repeat or comma-separate")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--sort-by-length", action=argparse.BooleanOptionalAction, default=True,
                    help="longest clips first (fast, small padding); --no-sort-by-length batches the split in order "
                         "like the Trainer's evaluation, to reproduce its numbers exactly")
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (feature extraction)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N segments (smoke test; recorded)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-dir", type=Path, default=runs.DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-name", default=None,
                    help="default: ft_<model folder>_transcribe_<split>; with --run-name X the folders are X_<split>")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    splits = parse_splits(args.split)
    names = {s: (runs.default_run_name(str(args.model), TASK, s) if args.run_name is None else f"{args.run_name}_{s}")
             for s in splits}
    for split in splits:
        runs.check_run_dir(args.results_dir / names[split], args.overwrite)   # fail now, not after the GPU work
    if not args.model.is_dir():
        raise SystemExit(f"--model must be a fine-tuned folder, got {args.model}")

    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 == "auto" else args.fp16 == "on"
    if fp16 and not use_cuda:
        raise SystemExit("--fp16 on needs a CUDA GPU")
    whisper.set_seed(args.seed)

    t_model = time.monotonic()
    processor = ctc.load_processor(args.model)
    model = ctc.load_model(args.model)
    if fp16:
        model.half()
    model.to("cuda" if use_cuda else "cpu").eval()
    model_load_s = round(time.monotonic() - t_model, 1)
    print(f"model {args.model} loaded in {model_load_s} s, fp16={fp16}, {whisper.device_info()}")

    for split in splits:
        t0 = time.monotonic()
        data = load_segments(split, TASK).head(args.limit)
        hyps = ctc.transcribe(model, processor, data, batch_size=args.batch_size, num_workers=args.num_workers,
                               sort_by_length=args.sort_by_length)
        preds = runs.predictions_frame(data.df, hyps)
        config = runs.base_config(
            vars(args), run_name=names[split], model=str(args.model), model_commit=None, model_is_local_path=True,
            task=TASK, split=split, decoding={"method": "greedy CTC (argmax, collapse repeats, drop blanks and [UNK])"},
            model_config=ctc.model_info(model), fp16=fp16, seed=args.seed, limit=args.limit, n_segments=len(data),
            segments=data.report.as_dict(), model_load_s=model_load_s, **whisper.device_info())
        config = runs.finish_config(config, t0)
        scores = runs.write_run(args.results_dir / names[split], preds, TASK, config, args.overwrite)
        print(f"\n[{names[split]}] {runs.headline(TASK, scores)}\n  -> {args.results_dir / names[split]}")


if __name__ == "__main__":
    main()

"""Run Whisper (zero-shot or a fine-tuned checkpoint) on the dev and/or test split and score it.

Usage (from the repo root; needs a GPU for any real run):
    python scripts/whisper_infer.py --split dev,test --task transcribe
    python scripts/whisper_infer.py --split dev --task translate --model results_or_drive/asr_ft/best

Per split it writes `<results-dir>/<run-name>/` with predictions.csv, config.json, scores.json (+ per_utterance.csv
and per_talk.csv for transcribe). See `src/runs.py`. Existing run folders are never overwritten without --overwrite,
and that is checked before the model is loaded. The test split is only ever read here, never trained on.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402

from src import runs, whisper  # noqa: E402
from src.segments import TASKS, load_segments  # noqa: E402

EVAL_SPLITS = ("dev", "test")


def parse_splits(values: list[str]) -> list[str]:
    """`--split dev --split test` and `--split dev,test` both work; order kept, duplicates dropped."""
    splits = [s.strip() for v in values for s in v.split(",") if s.strip()]
    bad = [s for s in splits if s not in EVAL_SPLITS]
    if bad:
        raise SystemExit(f"--split must be dev and/or test, got {bad}")
    return list(dict.fromkeys(splits))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=whisper.DEFAULT_MODEL, help="hub name or local checkpoint folder")
    ap.add_argument("--split", action="append", required=True, help="dev and/or test; repeat or comma-separate")
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--language", default=whisper.DEFAULT_LANGUAGE)
    ap.add_argument("--num-beams", type=int, default=1, help="1 = greedy")
    ap.add_argument("--max-new-tokens", type=int, default=225)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (feature extraction)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N segments (smoke test; recorded)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--results-dir", type=Path, default=runs.DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-name", default=None,
                    help="default: zeroshot_<model>_<task>_<split>; with several splits '_<split>' is appended")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    splits = parse_splits(args.split)
    names = {}
    for split in splits:
        if args.run_name is None:
            names[split] = runs.default_run_name(args.model, args.task, split)
        else:
            names[split] = args.run_name if len(splits) == 1 else f"{args.run_name}_{split}"
        runs.check_run_dir(args.results_dir / names[split], args.overwrite)   # fail now, not after the GPU work

    use_cuda = torch.cuda.is_available()
    fp16 = use_cuda if args.fp16 == "auto" else args.fp16 == "on"
    if fp16 and not use_cuda:
        raise SystemExit("--fp16 on needs a CUDA GPU")
    whisper.set_seed(args.seed)

    t_model = time.monotonic()
    processor = whisper.load_processor(args.model, args.language, args.task)
    model = whisper.load_model(args.model, args.language, args.task, args.num_beams, args.max_new_tokens)
    if fp16:
        model.half()
    model.to("cuda" if use_cuda else "cpu").eval()
    model_load_s = round(time.monotonic() - t_model, 1)
    model_commit = whisper.resolved_commit(args.model)
    print(f"model {args.model} (commit {model_commit}) loaded in {model_load_s} s, fp16={fp16}, "
          f"{whisper.device_info()}")

    for split in splits:
        t0 = time.monotonic()
        data = load_segments(split, args.task).head(args.limit)
        hyps = whisper.generate_texts(model, processor, data, language=args.language, task=args.task,
                                      num_beams=args.num_beams, max_new_tokens=args.max_new_tokens,
                                      batch_size=args.batch_size, num_workers=args.num_workers)
        preds = runs.predictions_frame(data.df, hyps)
        config = runs.base_config(
            vars(args), run_name=names[split], model=args.model, model_commit=model_commit,
            model_is_local_path=Path(args.model).exists(), task=args.task, language=args.language, split=split,
            decoding=whisper.generation_params(model), fp16=fp16, seed=args.seed, limit=args.limit,
            n_segments=len(data), segments=data.report.as_dict(), model_load_s=model_load_s,
            **whisper.device_info())
        config = runs.finish_config(config, t0)
        scores = runs.write_run(args.results_dir / names[split], preds, args.task, config, args.overwrite)
        print(f"\n[{names[split]}] {runs.headline(args.task, scores)}\n  -> {args.results_dir / names[split]}")


if __name__ == "__main__":
    main()

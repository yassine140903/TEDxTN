"""Rescore an existing predictions.csv (no GPU, no model). Same code path as the inference script.

Usage:
    python scripts/score_predictions.py --predictions results/<run>/predictions.csv --task transcribe
    python scripts/score_predictions.py --predictions mt_cascade/predictions.csv --task translate --out-dir out/

Writes scores.json (+ per_utterance.csv and per_talk.csv for transcribe) next to the predictions, or into --out-dir,
and `rescore_config.json` (arguments, git commit, library versions). It leaves the run's own config.json alone.
Existing score files are not replaced without --overwrite.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import runs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", type=Path, required=True, help="CSV: audio_filename,start,end,duration,ref,hyp")
    ap.add_argument("--task", choices=runs.TASKS, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="default: the folder of the predictions file")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    out_dir = args.out_dir or args.predictions.parent
    runs.check_run_dir(out_dir, args.overwrite, runs.SCORE_FILES + ("rescore_config.json",))
    t0 = time.monotonic()
    preds = runs.read_predictions(args.predictions)
    scores = runs.write_scores(out_dir, preds, args.task, overwrite=True)
    config = runs.base_config(vars(args), task=args.task, n_segments=len(preds))
    runs.write_json(out_dir / "rescore_config.json", runs.finish_config(config, t0))
    print(f"[{args.predictions}] {runs.headline(args.task, scores)}\n  -> {out_dir}")


if __name__ == "__main__":
    main()

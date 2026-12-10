"""Download the Hediske audio mirror at the pinned revision into data/mirrors/hediske (Colab / Kaggle / fresh clone).

Usage (from the repo root):
    python scripts/fetch_mirror.py

Only the parquet files (~2.6 GB) and the dataset card are fetched. Run `scripts/check_mirror_join.py` afterwards if
you want the coverage report. The mirror is unofficial: see the README for how it was checked against the CSVs.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.mirror import DEFAULT_DIR, MIRROR_REPO, MIRROR_REVISION, SPLIT_FILES  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    snapshot_download(MIRROR_REPO, repo_type="dataset", revision=MIRROR_REVISION, local_dir=args.dest,
                      allow_patterns=["README.md", "data/*.parquet"])
    for split, pattern in SPLIT_FILES.items():
        files = sorted((args.dest / "data").glob(pattern))
        if not files:
            raise SystemExit(f"no {pattern} in {args.dest / 'data'} after download")
        print(f"{split}: {len(files)} parquet file(s)")
    print(f"mirror {MIRROR_REPO} @ {MIRROR_REVISION} is in {args.dest}")


if __name__ == "__main__":
    main()

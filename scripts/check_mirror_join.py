"""Join the Hediske mirror to the official CSVs and write the M0 coverage report.

Usage: python scripts/check_mirror_join.py [--splits train dev test]

Writes `results/m0_mirror_join/report.json` (counts per split) and `keys.csv` (key + status per row, no text, so
nothing from the corpus is committed). Prints a few text mismatches for inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data import KEY  # noqa: E402
from src.mirror import MIRROR_REPO, MIRROR_REVISION, join_mirror  # noqa: E402

OUT = REPO_ROOT / "results" / "m0_mirror_join"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    OUT.mkdir(parents=True, exist_ok=True)
    reports, keys = [], []
    for split in args.splits:
        j, r = join_mirror(split)
        reports.append(r.as_dict())
        print(f"\n== {split} ==")
        for k, v in r.as_dict().items():
            if k != "official_only_by_talk":
                print(f"  {k}: {v}")
        if r.official_only_by_talk:
            print("  official_only by talk:", r.official_only_by_talk)
        bad = j[(j["status"] == "matched") & ~j["text_exact"]]
        for _, row in bad.head(5).iterrows():
            print(f"  MISMATCH {row[KEY].tolist()}\n    official: {row['transcription']}\n    mirror:   {row['sentence']}")
        k = j[KEY + ["status", "text_exact", "source", "parquet", "row"]].copy()
        k.insert(0, "split", split)
        keys.append(k)

    report = {"mirror": MIRROR_REPO, "revision": MIRROR_REVISION, "splits": reports}
    (OUT / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(keys, ignore_index=True).to_csv(OUT / "keys.csv", index=False)
    print(f"\nwrote {OUT / 'report.json'} and keys.csv")


if __name__ == "__main__":
    main()

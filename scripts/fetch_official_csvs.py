"""Download the official TEDxTN CSVs and URL list, then verify the transcript <-> translation join.

Usage (from the repo root):
    python scripts/fetch_official_csvs.py            # download into data/official and verify
    python scripts/fetch_official_csvs.py --no-download

The files are CC BY-NC-ND 4.0 and land in data/, which is gitignored.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import DEFAULT_DIR, SPLITS, TALK, asr_segments, join_split, st_segments  # noqa: E402

REPO_ID = "fbougares/TEDxTN"
FILES = ["README.txt", "TEDxTN_URLS.txt"] + [f"{s}{suf}.csv" for s in SPLITS for suf in ("", ".en")]


def download(dest: Path) -> None:
    from huggingface_hub import hf_hub_download

    dest.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=dest)
        print(f"downloaded {name}")


def url_list_talks(dest: Path) -> set[str]:
    lines = (dest / "TEDxTN_URLS.txt").read_text(encoding="utf-8").splitlines()
    return {line.split()[1] for line in lines if line.strip() and not line.startswith("#")}


def verify(dest: Path) -> bool:
    ok = True
    talks: dict[str, set[str]] = {}
    for split in SPLITS:
        merged, rep = join_split(split, dest)
        talks[split] = set(merged[TALK])
        asr, st = asr_segments(split, dest), st_segments(split, dest)
        print(f"\n[{split}] {asdict(rep)}")
        print(f"[{split}] talks={len(talks[split])}  asr_segments={len(asr)}  st_segments={len(st)}  "
              f"asr_hours={asr['duration'].sum() / 3600:.2f}")
        if rep.translation_only:
            print(f"[{split}] WARNING: {rep.translation_only} translation rows have no transcription row")
            ok = False

    for a in SPLITS:
        for b in SPLITS:
            if a < b and talks[a] & talks[b]:
                print(f"ERROR: talk overlap between {a} and {b}: {sorted(talks[a] & talks[b])}")
                ok = False

    all_talks = set().union(*talks.values())
    urls = url_list_talks(dest)
    if all_talks != urls:
        print(f"WARNING: CSV talks not in URL list: {sorted(all_talks - urls)}; "
              f"URL talks not in CSVs: {sorted(urls - all_talks)}")
        ok = False
    print(f"\ntalks in CSVs: {len(all_talks)}, in URL list: {len(urls)}")
    print("verification:", "OK" if ok else "PROBLEMS FOUND")
    return ok


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", type=Path, default=DEFAULT_DIR)
    p.add_argument("--no-download", action="store_true")
    args = p.parse_args()
    if not args.no_download:
        download(args.dest)
    sys.exit(0 if verify(args.dest) else 1)


if __name__ == "__main__":
    main()

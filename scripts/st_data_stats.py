"""Statistics of the speech-translation data, saved for notebook 02 (which reads saved results only).

Usage (needs the official CSVs: python scripts/fetch_official_csvs.py):
    python scripts/st_data_stats.py

Writes results/m5_st_analysis/data_stats.json, per split: the transcription <-> translation join (D-002), the segments
dropped, English lengths, English / Tunisian length ratio, and how many dev/test translations also appear in train.
Counts only, no corpus text.
"""

from __future__ import annotations

import sys
from dataclasses import asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from src.data import DEFAULT_DIR, SPLITS, join_split, st_segments  # noqa: E402
from src.normalize import normalize  # noqa: E402
from src.runs import write_json  # noqa: E402
from src.st_analysis import scored_text  # noqa: E402

OUT = REPO_ROOT / "results" / "m5_st_analysis" / "data_stats.json"
MAX_TRAIN_S = 30.0
LONG_WORDS = 5


def raw_key_matches(split: str) -> int:
    """Rows matched if the keys were compared as written, without rounding the timestamps."""
    key = ["audio_filename", "start_time", "end_time"]
    a, b = (pd.read_csv(DEFAULT_DIR / f"{split}{ext}", dtype=str, keep_default_na=False)[key] for ext in (".csv", ".en.csv"))
    return len(a.merge(b, on=key))


def main() -> None:
    out, train_texts = {}, set()
    for split in SPLITS:
        _, report = join_split(split)
        seg = st_segments(split)
        refs = seg["translation"].map(scored_text).str.split().str.join(" ")
        en, tn = refs.str.split().str.len(), seg["transcription"].map(lambda t: len(normalize(t).split()))
        row = {"join": asdict(report), "raw_key_matches": raw_key_matches(split), "st_segments": len(seg),
               "dropped_from_transcriptions": report.transcription_rows - len(seg),
               "over_30s": int((seg["duration"] > MAX_TRAIN_S).sum()), "hours": round(seg["duration"].sum() / 3600, 2),
               "talks": int(seg["audio_filename"].nunique()), "english_words": int(en.sum()),
               "english_vocabulary": len({w for r in refs for w in r.split()}),
               "english_words_per_segment": {"mean": round(en.mean(), 1), "median": float(en.median()), "max": int(en.max())},
               "english_per_tunisian_word": round(en.sum() / tn.sum(), 3),
               "refs_with_punctuation": int(seg["translation"].str.contains(r"[.,!?;:]").sum())}
        if split == "train":
            train_texts = set(refs)
        else:
            shared = refs.isin(train_texts)
            row["translations_also_in_train"] = {"all": int(shared.sum()), f"at_least_{LONG_WORDS}_words": int((shared & (en >= LONG_WORDS)).sum())}
        out[split] = row
        print(split, row)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    write_json(OUT, out)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

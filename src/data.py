"""Loading and joining the official TEDxTN CSVs.

The official files are `{split}.csv` (column `transcription`) and `{split}.en.csv` (column `translation`). Both are
keyed by `audio_filename, start_time, end_time`, but the timestamps are formatted differently: full floats in the
transcription files, mostly rounded to 3 decimals in the translation files. Row order also differs between the two,
so they must be joined on the key, never by position. See D-002 in the decision log.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

SPLITS = ("train", "dev", "test")
TALK = "audio_filename"
KEY = [TALK, "start", "end"]
TIME_DECIMALS = 3

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "data" / "official"


def _read(path: Path, text_col: str) -> pd.DataFrame:
    # dtype=str + keep_default_na=False: keep empty strings as "" rather than NaN
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    expected = [TALK, "start_time", "end_time", text_col]
    if list(df.columns) != expected:
        raise ValueError(f"{path.name}: expected columns {expected}, got {list(df.columns)}")
    df["start"] = df["start_time"].astype(float).round(TIME_DECIMALS)
    df["end"] = df["end_time"].astype(float).round(TIME_DECIMALS)
    df[text_col] = df[text_col].str.strip()
    if df.duplicated(KEY).any():
        raise ValueError(f"{path.name}: duplicate keys after rounding to {TIME_DECIMALS} decimals")
    return df[[TALK, "start", "end", text_col]]


def load_transcriptions(split: str, data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    return _read(Path(data_dir) / f"{split}.csv", "transcription")


def load_translations(split: str, data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    return _read(Path(data_dir) / f"{split}.en.csv", "translation")


@dataclass
class JoinReport:
    split: str
    transcription_rows: int
    translation_rows: int
    matched: int
    transcription_only: int
    translation_only: int
    empty_transcription: int
    empty_translation: int


def join_split(split: str, data_dir: Path = DEFAULT_DIR) -> tuple[pd.DataFrame, JoinReport]:
    """Outer-join transcriptions and translations of one split on the rounded key.

    Returns every row of either file. `transcription` / `translation` are NaN where the other file had no row.
    """
    tr = load_transcriptions(split, data_dir)
    en = load_translations(split, data_dir)
    m = tr.merge(en, on=KEY, how="outer", indicator=True, validate="one_to_one")
    report = JoinReport(
        split=split,
        transcription_rows=len(tr),
        translation_rows=len(en),
        matched=int((m["_merge"] == "both").sum()),
        transcription_only=int((m["_merge"] == "left_only").sum()),
        translation_only=int((m["_merge"] == "right_only").sum()),
        empty_transcription=int((tr["transcription"] == "").sum()),
        empty_translation=int((en["translation"] == "").sum()),
    )
    m = m.drop(columns="_merge").sort_values(KEY, ignore_index=True)
    m["duration"] = (m["end"] - m["start"]).round(TIME_DECIMALS)
    return m, report


def asr_segments(split: str, data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Segments for ASR: every row with a non-empty transcription (D-002)."""
    m, _ = join_split(split, data_dir)
    keep = m["transcription"].notna() & (m["transcription"] != "")
    return m.loc[keep, KEY + ["duration", "transcription"]].reset_index(drop=True)


def st_segments(split: str, data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """Segments for speech translation: rows with a translation row and a non-empty translation (D-002).

    Also requires a non-empty transcription, which the cascade and oracle-cascade comparisons need.
    """
    m, _ = join_split(split, data_dir)
    keep = (
        m["translation"].notna() & (m["translation"] != "")
        & m["transcription"].notna() & (m["transcription"] != "")
    )
    return m.loc[keep, KEY + ["duration", "transcription", "translation"]].reset_index(drop=True)

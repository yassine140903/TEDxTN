"""Loading the Hediske audio mirror and joining it to the official TEDxTN CSVs.

The mirror (`Hediske/tedxtn-tunisian-segmented`) has columns `audio`, `sentence`, `duration` and no talk id or
timestamps. The key is in the audio file name instead: `<audio_filename>_<start_ms>_<end_ms>.wav`. Parsing it gives
the same `(audio_filename, start, end)` key as `src.data`, so the join is exact, not fuzzy. Mirror split
`validation` is the official `dev`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from src.data import KEY, TALK, TIME_DECIMALS, asr_segments

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "data" / "mirrors" / "hediske"
REBUILT_DIR = REPO_ROOT / "data" / "youtube" / "segments"  # talks the mirror lacks, from download_audio.py
MIRROR_REPO = "Hediske/tedxtn-tunisian-segmented"
MIRROR_REVISION = "8eef268bba217bfa2b59b742d472738a1946122f"
SPLIT_FILES = {"train": "train-*.parquet", "dev": "validation-*.parquet", "test": "test-*.parquet"}
DURATION_TOL = 0.002  # seconds; the key itself is rounded to 1 ms
KEY_TOL = 0.0011  # seconds; mirror file names truncate to ms, src.data rounds (float slack above 1 ms)


def parse_audio_path(path: str) -> tuple[str, float, float]:
    stem = path.removesuffix(".wav")
    talk, start_ms, end_ms = stem.rsplit("_", 2)
    return talk, int(start_ms) / 1000, int(end_ms) / 1000


def segment_files(split: str, data_dir: Path = DEFAULT_DIR, include_rebuilt: bool = True) -> list[Path]:
    """Mirror parquet files for `split`, plus the talks rebuilt by `scripts/download_audio.py` (D-005)."""
    files = sorted((Path(data_dir) / "data").glob(SPLIT_FILES[split]))
    if not files:
        raise FileNotFoundError(f"no mirror parquet files for {split} in {data_dir}")
    if include_rebuilt:
        files += sorted((REBUILT_DIR / split).glob("*.parquet"))
    return files


def load_mirror_meta(split: str, data_dir: Path = DEFAULT_DIR, include_rebuilt: bool = True) -> pd.DataFrame:
    """Segment rows without audio bytes: parquet file (repo-relative), row index in file, key, sentence, duration.

    Same schema for mirror files and rebuilt talks; `source` says which one a row came from.
    """
    parts = []
    for f in segment_files(split, data_dir, include_rebuilt):
        # selecting the nested field reads only the file names, not the audio bytes; it comes back as "path"
        t = pq.read_table(f, columns=["audio.path", "sentence", "duration"])
        df = pd.DataFrame({
            "parquet": f.resolve().relative_to(REPO_ROOT).as_posix(),
            "source": "rebuilt" if REBUILT_DIR in f.resolve().parents else "mirror",
            "row": range(t.num_rows),
            "path": t.column("path").to_pylist(),
            "sentence": t.column("sentence").to_pylist(),
            "mirror_duration": t.column("duration").to_pylist(),
        })
        parts.append(df)
    m = pd.concat(parts, ignore_index=True)
    parsed = m["path"].map(parse_audio_path)
    m[TALK] = parsed.str[0]
    m["start"] = parsed.str[1].round(TIME_DECIMALS)
    m["end"] = parsed.str[2].round(TIME_DECIMALS)
    m["sentence"] = m["sentence"].str.strip()
    return m


@dataclass
class MirrorJoinReport:
    split: str
    mirror_files: list[str]
    mirror_rows: int
    rebuilt_rows: int
    official_rows: int
    mirror_duplicate_keys: int
    matched: int
    matched_within_1ms: int
    ambiguous_1ms: int
    mirror_only: int
    mirror_only_empty_sentence: int
    official_only: int
    text_exact: int
    text_mismatch: int
    duration_mismatch: int
    official_only_by_talk: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def _snap_to_official(mir: pd.DataFrame, off: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Move mirror keys that miss the official key by at most KEY_TOL onto it.

    The mirror file names truncate timestamps to whole ms, while `src.data` rounds them, so some keys differ by
    1 ms. A mirror row is snapped only if exactly one unmatched official row in the same talk is within tolerance on
    both start and end. Returns the fixed frame, the number snapped and the number left ambiguous.
    """
    exact = mir.merge(off[KEY], on=KEY, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    taken = off.merge(mir[KEY], on=KEY, how="left", indicator=True)["_merge"].eq("both").to_numpy()
    cand = mir.loc[~exact, KEY].reset_index().merge(
        off.loc[~taken, KEY], on=TALK, suffixes=("", "_off"))
    close = cand[((cand["start"] - cand["start_off"]).abs() <= KEY_TOL)
                 & ((cand["end"] - cand["end_off"]).abs() <= KEY_TOL)]
    n_per_mirror = close.groupby("index")["start_off"].transform("size")
    n_per_off = close.groupby([TALK, "start_off", "end_off"])["index"].transform("size")
    unique = close[(n_per_mirror == 1) & (n_per_off == 1)]
    ambiguous = int(close.loc[(n_per_mirror > 1) | (n_per_off > 1), "index"].nunique())
    mir = mir.copy()
    mir.loc[unique["index"], "start"] = unique["start_off"].to_numpy()
    mir.loc[unique["index"], "end"] = unique["end_off"].to_numpy()
    return mir, len(unique), ambiguous


def join_mirror(split: str, mirror_dir: Path = DEFAULT_DIR,
                include_rebuilt: bool = True) -> tuple[pd.DataFrame, MirrorJoinReport]:
    """Outer-join segment rows to official ASR segments on the key, allowing a 1 ms timestamp difference."""
    mir = load_mirror_meta(split, mirror_dir, include_rebuilt)
    off = asr_segments(split)
    dups = int(mir.duplicated(KEY).sum())
    mir, snapped, ambiguous = _snap_to_official(mir, off)
    j = off.merge(mir, on=KEY, how="outer", indicator=True)
    both = j["_merge"] == "both"
    text_ok = both & (j["transcription"] == j["sentence"])
    dur_bad = both & ((j["duration"] - j["mirror_duration"]).abs() > DURATION_TOL)
    off_only = j.loc[j["_merge"] == "left_only"]
    report = MirrorJoinReport(
        split=split,
        mirror_files=sorted(mir["parquet"].unique().tolist()),
        mirror_rows=int((mir["source"] == "mirror").sum()),
        rebuilt_rows=int((mir["source"] == "rebuilt").sum()),
        official_rows=len(off),
        mirror_duplicate_keys=dups,
        matched=int(both.sum()),
        matched_within_1ms=snapped,
        ambiguous_1ms=ambiguous,
        mirror_only=int((j["_merge"] == "right_only").sum()),
        # official rows with an empty transcription are not ASR segments (D-002); the mirror keeps them
        mirror_only_empty_sentence=int(((j["_merge"] == "right_only") & (j["sentence"] == "")).sum()),
        official_only=len(off_only),
        text_exact=int(text_ok.sum()),
        text_mismatch=int((both & ~text_ok).sum()),
        duration_mismatch=int(dur_bad.sum()),
        official_only_by_talk=off_only[TALK].value_counts().sort_index().to_dict(),
    )
    j["status"] = j["_merge"].map({"both": "matched", "left_only": "official_only", "right_only": "mirror_only"})
    j["text_exact"] = text_ok
    j = j.drop(columns="_merge").sort_values(KEY, ignore_index=True)
    return j, report

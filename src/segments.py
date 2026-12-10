"""Official segments together with their audio, ready for Whisper (no torch / transformers needed).

`load_segments(split, task)` joins the official CSVs (`src.data`) to the audio files (`src.mirror.join_mirror`) and
returns a `SegmentDataset`: one item per official segment, with the raw target text (the transcription for
"transcribe", the English translation for "translate") and the audio decoded on demand.

Why audio is kept as raw WAV bytes: the train audio is ~23 h, i.e. ~9 GB as float32 but only ~2.6 GB as 16-bit WAV.
The bytes are stored in a few big numpy arrays (`PackedBlobs`) rather than as one Python `bytes` object per segment,
so that forked DataLoader workers share the memory instead of slowly copying it (touching a Python object's
reference count dirties its memory page; a numpy slice does not touch the buffer).

Splits are the official ones, used as-is. Only the TRAIN split may be filtered (`train_filter_mask`); dev and test
are never filtered, and must be 100% covered by audio.
"""

from __future__ import annotations

import io
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import KEY, TALK, st_segments
from src.mirror import DEFAULT_DIR, REPO_ROOT, join_mirror

SAMPLE_RATE = 16000
WHISPER_WINDOW_S = 30.0       # Whisper's input window; longer audio is truncated by the feature extractor
WHISPER_MAX_LABEL_TOKENS = 448  # decoder positions, special tokens included
TASKS = ("transcribe", "translate")


# --------------------------------------------------------------------------- #
# WAV decoding
# --------------------------------------------------------------------------- #

def wav_info(data: bytes) -> tuple[int, int, int, int]:
    """(channels, sample width in bytes, sample rate, number of frames) read from the WAV header only."""
    with wave.open(io.BytesIO(data), "rb") as w:
        return w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()


def decode_wav(data: bytes) -> np.ndarray:
    """16 kHz mono 16-bit PCM WAV bytes -> float32 array in [-1, 1).

    That is the only format found in the mirror and in the rebuilt talks (checked on all 17,276 files); anything
    else raises instead of being silently resampled or down-mixed.
    """
    with wave.open(io.BytesIO(data), "rb") as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        if channels != 1 or rate != SAMPLE_RATE or width != 2:
            raise ValueError(f"expected 16 kHz mono 16-bit WAV, got {rate} Hz, {channels} channel(s), "
                             f"{8 * width}-bit")
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0


# --------------------------------------------------------------------------- #
# Byte storage
# --------------------------------------------------------------------------- #

class PackedBlobs:
    """Many byte strings stored in a few numpy uint8 arrays; item i is returned by `blobs[i]`."""

    def __init__(self) -> None:
        self._chunks: list[np.ndarray] = []
        self._where: list[tuple[int, int, int]] = []   # per blob: (chunk, start, end)

    def add_chunk(self, blobs: list[bytes]) -> list[int]:
        """Store `blobs` as one array; returns the ids to look them up with."""
        ends = np.cumsum([len(b) for b in blobs]).tolist()
        starts = [0] + ends[:-1]
        chunk_id = len(self._chunks)
        self._chunks.append(np.frombuffer(b"".join(blobs), dtype=np.uint8))
        first = len(self._where)
        self._where += [(chunk_id, s, e) for s, e in zip(starts, ends)]
        return list(range(first, first + len(blobs)))

    def __len__(self) -> int:
        return len(self._where)

    def __getitem__(self, i: int) -> bytes:
        chunk, start, end = self._where[i]
        return self._chunks[chunk][start:end].tobytes()

    @property
    def nbytes(self) -> int:
        return sum(c.nbytes for c in self._chunks)


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

@dataclass
class SegmentReport:
    """What went into a dataset; saved in config.json so every run says exactly what it used."""
    split: str
    task: str
    n_official: int                    # official segments for this task (D-002)
    n_with_audio: int
    n_official_without_audio: int      # train only; dev/test must be 0
    official_without_audio_by_talk: dict[str, int] = field(default_factory=dict)
    n_rebuilt_audio: int = 0           # segments whose audio comes from the rebuilt talks, not the mirror
    n_text_mismatch_with_mirror: int = 0
    n_over_30s: int = 0                # duration > 30 s (Whisper window); dropped for train only
    audio_hours: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


class SegmentDataset:
    """Map-style dataset. Item i is {"audio": float32 array (16 kHz), "text": raw target string}.

    `df` has the official key (audio_filename, start, end), `duration` and `text`, one row per item, in the order of
    the items. Works as a torch Dataset without importing torch (only __len__ and __getitem__ are needed).
    """

    def __init__(self, df: pd.DataFrame, blobs: PackedBlobs, blob_ids: np.ndarray, report: SegmentReport):
        assert len(df) == len(blob_ids)
        self.df = df.reset_index(drop=True)
        self.blobs = blobs
        self.blob_ids = np.asarray(blob_ids)
        self.report = report
        self.texts = self.df["text"].tolist()

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int) -> dict:
        return {"audio": decode_wav(self.blobs[int(self.blob_ids[i])]), "text": self.texts[i]}

    def subset(self, indices) -> "SegmentDataset":
        """New dataset with the rows at `indices` (in that order). The audio is shared, not copied."""
        idx = np.asarray(indices, dtype=int)
        return SegmentDataset(self.df.iloc[idx], self.blobs, self.blob_ids[idx], self.report)

    def head(self, n: int | None) -> "SegmentDataset":
        """First n items (for smoke tests); the whole dataset if n is None."""
        return self if n is None else self.subset(np.arange(min(n, len(self))))


def _read_audio_bytes(rows: pd.DataFrame) -> tuple[PackedBlobs, np.ndarray]:
    """Read the WAV bytes of `rows` (columns `parquet`, `row`) into a PackedBlobs; ids are in the order of `rows`."""
    store = PackedBlobs()
    blob_ids = np.full(len(rows), -1, dtype=int)
    rows = rows.reset_index(drop=True)
    for parquet, grp in rows.groupby("parquet", sort=False):
        wanted = dict(zip(grp["row"].astype(int), grp.index))   # row in the file -> position in `rows`
        found, positions, seen = [], [], 0
        pf = pq.ParquetFile(REPO_ROOT / parquet)
        for batch in pf.iter_batches(batch_size=256, columns=["audio"]):
            col = batch.column("audio").field("bytes")
            for k in range(len(col)):
                if seen + k in wanted:
                    found.append(col[k].as_py())
                    positions.append(wanted[seen + k])
            seen += len(batch)
        if len(found) != len(wanted):
            raise RuntimeError(f"{parquet}: found {len(found)} of {len(wanted)} wanted rows")
        blob_ids[positions] = store.add_chunk(found)
    assert (blob_ids >= 0).all()
    return store, blob_ids


def _check_audio(store: PackedBlobs, blob_ids: np.ndarray) -> None:
    """Fail early (not hours into training) if any file is not 16 kHz mono 16-bit."""
    for i, b in enumerate(blob_ids):
        channels, width, rate, _ = wav_info(store[int(b)])
        if (channels, width, rate) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"item {i}: expected 16 kHz mono 16-bit WAV, got {rate} Hz, {channels} ch, {8 * width}-bit")


def load_segments(split: str, task: str, mirror_dir: Path = DEFAULT_DIR) -> SegmentDataset:
    """Official `split` segments with audio, targets taken from the official CSVs, raw (no normalization).

    transcribe: `asr_segments` (non-empty transcription). translate: `st_segments` (also a non-empty translation,
    D-002). Dev and test must be 100% covered by audio, otherwise this raises. For train, segments without audio
    (e.g. the two rebuilt talks are not on this machine) are left out and counted in `report`.
    """
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    joined, _ = join_mirror(split, mirror_dir)
    joined = joined[joined["status"] != "mirror_only"]
    audio_cols = ["parquet", "row", "source", "status", "text_exact"]
    if task == "transcribe":
        base = joined.rename(columns={"transcription": "text"})[KEY + ["duration", "text"] + audio_cols]
    else:
        base = st_segments(split)[KEY + ["duration", "translation"]].rename(columns={"translation": "text"})
        base = base.merge(joined[KEY + audio_cols], on=KEY, how="left", validate="one_to_one")
        assert base["status"].notna().all(), "an official translation segment is missing from the audio join"

    has_audio = (base["status"] == "matched").to_numpy()
    missing = base[~has_audio]
    if split != "train" and len(missing):
        raise RuntimeError(f"{split}: {len(missing)} official segments have no audio; dev/test must be 100% covered")
    if split == "train" and len(missing):
        print(f"WARNING: {len(missing)} official train segments have no audio and are left out "
              f"({missing[TALK].nunique()} talks: {sorted(missing[TALK].unique())[:5]})")

    kept = base[has_audio].reset_index(drop=True)
    store, blob_ids = _read_audio_bytes(kept)
    _check_audio(store, blob_ids)
    report = SegmentReport(
        split=split, task=task, n_official=len(base), n_with_audio=len(kept),
        n_official_without_audio=len(missing),
        official_without_audio_by_talk=missing[TALK].value_counts().sort_index().to_dict(),
        n_rebuilt_audio=int((kept["source"] == "rebuilt").sum()),
        n_text_mismatch_with_mirror=int((~kept["text_exact"].astype(bool)).sum()),
        n_over_30s=int((kept["duration"] > WHISPER_WINDOW_S).sum()),
        audio_hours=round(float(kept["duration"].sum()) / 3600, 3),
    )
    if split != "train" and report.n_over_30s:
        print(f"WARNING: {report.n_over_30s} {split} segments are longer than {WHISPER_WINDOW_S:.0f} s; "
              "they are kept (never filtered) and the feature extractor truncates them to 30 s")
    return SegmentDataset(kept[KEY + ["duration", "text"]], store, blob_ids, report)


# --------------------------------------------------------------------------- #
# Train-only filtering (pure, so it can be tested without a tokenizer)
# --------------------------------------------------------------------------- #

def train_filter_mask(durations, label_lengths, max_duration: float = WHISPER_WINDOW_S,
                      max_label_tokens: int = WHISPER_MAX_LABEL_TOKENS) -> tuple[np.ndarray, dict]:
    """Which TRAIN segments to keep: duration <= 30 s and label length <= 448 tokens (specials included).

    Returns (boolean mask, counts). The counts are not exclusive: a segment that is too long on both counts is in
    both `n_over_duration` and `n_over_label_len`; `n_dropped` counts each dropped segment once.
    """
    durations = np.asarray(durations, dtype=float)
    label_lengths = np.asarray(label_lengths, dtype=int)
    assert len(durations) == len(label_lengths)
    too_long_audio = durations > max_duration
    too_long_label = label_lengths > max_label_tokens
    keep = ~(too_long_audio | too_long_label)
    return keep, {
        "n_before": int(len(keep)),
        "n_over_duration": int(too_long_audio.sum()),
        "n_over_label_len": int(too_long_label.sum()),
        "n_dropped": int((~keep).sum()),
        "n_kept": int(keep.sum()),
        "max_duration_s": max_duration,
        "max_label_tokens": max_label_tokens,
    }

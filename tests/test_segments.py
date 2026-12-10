"""Tests for src.segments: WAV decoding, byte storage, the train filter, and (if data/ exists) the real splits.

Synthetic audio and hand-written strings only; the real-data tests are skipped on a machine without data/.
"""

import io
import wave
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.segments import (PackedBlobs, SegmentDataset, SegmentReport, decode_wav, load_segments, train_filter_mask,
                          wav_info)

REPO = Path(__file__).resolve().parent.parent


def make_wav(samples: np.ndarray, rate: int = 16000, channels: int = 1, width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------- WAV ---------

def test_decode_wav_round_trip():
    t = np.arange(16000) / 16000
    pcm = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    out = decode_wav(make_wav(pcm))
    assert out.dtype == np.float32
    assert out.shape == (16000,)
    assert np.array_equal(out, pcm.astype(np.float32) / 32768.0)
    assert out.min() >= -1.0 and out.max() < 1.0


def test_decode_wav_extremes_stay_in_range():
    out = decode_wav(make_wav(np.array([-32768, 0, 32767], dtype=np.int16)))
    assert out[0] == -1.0 and out[1] == 0.0 and out[2] < 1.0


def test_wav_info_reads_header():
    data = make_wav(np.zeros(800, dtype=np.int16))
    assert wav_info(data) == (1, 2, 16000, 800)


@pytest.mark.parametrize("kwargs", [{"rate": 8000}, {"channels": 2}])
def test_decode_wav_rejects_other_formats(kwargs):
    samples = np.zeros(400, dtype=np.int16)
    with pytest.raises(ValueError):
        decode_wav(make_wav(samples, **kwargs))


def test_decode_wav_rejects_8_bit():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(16000)
        w.writeframes(bytes(100))
    with pytest.raises(ValueError):
        decode_wav(buf.getvalue())


# ------------------------------------------------------- storage / dataset -----

def test_packed_blobs_returns_each_item_unchanged():
    store = PackedBlobs()
    ids_a = store.add_chunk([b"abc", b"", b"de"])
    ids_b = store.add_chunk([b"xyz"])
    assert ids_a == [0, 1, 2] and ids_b == [3]
    assert [store[i] for i in range(4)] == [b"abc", b"", b"de", b"xyz"]
    assert len(store) == 4 and store.nbytes == 8


def _tiny_dataset() -> SegmentDataset:
    waves = [np.full(n, v, dtype=np.int16) for n, v in ((1600, 100), (3200, -200), (800, 300))]
    store = PackedBlobs()
    ids = store.add_chunk([make_wav(w) for w in waves])
    df = pd.DataFrame({"audio_filename": ["t1", "t1", "t2"], "start": [0.0, 1.0, 0.0], "end": [0.1, 1.2, 0.05],
                       "duration": [0.1, 0.2, 0.05], "text": ["one", "two", "three"]})
    report = SegmentReport(split="dev", task="transcribe", n_official=3, n_with_audio=3, n_official_without_audio=0)
    return SegmentDataset(df, store, np.array(ids), report)


def test_dataset_item_has_decoded_audio_and_raw_text():
    ds = _tiny_dataset()
    assert len(ds) == 3
    item = ds[1]
    assert item["text"] == "two"
    assert item["audio"].shape == (3200,)
    assert item["audio"][0] == pytest.approx(-200 / 32768)


def test_dataset_subset_and_head_keep_audio_and_text_aligned():
    ds = _tiny_dataset()
    sub = ds.subset([2, 0])
    assert [sub[i]["text"] for i in range(2)] == ["three", "one"]
    assert sub[0]["audio"].shape == (800,)
    assert sub.df["audio_filename"].tolist() == ["t2", "t1"]
    assert len(ds.head(2)) == 2 and ds.head(None) is ds and len(ds.head(99)) == 3


# --------------------------------------------------------------- filter -------

def test_train_filter_keeps_boundary_values():
    keep, counts = train_filter_mask([30.0, 30.001, 5.0], [448, 10, 449])
    assert keep.tolist() == [True, False, False]
    assert counts["n_over_duration"] == 1 and counts["n_over_label_len"] == 1
    assert counts["n_dropped"] == 2 and counts["n_kept"] == 1 and counts["n_before"] == 3


def test_train_filter_counts_a_double_offender_once_in_n_dropped():
    keep, counts = train_filter_mask([31.0, 1.0], [500, 5])
    assert keep.tolist() == [False, True]
    assert counts["n_over_duration"] == 1 and counts["n_over_label_len"] == 1 and counts["n_dropped"] == 1


# ------------------------------------------------------------ real data -------

HAVE_DATA = (REPO / "data" / "mirrors" / "hediske" / "data").exists() and (REPO / "data" / "official" / "dev.csv").exists()
real = pytest.mark.skipif(not HAVE_DATA, reason="data/ not present on this machine")


@real
@pytest.mark.parametrize("split,task,n", [("dev", "transcribe", 731), ("test", "transcribe", 842),
                                          ("dev", "translate", 730), ("test", "translate", 841)])
def test_dev_and_test_are_fully_covered(split, task, n):
    ds = load_segments(split, task)
    r = ds.report
    assert len(ds) == n == r.n_official == r.n_with_audio
    assert r.n_official_without_audio == 0
    assert ds.df["text"].str.len().min() > 0


@real
def test_real_item_length_matches_duration():
    ds = load_segments("dev", "transcribe")
    for i in (0, len(ds) // 2, len(ds) - 1):
        item = ds[i]
        assert item["audio"].dtype == np.float32
        assert abs(len(item["audio"]) / 16000 - ds.df["duration"].iloc[i]) < 0.01

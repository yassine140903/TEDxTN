"""Tests for src.whisper that need no model weights and no download. Skipped where torch/transformers are absent."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.whisper import IGNORE_INDEX, SpeechCollator, build_labels  # noqa: E402

SOT = 50258   # <|startoftranscript|> in Whisper's multilingual vocabulary; only the value matters here


def test_build_labels_pads_with_minus_100_and_strips_start_token():
    labels = build_labels([[SOT, 7, 8, 9], [SOT, 5]], SOT)
    assert labels.tolist() == [[7, 8, 9], [5, IGNORE_INDEX, IGNORE_INDEX]]
    assert labels.dtype == torch.long


def test_build_labels_keeps_first_token_when_not_all_start_with_it():
    labels = build_labels([[SOT, 7], [3, 4]], SOT)
    assert labels.tolist() == [[SOT, 7], [3, 4]]


class StubExtractor:
    def __call__(self, audio, sampling_rate, return_tensors):
        assert sampling_rate == 16000 and return_tensors == "pt"
        return {"input_features": torch.zeros(len(audio), 80, 3000)}


class StubTokenizer:
    def __call__(self, texts):
        return {"input_ids": [[SOT, 1, 2, 3][: 2 + len(t)] for t in texts]}


class StubProcessor:
    feature_extractor = StubExtractor()
    tokenizer = StubTokenizer()


def test_collator_returns_features_and_labels():
    items = [{"audio": np.zeros(100, dtype=np.float32), "text": "a"},
             {"audio": np.zeros(200, dtype=np.float32), "text": "abcdef"}]
    batch = SpeechCollator(StubProcessor(), SOT)(items)
    assert batch["input_features"].shape == (2, 80, 3000)
    assert batch["labels"].tolist() == [[1, 2, IGNORE_INDEX], [1, 2, 3]]


def test_collator_without_labels_for_inference():
    batch = SpeechCollator(StubProcessor(), with_labels=False)([{"audio": np.zeros(10, dtype=np.float32), "text": "x"}])
    assert set(batch) == {"input_features"}


def test_real_feature_extractor_pads_and_truncates_to_30_seconds():
    transformers = pytest.importorskip("transformers")
    fe = transformers.WhisperFeatureExtractor()          # default config: built locally, nothing is downloaded
    short = np.random.default_rng(0).standard_normal(16000).astype(np.float32) * 0.1
    long = np.zeros(16000 * 31, dtype=np.float32)
    out = SpeechCollator(type("P", (), {"feature_extractor": fe, "tokenizer": None})(), with_labels=False)(
        [{"audio": short, "text": ""}, {"audio": long, "text": ""}])
    assert out["input_features"].shape == (2, 80, 3000)

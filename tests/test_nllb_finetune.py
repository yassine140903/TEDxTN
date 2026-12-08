"""Tests for the pieces of scripts/nllb_finetune.py that need no model or download (pair filter, dataset, folders)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("transformers")
pytest.importorskip("torch")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))   # the script imports whisper_finetune
spec = importlib.util.spec_from_file_location("nllb_finetune", REPO / "scripts" / "nllb_finetune.py")
nf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nf)


def seg() -> pd.DataFrame:
    return pd.DataFrame({
        "audio_filename": ["a", "a", "b", "b"], "start": [0.0, 1.0, 0.0, 40.0], "end": [1.0, 31.0, 30.0, 70.5],
        "duration": [1.0, 30.0, 30.0, 30.5],
        "transcription": ["t1", "t2", "t3", "t4"], "translation": ["e1", "e2", "e3", "e4"],
    })


def test_train_pairs_drops_only_segments_longer_than_30_s():
    pairs, counts = nf.train_pairs(seg(), 30.0)
    assert pairs["transcription"].tolist() == ["t1", "t2", "t3"]       # exactly 30 s is kept, like the Whisper filter
    assert counts == {"n_before": 4, "n_over_duration": 1, "n_dropped": 1, "n_kept": 3, "max_duration_s": 30.0}


def test_train_pairs_matches_the_whisper_filter_on_the_same_durations():
    from src.segments import train_filter_mask

    s = seg()
    whisper_keep, _ = train_filter_mask(s["duration"], [10] * len(s))   # label lengths far below the 448 limit
    assert len(nf.train_pairs(s, 30.0)[0]) == int(whisper_keep.sum())


def test_pair_dataset_has_the_columns_dev_evaluator_needs():
    ds = nf.PairDataset.from_segments(seg())
    assert len(ds) == 4 and ds[1] == {"src": "t2", "text": "e2"}
    assert list(ds.df.columns) == ["audio_filename", "start", "end", "duration", "src", "text"]
    assert len(ds.head(2)) == 2 and ds.head(None) is ds and ds.head(2)[1]["text"] == "e2"


class StubTokenizer:
    """Whitespace 'tokenizer': ids are word lengths + 10; pad id 1."""
    pad_token_id = 1

    def __call__(self, texts=None, text_target=None, max_length=None, truncation=False, padding=False,
                 return_tensors=None):
        import torch

        rows = [[len(w) + 10 for w in t.split()][:max_length] for t in (texts if texts is not None else text_target)]
        width = max(len(r) for r in rows)
        ids = torch.tensor([r + [self.pad_token_id] * (width - len(r)) for r in rows])
        return {"input_ids": ids} if text_target is not None else {"input_ids": ids, "attention_mask": (ids != 1).long()}


def test_collator_pads_labels_with_minus_100_truncates_and_shifts_decoder_inputs():
    coll = nf.PairCollator(StubTokenizer(), max_source_tokens=2, max_target_tokens=3, decoder_start_token_id=2)
    batch = coll([{"src": "a bb ccc", "text": "x yy zzz wwww"}, {"src": "a", "text": "x"}])
    assert batch["input_ids"].tolist() == [[11, 12], [11, 1]]
    assert batch["labels"].tolist() == [[11, 12, 13], [11, -100, -100]]
    assert batch["decoder_input_ids"].tolist() == [[2, 11, 12], [2, 11, 1]]   # </s> + labels shifted right, pad id 1
    assert np.asarray(batch["attention_mask"]).tolist() == [[1, 1], [1, 0]]


def test_output_dir_refuses_earlier_results_unless_overwrite(tmp_path):
    nf.prepare_output_dir(tmp_path / "missing", overwrite=False)       # nothing there: fine
    nf.prepare_output_dir(tmp_path, overwrite=False)                    # empty folder: fine
    (tmp_path / "checkpoint-250").mkdir()
    (tmp_path / "eval_predictions").mkdir()
    (tmp_path / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit):
        nf.prepare_output_dir(tmp_path, overwrite=False)
    nf.prepare_output_dir(tmp_path, overwrite=True)
    assert list(tmp_path.iterdir()) == []


def test_recipe_is_the_agreed_one():
    r = nf.RECIPE
    assert (r["learning_rate"], r["warmup_steps"], r["weight_decay"], r["label_smoothing"]) == (5e-5, 200, 0.01, 0.1)
    assert (r["train_batch_size"], r["gradient_accumulation_steps"], r["eval_batch_size"]) == (16, 2, 32)
    assert (r["max_steps"], r["eval_steps"], r["save_steps"], r["expected_train_pairs"]) == (2500, 250, 250, 15688)
    assert nf.BEST_METRIC["translate"] == ("bleu_ours", True)

"""Tests for the pieces of scripts/whisper_finetune.py that need transformers installed but no model or download."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("transformers")
pytest.importorskip("torch")

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("whisper_finetune", REPO / "scripts" / "whisper_finetune.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)


def test_resume_none_refuses_a_folder_with_checkpoints(tmp_path):
    (tmp_path / "checkpoint-250").mkdir()
    with pytest.raises(SystemExit):
        ft.pick_resume_checkpoint(tmp_path, "none", None)


def test_resume_none_starts_fresh_in_an_empty_or_missing_folder(tmp_path):
    assert ft.pick_resume_checkpoint(tmp_path, "none", None) is None
    assert ft.pick_resume_checkpoint(tmp_path / "missing", "none", None) is None


def test_resume_auto_picks_the_highest_step_not_the_alphabetical_last(tmp_path):
    for n in (250, 1000, 500):
        (tmp_path / f"checkpoint-{n}").mkdir()
    (tmp_path / "best").mkdir()
    assert ft.pick_resume_checkpoint(tmp_path, "auto", None) == str(tmp_path / "checkpoint-1000")
    assert ft.pick_resume_checkpoint(tmp_path / "missing", "auto", None) is None


class StubTokenizer:
    pad_token_id = 0
    eos_token_id = 0

    def batch_decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        words = {1: "a", 2: "b", 3: "c"}
        return [" " + " ".join(words[i] for i in row if i in words) + " " for row in ids]


class StubDev:
    df = pd.DataFrame({"audio_filename": ["t", "t"], "start": [0.0, 1.0], "end": [1.0, 2.0], "duration": [1.0, 1.0],
                       "text": ["a b", "c"]})

    def __len__(self):
        return 2


def test_dev_evaluator_saves_predictions_and_returns_metrics(tmp_path):
    ev = ft.DevEvaluator(StubDev(), StubTokenizer(), "transcribe", tmp_path)
    ev.trainer = SimpleNamespace(state=SimpleNamespace(global_step=250))
    out = ev(SimpleNamespace(predictions=np.array([[1, 2, 0, -100], [1, 0, -100, -100]])))
    assert out["wer_norm"] == pytest.approx(100 * 1 / 3)           # "a b" ok, "c" -> "a" is 1 error in 3 words
    assert {"cer_norm", "wer_raw", "cer_raw", "n_empty_hyp"} <= set(out)
    saved = pd.read_csv(tmp_path / "eval_predictions" / "step-250.csv", keep_default_na=False)
    assert saved["hyp"].tolist() == ["a b", "a"] and saved["ref"].tolist() == ["a b", "c"]
    assert list(saved.columns) == ["audio_filename", "start", "end", "duration", "ref", "hyp"]


def test_dev_evaluator_translate_returns_bleu_metrics(tmp_path):
    ev = ft.DevEvaluator(StubDev(), StubTokenizer(), "translate", tmp_path)
    ev.trainer = SimpleNamespace(state=SimpleNamespace(global_step=500))
    out = ev(SimpleNamespace(predictions=np.array([[1, 2], [3, 0]])))
    assert {"bleu_ours", "bleu_paper", "chrf_ours"} <= set(out)
    assert ft.BEST_METRIC["translate"] == ("bleu_ours", True) and ft.BEST_METRIC["transcribe"] == ("wer_norm", False)


def test_dev_evaluator_rejects_wrong_number_of_predictions(tmp_path):
    ev = ft.DevEvaluator(StubDev(), StubTokenizer(), "transcribe", tmp_path)
    ev.trainer = SimpleNamespace(state=SimpleNamespace(global_step=1))
    with pytest.raises(RuntimeError):
        ev(SimpleNamespace(predictions=np.array([[1, 2]])))


def test_step_timer_skips_steps_that_include_an_eval(monkeypatch):
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0])   # the 4.0 -> 10.0 gap contains an evaluation
    monkeypatch.setattr(ft.time, "monotonic", lambda: next(clock))
    timer = ft.StepTimer()
    for step in range(8):
        timer.on_step_end(None, None, None)
        if step == 4:
            timer.on_evaluate(None, None, None)
    assert timer.durations == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    s = timer.summary(steps_per_epoch=3600, max_steps=7200)
    assert s["sec_per_step"] == 1.0 and s["hours_per_epoch"] == 1.0 and s["hours_for_max_steps"] == 2.0

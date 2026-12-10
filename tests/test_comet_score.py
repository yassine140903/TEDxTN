"""Tests for the pure parts of scripts/comet_score.py (run discovery, gold-source join). COMET itself is not run."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import runs

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("comet_score", REPO / "scripts" / "comet_score.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)


def seg() -> pd.DataFrame:
    return pd.DataFrame({
        "audio_filename": ["a", "a", "b"], "start": [0.0, 2.5, 0.0], "end": [2.5, 5.0, 4.0], "duration": [2.5, 2.5, 4.0],
        "transcription": ["gold one", "gold two", "gold three"],
        "translation": ["ref one", "ref two", "ref three"],
    })


def preds(hyps=("h1", "h2", "h3"), order=(0, 1, 2)) -> pd.DataFrame:
    s = seg().iloc[list(order)].copy()
    s["text"] = s["translation"]
    return runs.predictions_frame(s, [hyps[i] for i in order])


def test_source_is_the_gold_transcription_in_the_order_of_the_predictions():
    out = cs.comet_inputs(preds(order=(2, 0, 1)), seg())
    assert out["src"].tolist() == ["gold three", "gold one", "gold two"]
    assert out["mt"].tolist() == ["h3", "h1", "h2"] and out["ref"].tolist() == ["ref three", "ref one", "ref two"]
    assert list(out.columns) == ["audio_filename", "start", "end", "src", "mt", "ref"]


def test_unmatched_key_fails_loudly():
    p = preds()
    p.loc[1, "start"] = 99.0
    with pytest.raises(ValueError, match="no official segment"):
        cs.comet_inputs(p, seg())


def test_ref_that_is_not_the_official_translation_fails():
    p = preds()
    p.loc[0, "ref"] = "something else"
    with pytest.raises(ValueError, match="differs from the official translation"):
        cs.comet_inputs(p, seg())


def make_run(path: Path, task: str = "translate", split: str = "dev") -> Path:
    path.mkdir(parents=True)
    runs.write_predictions(preds(), path / "predictions.csv")
    (path / "config.json").write_text(json.dumps({"task": task, "split": split}), encoding="utf-8")
    return path


def test_find_run_dirs_accepts_run_dirs_and_roots_without_duplicates(tmp_path):
    a, b = make_run(tmp_path / "root" / "a"), make_run(tmp_path / "root" / "sub" / "b")
    (tmp_path / "root" / "junk").mkdir()
    (tmp_path / "root" / "junk" / "predictions.csv").write_text("x\n", encoding="utf-8")   # no config.json: not a run
    found = cs.find_run_dirs([tmp_path / "root", a])
    assert found == sorted([a.resolve(), b.resolve()])
    assert cs.read_task_split(a) == ("translate", "dev")


def test_rewriting_a_run_removes_stale_comet_files(tmp_path):
    run = tmp_path / "r"
    segs = seg().assign(text=seg()["translation"])
    runs.write_run(run, runs.predictions_frame(segs, ["h1", "h2", "h3"]), "translate", {"task": "translate"})
    for f in runs.COMET_FILES:
        (run / f).write_text("old", encoding="utf-8")
    runs.write_run(run, runs.predictions_frame(segs, ["x", "y", "z"]), "translate", {"task": "translate"},
                   overwrite=True)
    assert not any((run / f).exists() for f in runs.COMET_FILES)
    assert cs.COMET_JSON == "comet.json" and cs.COMET_CSV == "comet_segments.csv"


def test_model_commit_from_snapshot_path():
    assert cs.model_commit("/hf/models--Unbabel--wmt22-comet-da/snapshots/abc123/checkpoints/model.ckpt") == "abc123"
    assert cs.model_commit("/some/local/model.ckpt") is None


class FakeComet:
    """Stands in for the COMET model: score = length of the hypothesis / 100, and it records what it was given."""
    calls = []

    def predict(self, samples, batch_size, gpus, progress_bar):
        FakeComet.calls.append(samples)
        scores = [len(x["mt"]) / 100 for x in samples]
        return type("Prediction", (), {"scores": scores, "system_score": sum(scores) / len(scores)})()


def run_main(monkeypatch, argv):
    monkeypatch.setattr(cs, "load_comet", lambda name: (FakeComet(), "abc123"))
    monkeypatch.setattr(cs, "comet_version", lambda: "9.9")
    monkeypatch.setattr(cs, "st_segments", lambda split: seg())
    monkeypatch.setattr(sys, "argv", ["comet_score.py", *argv])
    cs.main()


def test_main_writes_comet_files_scores_the_gold_source_and_skips_done_runs(tmp_path, monkeypatch):
    FakeComet.calls.clear()
    run = make_run(tmp_path / "root" / "a")
    make_run(tmp_path / "root" / "asr_run", task="transcribe")           # not a translation run: ignored
    run_main(monkeypatch, [str(tmp_path / "root"), "--gpus", "0"])
    info = json.loads((run / "comet.json").read_text(encoding="utf-8"))
    assert info["system_score"] == pytest.approx(0.02) and info["n_segments"] == 3 and info["split"] == "dev"
    assert info["model"] == cs.COMET_MODEL and info["unbabel_comet_version"] == "9.9" and info["model_commit"] == "abc123"
    assert info["source"] == cs.SOURCE_DEFINITION
    per_seg = pd.read_csv(run / "comet_segments.csv")
    assert list(per_seg.columns) == ["audio_filename", "start", "end", "comet"] and per_seg["comet"].tolist() == [0.02] * 3
    assert [x["src"] for x in FakeComet.calls[0]] == ["gold one", "gold two", "gold three"]
    assert not (tmp_path / "root" / "asr_run" / "comet.json").exists()
    assert not (run / "scores.json").exists()                                # scores.json is never touched

    run_main(monkeypatch, [str(tmp_path / "root")])                          # second pass: already done, skipped
    assert len(FakeComet.calls) == 1
    run_main(monkeypatch, [str(tmp_path / "root"), "--overwrite"])
    assert len(FakeComet.calls) == 2


def tiny_xlmr_encoder():
    """COMET's XLMREncoder around a tiny random XLM-R built like COMET builds it (no pooler), without any download."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    xlmr = pytest.importorskip("comet.encoders.xlmr")
    torch.manual_seed(0)
    cfg = transformers.XLMRobertaConfig(vocab_size=50, hidden_size=16, num_hidden_layers=2, num_attention_heads=2,
                                        intermediate_size=32, max_position_embeddings=40)
    enc = xlmr.XLMREncoder.__new__(xlmr.XLMREncoder)
    torch.nn.Module.__init__(enc)
    enc.model = transformers.XLMRobertaModel(cfg, add_pooling_layer=False).eval()
    ids = torch.tensor([[0, 5, 6, 7, 2], [0, 8, 2, 1, 1]])
    mask = (ids != 1).long()
    return xlmr, enc, ids, mask, transformers


def test_patched_xlmr_encoder_returns_what_comet_expects(monkeypatch):
    xlmr, enc, ids, mask, transformers = tiny_xlmr_encoder()
    original = xlmr.XLMREncoder.forward
    monkeypatch.setattr(xlmr.XLMREncoder, "forward", original)   # restored after the test
    if int(transformers.__version__.split(".")[0]) >= 5:   # the failure seen on Kaggle (transformers 5.26)
        with pytest.raises(ValueError, match="not enough values to unpack"):
            original(enc, ids, mask)
    cs.patch_xlmr_encoder()
    out = enc(ids, mask)
    ref = enc.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
    assert set(out) == {"sentemb", "wordemb", "all_layers", "attention_mask"}
    assert out["wordemb"].equal(ref.last_hidden_state) and out["sentemb"].equal(ref.last_hidden_state[:, 0, :])
    assert len(out["all_layers"]) == 3 and all(a.equal(b) for a, b in zip(out["all_layers"], ref.hidden_states))
    assert out["attention_mask"] is mask

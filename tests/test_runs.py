"""Tests for src.runs (run writing + scoring) and scripts/score_predictions.py. Hand-written strings only."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src import runs
from src.scoring import asr_scores

REPO = Path(__file__).resolve().parent.parent


def make_segments() -> pd.DataFrame:
    return pd.DataFrame({
        "audio_filename": ["talk_a", "talk_a", "talk_b"],
        "start": [0.0, 2.5, 0.0], "end": [2.5, 5.0, 4.0], "duration": [2.5, 2.5, 4.0],
        "text": ["a b c d e f g h i j", "x", "الولد ذهب الى السوق"],
    })


HYPS = ["a b c d e f g h i j", "y", "الولد ذهب الى المدرسة"]


# ------------------------------------------------------ predictions CSV -------

def test_predictions_round_trip_keeps_empty_hyp_and_awkward_text(tmp_path):
    segs = make_segments()
    segs["text"] = ['has, comma and "quotes"', "line one\nline two", "عربي"]
    preds = runs.predictions_frame(segs, ["", "NA", "عربي"])
    runs.write_predictions(preds, tmp_path / "p.csv")
    raw = (tmp_path / "p.csv").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")             # no BOM
    back = runs.read_predictions(tmp_path / "p.csv")
    assert back["hyp"].tolist() == ["", "NA", "عربي"]       # "" stays "", "NA" is not turned into NaN
    assert back["ref"].tolist() == segs["text"].tolist()
    assert list(back.columns) == ["audio_filename", "start", "end", "duration", "ref", "hyp"]


def test_predictions_frame_checks_lengths():
    with pytest.raises(ValueError):
        runs.predictions_frame(make_segments(), ["only one"])


def test_read_predictions_rejects_duplicate_keys(tmp_path):
    preds = runs.predictions_frame(make_segments(), HYPS)
    pd.concat([preds, preds.iloc[:1]]).to_csv(tmp_path / "p.csv", index=False)
    with pytest.raises(ValueError):
        runs.read_predictions(tmp_path / "p.csv")


# --------------------------------------------------------------- scoring -------

def test_per_talk_is_sum_over_sum_not_mean_of_rates():
    preds = runs.predictions_frame(make_segments(), HYPS)
    talk_a = runs.score_predictions(preds, "transcribe")["per_talk"].set_index("audio_filename").loc["talk_a"]
    # segment 1: 0/10 words wrong, segment 2: 1/1 wrong -> sum/sum = 1/11, a mean of rates would give 50
    assert talk_a["word_errors_raw"] == 1 and talk_a["ref_words_raw"] == 11
    assert talk_a["wer_raw"] == pytest.approx(100 * 1 / 11)
    assert talk_a["wer_norm"] == pytest.approx(100 * 1 / 11)
    assert talk_a["n_segments"] == 2


def test_per_talk_totals_add_up_to_corpus_counts():
    preds = runs.predictions_frame(make_segments(), HYPS)
    result = runs.score_predictions(preds, "transcribe")
    corpus = asr_scores(preds["ref"], preds["hyp"])
    assert result["per_talk"]["word_errors_raw"].sum() == (
        corpus["raw"]["word_substitutions"] + corpus["raw"]["word_deletions"] + corpus["raw"]["word_insertions"])
    assert result["per_talk"]["ref_words_norm"].sum() == corpus["normalized"]["ref_words"]


def test_per_utterance_has_ids_and_keys():
    preds = runs.predictions_frame(make_segments(), HYPS)
    per_utt = runs.score_predictions(preds, "transcribe")["per_utterance"]
    assert per_utt["id"].tolist()[1] == "talk_a|2.500|5.000"
    assert {"audio_filename", "start", "end", "wer_raw", "wer_norm", "word_errors_norm"} <= set(per_utt.columns)


def test_translate_scores_have_both_bleu_setups():
    segs = make_segments()
    segs["text"] = ["the cat sat on the mat", "we went to the market", "she reads a book"]
    preds = runs.predictions_frame(segs, ["The cat sat on the mat.", "we went to the market", "he reads a book"])
    result = runs.score_predictions(preds, "translate")
    assert set(result["scores"]["bleu"]) >= {"paper", "ours", "n_segments"}
    assert result["per_utterance"] is None and result["per_talk"] is None


def test_empty_hypotheses_are_counted():
    preds = runs.predictions_frame(make_segments(), ["", "y", "  "])
    assert runs.score_predictions(preds, "transcribe")["scores"]["n_empty_hyp"] == 2


# ----------------------------------------------------------- writing runs ------

def fake_config() -> dict:
    return runs.base_config({"task": "transcribe", "out": Path("x")}, model="m", task="transcribe")


def test_write_run_writes_all_files(tmp_path):
    preds = runs.predictions_frame(make_segments(), HYPS)
    scores = runs.write_run(tmp_path / "r", preds, "transcribe", fake_config())
    files = {p.name for p in (tmp_path / "r").iterdir()}
    assert files == {"predictions.csv", "config.json", "scores.json", "per_utterance.csv", "per_talk.csv"}
    on_disk = json.loads((tmp_path / "r" / "scores.json").read_text(encoding="utf-8"))
    assert on_disk["asr"]["raw"]["wer"] == scores["asr"]["raw"]["wer"]
    assert "script_breakdown" in on_disk and on_disk["n_segments"] == 3


def test_write_run_translate_has_no_asr_tables(tmp_path):
    segs = make_segments()
    segs["text"] = ["the cat", "a dog", "one two three"]
    runs.write_run(tmp_path / "r", runs.predictions_frame(segs, ["the cat", "a dog", "one two"]), "translate",
                   fake_config())
    assert {p.name for p in (tmp_path / "r").iterdir()} == {"predictions.csv", "config.json", "scores.json"}
    assert "bleu" in json.loads((tmp_path / "r" / "scores.json").read_text(encoding="utf-8"))


def test_write_run_refuses_to_overwrite_unless_asked(tmp_path):
    preds = runs.predictions_frame(make_segments(), HYPS)
    runs.write_run(tmp_path / "r", preds, "transcribe", fake_config())
    before = (tmp_path / "r" / "scores.json").read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        runs.write_run(tmp_path / "r", preds, "transcribe", fake_config())
    with pytest.raises(FileExistsError):
        runs.check_run_dir(tmp_path / "r")
    assert (tmp_path / "r" / "scores.json").read_text(encoding="utf-8") == before   # untouched by the refusal
    runs.write_run(tmp_path / "r", preds, "transcribe", fake_config(), overwrite=True)


def test_overwrite_with_other_task_leaves_no_stale_tables(tmp_path):
    segs = make_segments()
    runs.write_run(tmp_path / "r", runs.predictions_frame(segs, HYPS), "transcribe", fake_config())
    segs["text"] = ["the cat", "a dog", "one two three"]
    runs.write_run(tmp_path / "r", runs.predictions_frame(segs, ["the cat", "a dog", "one two"]), "translate",
                   fake_config(), overwrite=True)
    assert not (tmp_path / "r" / "per_utterance.csv").exists()
    assert not (tmp_path / "r" / "per_talk.csv").exists()


def test_empty_existing_dir_is_fine(tmp_path):
    (tmp_path / "r").mkdir()
    runs.check_run_dir(tmp_path / "r")


def test_config_has_provenance_fields():
    c = runs.finish_config(fake_config(), __import__("time").monotonic())
    assert set(c) >= {"args", "git", "versions", "started_utc", "finished_utc", "wall_time_s", "model", "task"}
    assert set(c["git"]) == {"commit", "dirty", "dirty_files"}
    assert {"python", "torch", "transformers", "accelerate", "jiwer", "sacrebleu", "pandas"} <= set(c["versions"])
    assert c["versions"]["jiwer"] and c["versions"]["pandas"]
    assert c["args"]["out"] == "x"                       # Path made JSON-friendly
    json.dumps(c)


# ----------------------------------------------------------------- names -------

def test_default_run_name_hub_and_local(tmp_path):
    assert runs.default_run_name("openai/whisper-small", "transcribe", "dev") == "zeroshot_whisper-small_transcribe_dev"
    best = tmp_path / "asr_ft" / "best"
    best.mkdir(parents=True)
    assert runs.default_run_name(str(best), "translate", "test") == "ft_asr_ft_translate_test"
    ckpt = tmp_path / "asr_ft" / "checkpoint-500"
    ckpt.mkdir()
    assert runs.default_run_name(str(ckpt), "transcribe", "dev") == "ft_asr_ft_transcribe_dev"


# ------------------------------------------------------------- rescoring CLI ---

def test_rescoring_cli_matches_inference_time_scores(tmp_path):
    preds = runs.predictions_frame(make_segments(), ["", "y", "الولد ذهب الى المدرسة"])
    scores = runs.write_run(tmp_path / "r", preds, "transcribe", fake_config())
    out = tmp_path / "again"
    cmd = [sys.executable, str(REPO / "scripts" / "score_predictions.py"), "--predictions",
           str(tmp_path / "r" / "predictions.csv"), "--task", "transcribe", "--out-dir", str(out)]
    done = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    again = json.loads((out / "scores.json").read_text(encoding="utf-8"))
    assert again == json.loads(json.dumps(scores))      # same code path, same numbers (empty hyp included)
    assert (out / "per_talk.csv").exists() and (out / "rescore_config.json").exists()
    second = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    assert second.returncode != 0 and "FileExistsError" in second.stderr   # no silent overwrite


# ------------------------------------------------------------------ git --------

def test_git_info_dirty_flag_ignores_results_but_not_sources(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    git("add", "a.py")
    git("commit", "-q", "-m", "init")
    clean = runs.git_info(tmp_path)
    assert len(clean["commit"]) == 40 and clean["dirty"] is False
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "run.csv").write_text("a\n", encoding="utf-8")
    assert runs.git_info(tmp_path)["dirty"] is False          # run outputs do not count
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")
    assert runs.git_info(tmp_path)["dirty"] is True           # a new, uncommitted source file does
    assert runs.git_info(tmp_path / "nope")["commit"] is None

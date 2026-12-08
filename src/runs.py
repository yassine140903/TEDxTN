"""Writing and scoring a run: one code path for Whisper inference, rescoring from a CSV, and later the MT cascade.

A run lives in `results/<run_name>/`:
    predictions.csv   audio_filename,start,end,duration,ref,hyp   (UTF-8; ref = raw official text)
    config.json       everything needed to repeat or audit the run (see `base_config`)
    scores.json       transcribe: {"asr": asr_scores, "script_breakdown": ...}   translate: {"bleu": bleu_scores}
    per_utterance.csv one row per segment with its errors              (transcribe only)
    per_talk.csv      per-talk WER/CER = sum(errors) / sum(reference units), NOT a mean of per-segment rates
    comet.json, comet_segments.csv   translate only, added later by scripts/comet_score.py (not written here)

This module never imports torch or transformers, so rescoring works on any machine.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import KEY, TALK
from src.scoring import asr_scores, bleu_scores, per_utterance_asr, script_breakdown

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "results"
PREDICTION_COLUMNS = KEY + ["duration", "ref", "hyp"]
TASKS = ("transcribe", "translate")
# files this module writes into a run dir; only these are removed when a run is overwritten
SCORE_FILES = ("scores.json", "per_utterance.csv", "per_talk.csv")
RUN_FILES = ("predictions.csv", "config.json") + SCORE_FILES
# written next to a run by scripts/comet_score.py; they describe the predictions, so a rewrite of the run removes them
COMET_FILES = ("comet.json", "comet_segments.csv")
LIBRARIES = ("torch", "transformers", "accelerate", "jiwer", "sacrebleu", "pandas", "huggingface_hub")


# --------------------------------------------------------------------------- #
# Predictions table
# --------------------------------------------------------------------------- #

def predictions_frame(segments: pd.DataFrame, hyps: list[str]) -> pd.DataFrame:
    """Official key + duration + reference (`segments["text"]`) + hypotheses, in the order of `segments`."""
    if len(segments) != len(hyps):
        raise ValueError(f"{len(segments)} segments but {len(hyps)} hypotheses")
    out = segments[KEY + ["duration"]].copy()
    out["ref"] = segments["text"].to_numpy()
    out["hyp"] = [("" if h is None else str(h)) for h in hyps]
    return out.reset_index(drop=True)[PREDICTION_COLUMNS]


def default_run_name(model: str, task: str, split: str) -> str:
    """`zeroshot_whisper-small_transcribe_dev` for a hub model, `ft_<run>_transcribe_dev` for a local checkpoint.

    A local path like `<run>/best` or `<run>/checkpoint-1000` is named after the run folder above it.
    """
    path = Path(model)
    if path.is_dir():
        folder = path.parent if path.name == "best" or path.name.startswith("checkpoint-") else path
        return f"ft_{folder.name}_{task}_{split}"
    return f"zeroshot_{model.rstrip('/').split('/')[-1]}_{task}_{split}"


def write_predictions(df: pd.DataFrame, path: Path) -> None:
    """UTF-8, no BOM, LF line endings; text with commas or quotes is quoted by pandas."""
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"predictions are missing columns {missing}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df[PREDICTION_COLUMNS].to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def read_predictions(path: Path) -> pd.DataFrame:
    """Read a predictions CSV. Empty cells stay "" (an empty hypothesis is a hypothesis, not a missing value)."""
    df = pd.read_csv(path, dtype={TALK: str, "ref": str, "hyp": str}, keep_default_na=False, encoding="utf-8")
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for c in ("start", "end", "duration"):
        df[c] = df[c].astype(float)
    if df.duplicated(KEY).any():
        raise ValueError(f"{path}: duplicate (audio_filename, start, end) keys")
    return df[PREDICTION_COLUMNS]


# --------------------------------------------------------------------------- #
# Scoring (the single place where predictions become numbers)
# --------------------------------------------------------------------------- #

def per_talk_table(per_utt: pd.DataFrame, talks: pd.Series) -> pd.DataFrame:
    """Per-talk WER/CER for both views: 100 * sum(errors) / sum(reference units).

    `per_utt` comes from `per_utterance_asr` and `talks` gives the talk of each of its rows (same length and order).
    Averaging per-segment rates instead would let a 2-word segment weigh as much as a 60-word one.
    """
    d = per_utt.copy()
    d[TALK] = np.asarray(talks)
    sums = d.groupby(TALK, sort=True).agg(
        n_segments=("id", "size"),
        **{f"{col}_{v}": (f"{col}_{v}", "sum")
           for v in ("raw", "norm") for col in ("word_errors", "ref_words", "char_errors", "ref_chars")},
    )
    for v in ("raw", "norm"):
        for rate, errors, units in (("wer", "word_errors", "ref_words"), ("cer", "char_errors", "ref_chars")):
            denominator = sums[f"{units}_{v}"]
            sums[f"{rate}_{v}"] = 100.0 * sums[f"{errors}_{v}"] / denominator.where(denominator > 0)  # NaN if 0 units
    return sums.reset_index()


def score_predictions(preds: pd.DataFrame, task: str) -> dict:
    """Score a predictions table. Returns {"scores": dict, "per_utterance": DataFrame|None, "per_talk": DataFrame|None}."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    refs, hyps = preds["ref"].tolist(), preds["hyp"].tolist()
    n_empty_hyp = int(sum(not str(h).strip() for h in hyps))
    if task == "translate":
        scores = {"task": task, "n_segments": len(preds), "n_empty_hyp": n_empty_hyp,
                  "bleu": bleu_scores(refs, hyps)}
        return {"scores": scores, "per_utterance": None, "per_talk": None}
    ids = [f"{t}|{s:.3f}|{e:.3f}" for t, s, e in zip(preds[TALK], preds["start"], preds["end"])]
    per_utt = per_utterance_asr(refs, hyps, ids=ids)
    scores = {"task": task, "n_segments": len(preds), "n_empty_hyp": n_empty_hyp,
              "asr": asr_scores(refs, hyps), "script_breakdown": script_breakdown(refs, hyps)}
    per_utt_out = per_utt.copy()
    per_utt_out.insert(1, TALK, preds[TALK].to_numpy())
    per_utt_out.insert(2, "start", preds["start"].to_numpy())
    per_utt_out.insert(3, "end", preds["end"].to_numpy())
    return {"scores": scores, "per_utterance": per_utt_out, "per_talk": per_talk_table(per_utt, preds[TALK])}


def headline(task: str, scores: dict) -> str:
    """One line with the numbers worth printing at the end of a run."""
    tail = f"(n={scores['n_segments']}, empty hyp={scores['n_empty_hyp']})"
    if task == "transcribe":
        a = scores["asr"]
        return (f"WER norm {a['normalized']['wer']:.2f}  CER norm {a['normalized']['cer']:.2f}  |  "
                f"WER raw {a['raw']['wer']:.2f}  CER raw {a['raw']['cer']:.2f}  {tail}")
    b = scores["bleu"]
    return f"BLEU ours {b['ours']['bleu']:.2f}  paper {b['paper']['bleu']:.2f}  chrF ours {b['ours']['chrf']:.2f}  {tail}"


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"cannot serialize {type(x)}")


def write_json(path: Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default) + "\n",
                          encoding="utf-8")


def check_run_dir(run_dir: Path, overwrite: bool = False, files: tuple[str, ...] = RUN_FILES) -> None:
    """Refuse to touch a run dir that already has results, unless `overwrite`. Call it BEFORE the slow part."""
    run_dir = Path(run_dir)
    existing = [f for f in files if (run_dir / f).exists()]
    if existing and not overwrite:
        raise FileExistsError(f"{run_dir} already has {existing}. Use a new --run-name or pass --overwrite.")


def write_scores(out_dir: Path, preds: pd.DataFrame, task: str, overwrite: bool = False) -> dict:
    """Score `preds` and write scores.json (+ per_utterance.csv, per_talk.csv for transcribe) into `out_dir`."""
    out_dir = Path(out_dir)
    check_run_dir(out_dir, overwrite, SCORE_FILES)
    result = score_predictions(preds, task)
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in SCORE_FILES:   # a rescore must not leave a stale table from an earlier run behind
        (out_dir / f).unlink(missing_ok=True)
    write_json(out_dir / "scores.json", result["scores"])
    if result["per_utterance"] is not None:
        result["per_utterance"].to_csv(out_dir / "per_utterance.csv", index=False, encoding="utf-8",
                                       lineterminator="\n")
        result["per_talk"].to_csv(out_dir / "per_talk.csv", index=False, encoding="utf-8", lineterminator="\n")
    return result["scores"]


def write_run(run_dir: Path, preds: pd.DataFrame, task: str, config: dict, overwrite: bool = False) -> dict:
    """Write predictions.csv, config.json and all scores for one run. Returns the scores dict."""
    run_dir = Path(run_dir)
    check_run_dir(run_dir, overwrite)
    run_dir.mkdir(parents=True, exist_ok=True)
    for f in ("config.json",) + COMET_FILES:   # new predictions: COMET scores of the old ones would be stale
        (run_dir / f).unlink(missing_ok=True)
    write_predictions(preds, run_dir / "predictions.csv")
    scores = write_scores(run_dir, preds, task, overwrite=True)
    write_json(run_dir / "config.json", config)
    return scores


# --------------------------------------------------------------------------- #
# Config / provenance
# --------------------------------------------------------------------------- #

def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_info(repo_root: Path = REPO_ROOT) -> dict:
    """Commit of the repo and whether the working tree differs from it.

    Run outputs under `results/` are ignored (a run writes them itself); any other modified or untracked file, e.g.
    a new source file that is not committed yet, makes the tree "dirty".
    """
    def run(*args: str) -> str | None:
        try:
            r = subprocess.run(["git", "-C", str(repo_root), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    if status is None:
        return {"commit": commit, "dirty": None, "dirty_files": None}
    changed = [line for line in status.splitlines() if not line[3:].startswith("results/")]
    return {"commit": commit, "dirty": bool(changed), "dirty_files": changed[:20]}


def library_versions() -> dict:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for name in LIBRARIES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def base_config(args: dict, **fields) -> dict:
    """Provenance shared by every run: all CLI arguments, git state, library versions, UTC start time.

    `fields` are run-specific entries (model, task, language, decoding, split, counts, device, ...).
    Call `finish_config` when the run is over to add the wall time.
    """
    return {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in args.items()},
            **fields,
            "git": git_info(), "versions": library_versions(),
            "started_utc": utc_now()}


def finish_config(config: dict, started_monotonic: float) -> dict:
    """Add the end time and the wall time since `started_monotonic` (a `time.monotonic()` reading)."""
    config["finished_utc"] = utc_now()
    config["wall_time_s"] = round(time.monotonic() - started_monotonic, 1)
    return config

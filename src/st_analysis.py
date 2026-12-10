"""Speech-translation error analysis on saved predictions (Part B): which system is better, where, and why.

Works on predictions tables (`src.runs.read_predictions`) plus the saved per-segment COMET scores and the saved ASR
outputs; no audio, no model. BLEU and chrF here always use the "ours" setup of `src.scoring` (lowercase, no
punctuation on both sides, sacreBLEU defaults; D-006), so a group score is comparable with the headline scores.

  * `st_segment_table`: one row per segment with reference, hypothesis, per-segment chrF, per-segment COMET.
  * `bleu_stats` / `bleu_from_stats`: BLEU from per-segment n-gram counts, so thousands of bootstrap draws are cheap.
  * `score_difference_ci`: paired bootstrap of the BLEU and COMET difference between two systems, by segment or talk.
  * `scores_by_group`: BLEU / chrF / COMET of several systems inside groups of segments (talk, duration, WER, ...).
  * `latin_share`, `share_group`, `within_talk_slope`: code-switching level of a segment (from its gold transcription)
    and its effect; `rank_correlation`: Spearman.
  * `error_origin`: is a cascade error due to the ASR or to the MT? Read from the judgement of the oracle cascade.
  * `output_flags`: automatic alarms on an output: empty, loop, far too long, far too short, Arabic letters left,
    negation or number that does not match the reference.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF

from src.asr_analysis import max_consecutive_repeat
from src.data import KEY, TALK
from src.normalize import normalize, script_of
from src.scoring import _remove_punctuation

_BLEU, _CHRF = BLEU(), CHRF()


def scored_text(text: str) -> str:
    """The text that BLEU / chrF "ours" compare: no punctuation, lowercase."""
    return _remove_punctuation(str(text)).lower()


# --------------------------------------------------------------------------- #
# Per-segment table
# --------------------------------------------------------------------------- #

def segment_chrf(ref: str, hyp: str) -> float:
    """chrF of one segment, "ours" setup. Preferred to sentence BLEU, which is 0 for most short segments."""
    return _CHRF.corpus_score([scored_text(hyp)], [[scored_text(ref)]]).score


def st_segment_table(preds: pd.DataFrame, comet: pd.DataFrame | None = None) -> pd.DataFrame:
    """`preds` + columns chrf (per segment) and comet (if given, joined on the key; every segment must have one)."""
    out = preds.copy()
    out["chrf"] = [segment_chrf(r, h) for r, h in zip(out["ref"], out["hyp"])]
    if comet is not None:
        key = [preds[TALK], preds["start"].round(3), preds["end"].round(3)]
        table = comet.assign(start=comet["start"].round(3), end=comet["end"].round(3)).set_index(KEY)["comet"]
        out["comet"] = table.reindex(pd.MultiIndex.from_arrays(key)).to_numpy()
        if out["comet"].isna().any():
            raise ValueError(f"{int(out['comet'].isna().sum())} segments have no COMET score")
    return out


# --------------------------------------------------------------------------- #
# BLEU from per-segment counts, and bootstrap
# --------------------------------------------------------------------------- #

def bleu_stats(refs: Iterable[str], hyps: Iterable[str]) -> np.ndarray:
    """One row per segment: [hyp length, ref length, 4 matched n-gram counts, 4 total n-gram counts]."""
    rows = []
    for r, h in zip(refs, hyps):
        s = _BLEU.corpus_score([scored_text(h)], [[scored_text(r)]])
        rows.append([s.sys_len, s.ref_len, *s.counts, *s.totals])
    return np.array(rows, dtype=np.int64).reshape(-1, 10)


def bleu_from_stats(total: np.ndarray) -> float:
    """Corpus BLEU from the column sums of `bleu_stats` (same formula and smoothing as sacreBLEU's default)."""
    t = [int(x) for x in total]
    return BLEU.compute_bleu(correct=t[2:6], total=t[6:10], sys_len=t[0], ref_len=t[1], smooth_method="exp",
                             effective_order=False).score


def score_difference_ci(a: pd.DataFrame, b: pd.DataFrame, n_boot: int = 2000, seed: int = 42,
                        by_talk: bool = False) -> dict:
    """Paired bootstrap of score(b) - score(a), for BLEU ("ours") and COMET, from two `st_segment_table` tables.

    Resamples segments, or whole talks with `by_talk` (segments of one talk share a speaker and a recording, so
    resampling segments understates the uncertainty; with 6 test talks the by-talk interval is itself rough).
    Returns {"bleu": {difference, ci_low, ci_high}, "comet": {...}, "n_units": int}, positive when b is better.
    """
    if not a[KEY].reset_index(drop=True).equals(b[KEY].reset_index(drop=True)):
        raise ValueError("the two tables do not hold the same segments in the same order")
    if list(a["ref"]) != list(b["ref"]):
        raise ValueError("the two tables do not have the same references")
    units = pd.factorize(a[TALK])[0] if by_talk else np.arange(len(a))
    n = int(units.max()) + 1

    def per_unit(x: np.ndarray) -> np.ndarray:
        out = np.zeros((n,) + x.shape[1:], dtype=x.dtype)
        np.add.at(out, units, x)
        return out

    sa, sb = (per_unit(bleu_stats(t["ref"], t["hyp"])) for t in (a, b))
    comet_diff = per_unit((b["comet"] - a["comet"]).to_numpy(dtype=float))
    size = per_unit(np.ones(len(a)))

    draws = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    bleu = [bleu_from_stats(sb[d].sum(axis=0)) - bleu_from_stats(sa[d].sum(axis=0)) for d in draws]
    comet = comet_diff[draws].sum(axis=1) / size[draws].sum(axis=1)

    def summary(observed: float, sample) -> dict:
        low, high = np.percentile(sample, [2.5, 97.5])
        return {"difference": float(observed), "ci_low": float(low), "ci_high": float(high)}

    return {"bleu": summary(bleu_from_stats(sb.sum(axis=0)) - bleu_from_stats(sa.sum(axis=0)), bleu),
            "comet": summary(comet_diff.sum() / size.sum(), comet), "n_units": n}


def scores_by_group(tables: dict[str, pd.DataFrame], groups: pd.Series, metric: str = "bleu") -> pd.DataFrame:
    """One row per group (order of first appearance, or of the categories), one column per system + n_segments.

    metric: "bleu" / "chrf" = corpus score of the group's segments; "comet" = mean. `groups` is aligned by position.
    Small groups give unstable BLEU: always read it next to n_segments.
    """
    g = groups.reset_index(drop=True)
    names = list(g.cat.categories) if isinstance(g.dtype, pd.CategoricalDtype) else list(dict.fromkeys(g.dropna()))
    rows = {}
    for name in names:
        m = (g == name).to_numpy()
        if not m.any():
            continue
        row = {"n_segments": int(m.sum())}
        for system, t in tables.items():
            sub = t[m]
            if metric == "bleu":
                row[system] = bleu_from_stats(bleu_stats(sub["ref"], sub["hyp"]).sum(axis=0))
            elif metric == "chrf":
                row[system] = _CHRF.corpus_score([scored_text(h) for h in sub["hyp"]],
                                                 [[scored_text(r) for r in sub["ref"]]]).score
            elif metric == "comet":
                row[system] = float(sub["comet"].mean())
            else:
                raise ValueError(f"unknown metric {metric!r}")
        rows[name] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out["n_segments"] = out["n_segments"].astype(int)
    return out


# --------------------------------------------------------------------------- #
# Code-switching level of a segment
# --------------------------------------------------------------------------- #

def latin_share(transcription: str) -> float:
    """Share of Latin-script words (French / English) in a gold transcription, after the scoring normalization."""
    words = normalize(transcription).split()
    return sum(script_of(w) == "latin" for w in words) / len(words) if words else 0.0


def share_group(shares: pd.Series) -> pd.Series:
    """Categories 0 %, ]0, 25 %], ]25, 50 %], ]50, 100 %[ and 100 %: unlike `asr_analysis.wer_by_latin_share`, the
    segments entirely in Latin script stand apart, because a purely French segment holds no code-switching."""
    return pd.cut(shares, [-1.0, 0.0, 0.25, 0.5, 1.0 - 1e-9, 1.0],
                  labels=["0 %", "0-25 %", "25-50 %", "50-99 %", "100 %"])


def within_talk_slope(values: pd.Series, x: pd.Series, talks: pd.Series) -> float:
    """Least-squares slope of `values` on `x` after removing each talk's mean from both: the effect of `x` at equal
    talk, so a talk that is at once easy and rich in French does not create the slope by itself."""
    v, u = (pd.Series(np.asarray(s, dtype=float)) for s in (values, x))
    g = np.asarray(talks)
    v, u = v - v.groupby(g).transform("mean"), u - u.groupby(g).transform("mean")
    return float((v * u).sum() / (u ** 2).sum())


def rank_correlation(a: pd.Series, b: pd.Series) -> float:
    """Spearman correlation (Pearson on average ranks), without scipy."""
    return float(pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank()))


# --------------------------------------------------------------------------- #
# Automatic alarms on the outputs
# --------------------------------------------------------------------------- #

_NEGATION = re.compile(r"\b(?:not|no|never|nothing|nobody|none|neither|nor|without|cannot)\b|n['’]t\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d+")


def has_negation(text: str) -> bool:
    return bool(_NEGATION.search(text))


def numbers_in(text: str) -> set[str]:
    """Numbers written with digits ("2 000" and "2,000" count as 2000)."""
    return set(_NUMBER.findall(re.sub(r"(?<=\d)[ ,.](?=\d{3}\b)", "", text)))


def output_flags(preds: pd.DataFrame, min_repeats: int = 3, length_ratio: float = 2.0, min_extra: int = 5) -> pd.DataFrame:
    """One boolean column per alarm (index of `preds`). Loop and too_long use the same rule as the ASR notebook.

    * negation: exactly one of reference and output holds a negation word. Alarm only: a paraphrase can be correct.
    * numbers: the reference holds digits and the output does not hold the same ones. "two" for "2" also raises it.
    """
    rows = []
    for ref, hyp in zip(preds["ref"], preds["hyp"]):
        r, h = scored_text(ref).split(), scored_text(hyp).split()
        repeat = max_consecutive_repeat(h)[0]
        rows.append({
            "empty": not h,
            "loop": repeat >= min_repeats and repeat > max_consecutive_repeat(r)[0],
            "too_long": len(h) > length_ratio * len(r) + min_extra,
            "too_short": bool(h) and len(r) > length_ratio * len(h) + min_extra,
            "arabic_left": any(script_of(w) == "arabic" for w in h),
            "negation": bool(h) and has_negation(ref) != has_negation(hyp),
            "numbers": bool(h) and bool(numbers_in(ref)) and numbers_in(ref) != numbers_in(hyp),
        })
    return pd.DataFrame(rows, index=preds.index)


# --------------------------------------------------------------------------- #
# Judged sample
# --------------------------------------------------------------------------- #

JUDGEMENTS = ("faux", "partiel", "correct")   # from worst to best


def error_origin(cascade: str, oracle: str) -> str:
    """Where a cascade's error comes from, given the judgements of the real cascade and of the oracle cascade (same MT,
    perfect transcription): "aucune" (no error), "ASR" (the oracle is correct), "ASR + MT" (the oracle is better but
    not correct), "MT" (the oracle is no better, so a perfect transcription would not have helped)."""
    c, o = JUDGEMENTS.index(cascade), JUDGEMENTS.index(oracle)
    if cascade == "correct":
        return "aucune"
    if oracle == "correct":
        return "ASR"
    return "ASR + MT" if o > c else "MT"

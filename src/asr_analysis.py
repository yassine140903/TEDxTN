"""ASR error analysis on saved predictions (Part A): what kind of errors, where, and how many are only conventions.

Everything here works on a predictions table (`src.runs.read_predictions`), with no audio and no model, so the
notebook can call the same functions as `scripts/asr_error_analysis.py`. The analyses:

  * `normalization_sensitivity`: WER/CER under stricter normalizations (ta marbuta, alef maqsura, hamza seats,
    hesitations, letter elongation). The drop from the default WER estimates how many "errors" are spelling
    conventions rather than recognition mistakes; Tunisian has no standard orthography.
  * `substitution_pairs` + `classify_substitution`: every substituted word pair, labelled as a script switch (French
    word written in Arabic letters or the reverse), an orthographic variant, a near miss (1 character), or other.
  * `segmentation_events`: two reference words written as one hypothesis word or the reverse (clitics such as
    "باش" + verb, "و" + word), which cost 2 word errors while being a spacing convention.
  * `loop_flags`: hypotheses that repeat an n-gram 3+ times in a row (absent from the reference) or are far longer
    than the reference: Whisper's repetition loops and hallucinations.
  * `oov_breakdown`: error rate on reference words seen vs never seen in the train transcriptions.
  * `length_buckets`: WER by segment duration.

All word-level comparisons use the default scoring normalization (`src.normalize.DEFAULT_STEPS`) unless stated.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

import jiwer
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from src.normalize import DEFAULT_STEPS, normalize, script_of
from src.scoring import asr_scores

# --------------------------------------------------------------------------- #
# Stricter normalizations
# --------------------------------------------------------------------------- #

_HAMZA_SEATS = str.maketrans({"ؤ": "و", "ئ": "ي", "ء": ""})
_ELONGATION = re.compile(r"(\w)\1{2,}")   # 3+ identical letters -> 2 ("بااااهي" style elongation)


def _extra(text: str, hamza: bool, elongation: bool) -> str:
    if hamza:
        text = text.translate(_HAMZA_SEATS)
    if elongation:
        text = _ELONGATION.sub(r"\1\1", text)
    return " ".join(text.split())


_LONG_VOWELS = str.maketrans({"ا": "", "و": "", "ي": "", "ى": "", "ؤ": "", "ئ": "", "ء": "", "ة": "ه"})
_DOUBLED = re.compile(r"(.)\1+")


def consonant_skeleton(token: str) -> str:
    """Arabic-script token without long-vowel letters (ا و ي ى), hamza forms, and doubled letters; ة -> ه.

    Tunisian has no standard spelling, and most variants in this corpus differ exactly there: متع/متاع, موش/مش,
    باش/بش, هذايا/هذيا, لي/اللي. Two words with the same skeleton are treated as spelling variants of one word. This
    is an UPPER BOUND: a few distinct words share a skeleton (e.g. ما/وما differ by a real conjunction). Latin-script
    tokens are returned unchanged; a token that would become empty is kept as is.
    """
    if script_of(token) != "arabic":
        return token
    return _DOUBLED.sub(r"\1", token.translate(_LONG_VOWELS)) or token


def skeleton_text(text: str) -> str:
    """Default normalization, then `consonant_skeleton` on every token."""
    return " ".join(consonant_skeleton(t) for t in normalize(text).split())


ORTHO_STEPS = DEFAULT_STEPS[:4] + ("unify_ta_marbuta", "unify_alef_maqsura") + DEFAULT_STEPS[4:]
NO_HES_STEPS = DEFAULT_STEPS[:3] + ("remove_hesitations",) + DEFAULT_STEPS[3:]
VARIANTS = {
    # name: (normalize steps, also unify hamza seats + elongation?)
    "default": (DEFAULT_STEPS, False),
    "+ta_marbuta+alef_maqsura": (ORTHO_STEPS, False),
    "+ta_marbuta+alef_maqsura+hamza+elongation": (ORTHO_STEPS, True),
    "+hesitations_removed": (NO_HES_STEPS, False),
    "all_of_the_above": (DEFAULT_STEPS[:3] + ("remove_hesitations",) + ORTHO_STEPS[3:], True),
}


def strict_normalize(text: str, steps: Iterable[str] = ORTHO_STEPS, extra: bool = True) -> str:
    """Default normalization + ta marbuta/alef maqsura (+ hamza seats and elongation when `extra`)."""
    return _extra(normalize(text, steps), hamza=extra, elongation=extra)


def normalization_sensitivity(preds: pd.DataFrame) -> pd.DataFrame:
    """Corpus WER/CER of one system under each normalization in `VARIANTS` (already-normalized text is passed to
    `asr_scores` with an identity-like recipe: only collapse_whitespace)."""
    rows = []
    for name, (steps, extra) in VARIANTS.items():
        refs = [_extra(normalize(r, steps), extra, extra) for r in preds["ref"]]
        hyps = [_extra(normalize(h, steps), extra, extra) for h in preds["hyp"]]
        s = asr_scores(refs, hyps, normalize_steps=("collapse_whitespace",))["normalized"]
        rows.append({"normalization": name, "wer": s["wer"], "cer": s["cer"], "ref_words": s["ref_words"]})
    refs, hyps = [skeleton_text(r) for r in preds["ref"]], [skeleton_text(h) for h in preds["hyp"]]
    s = asr_scores(refs, hyps, normalize_steps=("collapse_whitespace",))["normalized"]
    rows.append({"normalization": "consonant_skeleton (upper bound)", "wer": s["wer"], "cer": s["cer"],
                 "ref_words": s["ref_words"]})
    out = pd.DataFrame(rows)
    out["wer_drop_vs_default"] = out["wer"].iloc[0] - out["wer"]
    return out


# --------------------------------------------------------------------------- #
# Alignment-based analyses
# --------------------------------------------------------------------------- #

def _aligned(ref: str, hyp: str):
    """(ref tokens, hyp tokens, jiwer alignment chunks) on default-normalized text; None if the reference is empty."""
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return None
    if not h:
        return r.split(), [], None
    return r.split(), h.split(), jiwer.process_words(r, h).alignments[0]


def substitution_pairs(preds: pd.DataFrame) -> pd.DataFrame:
    """One row per substituted word: talk, ref word, hyp word (default normalization)."""
    rows = []
    for talk, ref, hyp in zip(preds["audio_filename"], preds["ref"], preds["hyp"]):
        a = _aligned(ref, hyp)
        if a is None or a[2] is None:
            continue
        rt, ht, chunks = a
        for c in chunks:
            if c.type == "substitute":
                for r, h in zip(rt[c.ref_start_idx:c.ref_end_idx], ht[c.hyp_start_idx:c.hyp_end_idx]):
                    rows.append({"audio_filename": talk, "ref_word": r, "hyp_word": h})
    return pd.DataFrame(rows, columns=["audio_filename", "ref_word", "hyp_word"])


def classify_substitution(ref_word: str, hyp_word: str) -> str:
    """'script_switch' | 'orthographic' | 'spelling_variant' | 'near_miss' | 'other'.

    * script_switch: the two words are in different scripts (e.g. French "normal" vs Arabic-letter "نورمال").
    * orthographic: identical once ta marbuta, alef maqsura, hamza seats and elongation are unified.
    * spelling_variant: same `consonant_skeleton` (differ only in long-vowel letters / doubled letters).
    * near_miss: one character apart (after that unification) and at least 3 characters long: a spelling or
      pronunciation variant or a one-letter morphological slip (prefix/suffix), not separable automatically.
    """
    if script_of(ref_word) != script_of(hyp_word):
        return "script_switch"
    r, h = strict_normalize(ref_word), strict_normalize(hyp_word)
    if r == h:
        return "orthographic"
    if consonant_skeleton(r) == consonant_skeleton(h):
        return "spelling_variant"
    if min(len(r), len(h)) >= 3 and Levenshtein.distance(r, h) == 1:
        return "near_miss"
    return "other"


def segmentation_events(preds: pd.DataFrame) -> dict:
    """Count spacing mismatches: two adjacent ref words equal to one hyp word ('merge'), or the reverse ('split').

    Heuristic on default-normalized text, inside the alignment's non-equal regions. Each event costs 2 word errors
    (1 substitution + 1 deletion or insertion) for what is often only a spacing convention.
    """
    merges = splits = 0
    examples = []
    for ref, hyp in zip(preds["ref"], preds["hyp"]):
        a = _aligned(ref, hyp)
        if a is None or a[2] is None:
            continue
        rt, ht, chunks = a
        bad_r = {i for c in chunks if c.type != "equal" for i in range(c.ref_start_idx, c.ref_end_idx)}
        bad_h = {j for c in chunks if c.type != "equal" for j in range(c.hyp_start_idx, c.hyp_end_idx)}
        hset = {ht[j]: j for j in bad_h}
        rset = {rt[i]: i for i in bad_r}
        for i in range(len(rt) - 1):
            if i in bad_r and i + 1 in bad_r and rt[i] + rt[i + 1] in hset:
                merges += 1
                if len(examples) < 30:
                    examples.append({"kind": "merge", "ref": f"{rt[i]} {rt[i + 1]}", "hyp": rt[i] + rt[i + 1]})
        for j in range(len(ht) - 1):
            if j in bad_h and j + 1 in bad_h and ht[j] + ht[j + 1] in rset:
                splits += 1
                if len(examples) < 30:
                    examples.append({"kind": "split", "ref": ht[j] + ht[j + 1], "hyp": f"{ht[j]} {ht[j + 1]}"})
    return {"merges": merges, "splits": splits, "word_errors_explained": 2 * (merges + splits), "examples": examples}


# --------------------------------------------------------------------------- #
# Loops, OOV, length
# --------------------------------------------------------------------------- #

def max_consecutive_repeat(tokens: list[str], max_n: int = 5) -> tuple[int, str]:
    """Largest number of back-to-back repeats of any n-gram (n <= max_n), and that n-gram."""
    best, gram = 1, ""
    for n in range(1, max_n + 1):
        i = 0
        while i + n <= len(tokens):
            g, k = tokens[i:i + n], 1
            while tokens[i + k * n:i + (k + 1) * n] == g:
                k += 1
            if k > best:
                best, gram = k, " ".join(g)
            i += max(1, (k - 1) * n) if k > 1 else 1
    return best, gram


def loop_flags(preds: pd.DataFrame, min_repeats: int = 3, length_ratio: float = 2.0, min_extra: int = 5) -> pd.DataFrame:
    """Per segment: repetition loop (an n-gram repeated >= min_repeats times in a row in the hyp, more than in the
    ref) and runaway length (hyp words > length_ratio x ref words + min_extra)."""
    rows = []
    for ref, hyp in zip(preds["ref"], preds["hyp"]):
        r, h = normalize(ref).split(), normalize(hyp).split()
        rep_h, gram = max_consecutive_repeat(h)
        rep_r, _ = max_consecutive_repeat(r)
        rows.append({"hyp_words": len(h), "ref_words": len(r), "max_repeat": rep_h, "repeated_ngram": gram,
                     "loop": rep_h >= min_repeats and rep_h > rep_r,
                     "runaway": len(h) > length_ratio * len(r) + min_extra})
    out = pd.DataFrame(rows, index=preds.index)
    return pd.concat([preds[["audio_filename", "start", "end", "ref", "hyp"]], out], axis=1)


def train_vocabulary(train_texts: Iterable[str]) -> Counter:
    return Counter(w for t in train_texts for w in normalize(t).split())


def oov_breakdown(preds: pd.DataFrame, vocab: Counter) -> dict:
    """Share of reference words that are wrong (substituted or deleted), for words seen vs unseen in train, by script."""
    stats: dict = {}
    for ref, hyp in zip(preds["ref"], preds["hyp"]):
        a = _aligned(ref, hyp)
        if a is None:
            continue
        rt, _, chunks = a
        wrong = np.ones(len(rt), dtype=bool)
        if chunks is not None:
            for c in chunks:
                if c.type == "equal":
                    wrong[c.ref_start_idx:c.ref_end_idx] = False
        for w, bad in zip(rt, wrong):
            key = (script_of(w), "seen" if vocab[w] else "unseen")
            s = stats.setdefault(key, [0, 0])
            s[0] += 1
            s[1] += int(bad)
    return {f"{sc}_{seen}": {"n": n, "wrong": k, "wrong_rate": round(100 * k / n, 2)}
            for (sc, seen), (n, k) in sorted(stats.items())}


def length_buckets(per_utt: pd.DataFrame, durations: pd.Series,
                   edges: tuple[float, ...] = (0, 2, 5, 10, 20, 31)) -> pd.DataFrame:
    """Corpus-style WER (sum errors / sum ref words) per duration bucket, from a per_utterance.csv table."""
    d = per_utt.assign(bucket=pd.cut(np.asarray(durations), list(edges), right=False))
    g = d.groupby("bucket", observed=True).agg(n_segments=("id", "size"), errors=("word_errors_norm", "sum"),
                                               ref_words=("ref_words_norm", "sum"))
    g["wer_norm"] = 100 * g["errors"] / g["ref_words"]
    return g.reset_index().assign(bucket=lambda x: x["bucket"].astype(str))


# --------------------------------------------------------------------------- #
# Comparing two systems, and character-level (CTC) artefacts
# --------------------------------------------------------------------------- #

def _mixes_scripts(token: str) -> bool:
    return {script_of(ch) for ch in token} >= {"arabic", "latin"}


def mixed_script_words(texts: Iterable[str]) -> list[str]:
    """Words holding both Arabic and Latin letters (e.g. "تلابسe"), after the scoring normalization. Such a word is not
    a word of either language: a character-level CTC model can switch alphabet inside a word."""
    return [w for t in texts for w in normalize(t).split() if _mixes_scripts(w)]


def wer_difference_ci(per_utt_a: pd.DataFrame, per_utt_b: pd.DataFrame, n_boot: int = 5000, seed: int = 42,
                      by_talk: bool = False) -> dict:
    """Paired bootstrap of WER(a) - WER(b), normalized WER, from two per_utterance.csv tables of the same split.

    Resamples segments, or whole talks with `by_talk` (segments of one talk share a speaker and a recording, so
    resampling segments understates the uncertainty; with 5-6 talks the by-talk interval is itself rough).
    Returns the observed difference and the 95% percentile interval, in WER points.
    """
    if list(per_utt_a["id"]) != list(per_utt_b["id"]):
        raise ValueError("the two tables do not hold the same segments in the same order")
    if not (per_utt_a["ref_words_norm"] == per_utt_b["ref_words_norm"]).all():
        raise ValueError("the two tables do not have the same references")
    counts = pd.DataFrame({"a": per_utt_a["word_errors_norm"], "b": per_utt_b["word_errors_norm"],
                           "n": per_utt_a["ref_words_norm"]}).astype(float)
    if by_talk:
        counts = counts.groupby(per_utt_a["audio_filename"]).sum()
    c = counts.to_numpy()
    draws = c[np.random.default_rng(seed).integers(0, len(c), (n_boot, len(c)))].sum(axis=1)
    diffs = 100 * (draws[:, 0] - draws[:, 1]) / draws[:, 2]
    total = c.sum(axis=0)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"difference": 100 * (total[0] - total[1]) / total[2], "ci_low": float(low), "ci_high": float(high),
            "n_units": len(c)}


def wer_by_latin_share(per_utt: pd.DataFrame, edges: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0)) -> pd.DataFrame:
    """Normalized WER by share of Latin-script words in the reference: 0%, then (0, 25%], (25, 50%], (50, 100%]."""
    def share(ref: str) -> float:
        words = ref.split()
        return sum(script_of(w) == "latin" for w in words) / len(words) if words else 0.0

    labels = ["0 %"] + [f"{100 * a:.0f}-{100 * b:.0f} %" for a, b in zip(edges, edges[1:])]
    groups = pd.cut(per_utt["ref_norm"].map(share), [-1.0, *edges], labels=labels)
    g = per_utt.groupby(groups, observed=True).agg(n_segments=("id", "size"), errors=("word_errors_norm", "sum"),
                                                   ref_words=("ref_words_norm", "sum"))
    g["wer_norm"] = 100 * g["errors"] / g["ref_words"]
    return g.rename_axis("latin_share").reset_index()

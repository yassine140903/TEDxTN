"""Scoring utilities: ASR (WER/CER), code-switching breakdown, and translation (BLEU/chrF).

All public functions return plain dicts of floats/ints/strings/None (or a DataFrame),
so results can be dumped straight to JSON in ``results/``. Error rates are percentages.

Two text views are scored for ASR:
  * raw        -- only whitespace collapsed/stripped;
  * normalized -- ``src.normalize.normalize(text, normalize_steps)``.

Corpus-level WER/CER = (sum of S+D+I over utterances) / (sum of reference units),
i.e. a micro-average, which is what jiwer computes on a batch. Utterances whose
reference is empty (after the view's preprocessing) cannot define an error rate;
they are skipped and counted in ``n_skipped_empty_ref``.

Inputs are read by POSITION (a pandas Series with a gapped index is fine). A missing
hypothesis (None / NaN, e.g. an empty CSV cell) is scored as the empty string, i.e.
all deletions, never dropped; it is counted in ``n_missing_hyp``. Missing references
become "" and are skipped like any empty reference.

BLEU/chrF setups: the official reference translations contain no punctuation but are
cased, while model outputs will be punctuated. Both setups therefore strip punctuation
from refs and hyps; they differ only in case-sensitivity (``"paper"`` keeps case,
``"ours"`` lowercases), so the gap measures how much of the error is capitalization.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

import importlib.metadata

import jiwer
import pandas as pd
import sacrebleu
from sacrebleu.metrics import BLEU, CHRF

from src.normalize import DEFAULT_STEPS, collapse_whitespace, normalize, script_of, strip_punctuation

SCRIPTS = ("arabic", "latin", "other")
JIWER_VERSION = importlib.metadata.version("jiwer")   # jiwer has no __version__


def _check_lengths(refs: Sequence, hyps: Sequence) -> None:
    assert len(refs) == len(hyps), f"refs/hyps length mismatch: {len(refs)} vs {len(hyps)}"


def _is_missing(x) -> bool:
    """None, float/numpy NaN, or pandas NA (string-dtype columns use pd.NA, not NaN)."""
    return x is None or (not isinstance(x, str) and bool(pd.isna(x)))


def _clean_text(x) -> str:
    """None/NaN -> "", anything else -> str(x)."""
    return "" if _is_missing(x) else str(x)


def _prepare(refs: Sequence, hyps: Sequence) -> tuple[list[str], list[str], int]:
    """Positional lists of str (None/NaN refs -> ""), and the number of missing hyps."""
    refs, hyps = list(refs), list(hyps)
    _check_lengths(refs, hyps)
    n_missing = sum(_is_missing(h) for h in hyps)
    return [_clean_text(r) for r in refs], [_clean_text(h) for h in hyps], n_missing


def _rate(errors: int, total: int) -> float | None:
    """Percentage, or None when there is nothing to divide by."""
    return 100.0 * errors / total if total else None


# --------------------------------------------------------------------------- #
# ASR: per-utterance error counts
# --------------------------------------------------------------------------- #

def _raw_view(text: str) -> str:
    return collapse_whitespace(text)


def _norm_view(steps: Iterable[str]) -> Callable[[str], str]:
    steps = tuple(steps)
    return lambda text: collapse_whitespace(normalize(text, steps))


def _utterance_counts(ref: str, hyp: str, cer_include_spaces: bool) -> dict | None:
    """Word- and character-level S/D/I and reference sizes for one (already prepared) pair.

    Returns None if the reference is empty. CER is computed on characters with all
    whitespace removed unless ``cer_include_spaces`` is True.
    """
    if not ref:
        return None
    w = jiwer.process_words(ref, hyp)
    if cer_include_spaces:
        cref, chyp = ref, hyp
    else:
        cref, chyp = "".join(ref.split()), "".join(hyp.split())
    c = jiwer.process_characters(cref, chyp)
    return {
        "w_sub": w.substitutions, "w_del": w.deletions, "w_ins": w.insertions,
        "w_ref": w.substitutions + w.deletions + w.hits,
        "c_sub": c.substitutions, "c_del": c.deletions, "c_ins": c.insertions,
        "c_ref": c.substitutions + c.deletions + c.hits,
    }


def _summarize(rows: list[dict | None]) -> dict:
    """Aggregate per-utterance counts into corpus-level rates and totals."""
    scored = [r for r in rows if r is not None]
    tot = {k: sum(r[k] for r in scored) for k in
           ("w_sub", "w_del", "w_ins", "w_ref", "c_sub", "c_del", "c_ins", "c_ref")}
    return {
        "n_scored": len(scored),
        "n_skipped_empty_ref": len(rows) - len(scored),
        "wer": _rate(tot["w_sub"] + tot["w_del"] + tot["w_ins"], tot["w_ref"]),
        "cer": _rate(tot["c_sub"] + tot["c_del"] + tot["c_ins"], tot["c_ref"]),
        "word_substitutions": tot["w_sub"], "word_deletions": tot["w_del"],
        "word_insertions": tot["w_ins"], "ref_words": tot["w_ref"],
        "char_substitutions": tot["c_sub"], "char_deletions": tot["c_del"],
        "char_insertions": tot["c_ins"], "ref_chars": tot["c_ref"],
    }


def asr_scores(refs: Sequence[str], hyps: Sequence[str],
               normalize_steps: Iterable[str] = DEFAULT_STEPS,
               cer_include_spaces: bool = False) -> dict:
    """Corpus WER/CER (percent) on the raw and the normalized view, with S/D/I counts.

    ``cer_include_spaces=False`` (default): CER ignores spaces, so word-boundary
    errors only affect WER. Set True to count spaces as characters.
    """
    refs, hyps, n_missing = _prepare(refs, hyps)
    steps = tuple(normalize_steps)
    views = {"raw": _raw_view, "normalized": _norm_view(steps)}
    out: dict = {
        "jiwer_version": JIWER_VERSION,
        "n_utterances": len(refs),
        "n_missing_hyp": n_missing,
        "normalize_steps": list(steps),
        "cer_include_spaces": cer_include_spaces,
    }
    for name, prep in views.items():
        rows = [_utterance_counts(prep(r), prep(h), cer_include_spaces) for r, h in zip(refs, hyps)]
        out[name] = _summarize(rows)
    return out


def per_utterance_asr(refs: Sequence[str], hyps: Sequence[str], ids: Sequence | None = None,
                      normalize_steps: Iterable[str] = DEFAULT_STEPS,
                      cer_include_spaces: bool = False) -> pd.DataFrame:
    """One row per utterance: WER/CER (percent, NaN if empty ref) raw and normalized.

    Also keeps error and reference counts so that groups (e.g. per talk) can be
    aggregated correctly as sum(errors)/sum(ref) rather than a mean of rates.
    Columns: id, ref, hyp, ref_norm, hyp_norm, then for each view in {raw, norm}:
    wer_*, cer_*, word_errors_*, ref_words_*, char_errors_*, ref_chars_*; plus the boolean
    ``hyp_missing`` (hypothesis was None/NaN; scored as empty).
    """
    hyps = list(hyps)   # read once: a generator would be exhausted by the missing check
    hyp_missing = [_is_missing(h) for h in hyps]
    refs, hyps, _ = _prepare(refs, hyps)
    if ids is not None:
        ids = list(ids)   # positional, even for a pandas Series with a non-default index
        assert len(ids) == len(refs), f"ids length mismatch: {len(ids)} vs {len(refs)}"
    steps = tuple(normalize_steps)
    norm = _norm_view(steps)
    rows = []
    for i, (ref, hyp) in enumerate(zip(refs, hyps)):
        row = {"id": i if ids is None else ids[i], "ref": ref, "hyp": hyp,
               "hyp_missing": hyp_missing[i],
               "ref_norm": norm(ref), "hyp_norm": norm(hyp)}
        for suffix, (r, h) in {"raw": (_raw_view(ref), _raw_view(hyp)),
                               "norm": (row["ref_norm"], row["hyp_norm"])}.items():
            c = _utterance_counts(r, h, cer_include_spaces)
            if c is None:
                row.update({f"wer_{suffix}": float("nan"), f"cer_{suffix}": float("nan"),
                            f"word_errors_{suffix}": 0, f"ref_words_{suffix}": 0,
                            f"char_errors_{suffix}": 0, f"ref_chars_{suffix}": 0})
                continue
            w_err = c["w_sub"] + c["w_del"] + c["w_ins"]
            c_err = c["c_sub"] + c["c_del"] + c["c_ins"]
            row.update({f"wer_{suffix}": _rate(w_err, c["w_ref"]), f"cer_{suffix}": _rate(c_err, c["c_ref"]),
                        f"word_errors_{suffix}": w_err, f"ref_words_{suffix}": c["w_ref"],
                        f"char_errors_{suffix}": c_err, f"ref_chars_{suffix}": c["c_ref"]})
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# ASR: Arabic-script vs Latin-script (code-switching) breakdown
# --------------------------------------------------------------------------- #

def script_breakdown(refs: Sequence[str], hyps: Sequence[str],
                     normalize_steps: Iterable[str] = DEFAULT_STEPS) -> dict:
    """Error breakdown by the script of the REFERENCE token (normalized text).

    For every reference token the jiwer word alignment says whether it was
    correct, substituted or deleted; tokens are grouped by ``script_of``. Per script:
    ``n`` (ref tokens), ``correct``, ``substituted``, ``deleted``,
    ``sub_del_rate`` = 100*(S+D)/n, ``inserted`` (inserted HYPOTHESIS tokens of that
    script) and ``ins_rate`` = 100*inserted/n (None if n == 0).

    These are NOT a WER: ``sub_del_rate`` leaves out insertions, and ``ins_rate`` divides
    insertions by the reference tokens of the script of the inserted token (an insertion
    has no reference token, so its script is that of the hypothesis token). The
    per-script rates therefore do not add up to the corpus WER. The top-level
    ``insertions`` dict has the same insertion counts plus a total.
    """
    refs, hyps, n_missing = _prepare(refs, hyps)
    steps = tuple(normalize_steps)
    prep = _norm_view(steps)
    ref_stats = {s: {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "inserted": 0} for s in SCRIPTS}
    ins = {s: 0 for s in SCRIPTS}
    n_scored = 0
    for ref, hyp in zip(refs, hyps):
        ref, hyp = prep(ref), prep(hyp)
        if not ref:
            continue
        n_scored += 1
        ref_toks, hyp_toks = ref.split(), hyp.split()
        for chunk in jiwer.process_words(ref, hyp).alignments[0]:
            kind = {"equal": "correct", "substitute": "substituted", "delete": "deleted"}.get(chunk.type)
            if kind is not None:
                for tok in ref_toks[chunk.ref_start_idx:chunk.ref_end_idx]:
                    stats = ref_stats[script_of(tok)]
                    stats["n"] += 1
                    stats[kind] += 1
            elif chunk.type == "insert":
                for tok in hyp_toks[chunk.hyp_start_idx:chunk.hyp_end_idx]:
                    ins[script_of(tok)] += 1
    for script, stats in ref_stats.items():
        stats["inserted"] = ins[script]
        stats["sub_del_rate"] = _rate(stats["substituted"] + stats["deleted"], stats["n"])
        stats["ins_rate"] = _rate(stats["inserted"], stats["n"])
    return {
        "jiwer_version": JIWER_VERSION,
        "normalize_steps": list(steps),
        "n_missing_hyp": n_missing,
        "n_scored": n_scored,
        "n_skipped_empty_ref": len(refs) - n_scored,
        "ref_tokens": ref_stats,
        "insertions": {**ins, "total": sum(ins.values())},
    }


# --------------------------------------------------------------------------- #
# Translation: BLEU and chrF (sacrebleu, corpus level, single reference)
# --------------------------------------------------------------------------- #

def _remove_punctuation(text: str) -> str:
    """Punctuation removal (case is kept); used by both BLEU setups."""
    return collapse_whitespace(strip_punctuation(text))


def _bleu_chrf(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    bleu, chrf = BLEU(), CHRF()   # sacrebleu defaults (13a tokenization, exp smoothing, chrF2)
    b = bleu.corpus_score(list(hyps), [list(refs)])
    c = chrf.corpus_score(list(hyps), [list(refs)])
    return {
        "bleu": b.score, "bleu_bp": b.bp, "bleu_sys_len": b.sys_len, "bleu_ref_len": b.ref_len,
        "chrf": c.score,
        "bleu_signature": str(bleu.get_signature()),
        "chrf_signature": str(chrf.get_signature()),
    }


def bleu_scores(refs: Sequence[str], hyps: Sequence[str]) -> dict:
    """Corpus BLEU and chrF under two setups (one reference per segment).

    The official references have no punctuation at all but are cased, whereas model
    outputs will be punctuated, so both setups strip punctuation from refs and hyps
    and use sacrebleu defaults (13a tokenization). They differ only in case:

    * ``"paper"``  -- our reading of the paper's "sacreBLEU, truecased, punctuation
      removed" (agreed 2026-12-06, D-006): case KEPT (we do not truecase ourselves: we
      assume the text is already cased as written).
    * ``"ours"``   -- same, but refs and hyps are also lowercased. The gap to ``"paper"``
      measures how much of the error is capitalization.

    ``n_missing_hyp`` counts None/NaN hypotheses (scored as empty strings).
    """
    refs, hyps, n_missing = _prepare(refs, hyps)
    paper_refs = [_remove_punctuation(r) for r in refs]
    paper_hyps = [_remove_punctuation(h) for h in hyps]
    return {
        "n_segments": len(refs),
        "n_missing_hyp": n_missing,
        "sacrebleu_version": sacrebleu.__version__,
        "paper": _bleu_chrf(paper_refs, paper_hyps),
        "ours": _bleu_chrf([r.lower() for r in paper_refs], [h.lower() for h in paper_hyps]),
    }

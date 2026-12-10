"""Tests for src.asr_analysis. All sentences are hand-written (no corpus text)."""

import pandas as pd
import pytest

from src.asr_analysis import (
    classify_substitution, consonant_skeleton, loop_flags, max_consecutive_repeat, segmentation_events,
    substitution_pairs, mixed_script_words, wer_by_latin_share, wer_difference_ci,
)


def _preds(pairs):
    return pd.DataFrame({"audio_filename": ["t"] * len(pairs), "start": range(len(pairs)),
                         "end": [i + 1 for i in range(len(pairs))], "ref": [r for r, _ in pairs],
                         "hyp": [h for _, h in pairs]})


def test_skeleton_merges_long_vowel_and_doubled_letter_variants():
    assert consonant_skeleton("متاع") == consonant_skeleton("متع")
    assert consonant_skeleton("موش") == consonant_skeleton("مش")
    assert consonant_skeleton("اللي") == consonant_skeleton("لي")
    assert consonant_skeleton("كتب") != consonant_skeleton("كلب")
    assert consonant_skeleton("normal") == "normal"   # Latin untouched
    assert consonant_skeleton("وا") == "وا"             # never returns an empty token


def test_classify_substitution():
    assert classify_substitution("normal", "نورمال") == "script_switch"
    assert classify_substitution("مدرسة", "مدرسه") == "orthographic"
    assert classify_substitution("متاع", "متع") == "spelling_variant"
    assert classify_substitution("réseaux", "réseau") == "near_miss"
    assert classify_substitution("كتب", "سمع") == "other"


def test_substitution_pairs_uses_alignment():
    subs = substitution_pairs(_preds([("a b c", "a x c")]))
    assert subs[["ref_word", "hyp_word"]].values.tolist() == [["b", "x"]]


def test_max_consecutive_repeat():
    assert max_consecutive_repeat("a b a b a b c".split()) == (3, "a b")
    assert max_consecutive_repeat("a b c".split())[0] == 1


def test_loop_flags_only_when_repeat_exceeds_reference():
    flags = loop_flags(_preds([("x y", "x y y y y"), ("y y y", "y y y")]))
    assert flags["loop"].tolist() == [True, False]


def test_segmentation_events_counts_merge_and_split():
    merge = segmentation_events(_preds([("في راسك برشا", "فيراسك برشا")]))
    split = segmentation_events(_preds([("parceque oui", "parce que oui")]))
    assert (merge["merges"], merge["splits"]) == (1, 0)
    assert (split["merges"], split["splits"]) == (0, 1)


def test_mixed_script_words():
    assert mixed_script_words(["قالوا chاf مرحبا", "bonjour يا l'ami", "fفu 12"]) == ["chاf", "fفu"]


def _utt(errors, words=10, talks=None):
    n = len(errors)
    return pd.DataFrame({"id": [str(i) for i in range(n)], "audio_filename": talks or ["t"] * n,
                         "word_errors_norm": errors, "ref_words_norm": [words] * n})


def test_wer_difference_ci():
    r = wer_difference_ci(_utt([4, 5, 6, 5]), _utt([2, 3, 4, 3]))   # always 2 errors of 10 words apart
    assert r["difference"] == pytest.approx(20) and r["ci_low"] == pytest.approx(20) and r["n_units"] == 4
    same = wer_difference_ci(_utt([1, 5, 0, 3]), _utt([3, 0, 5, 1]))
    assert same["ci_low"] < 0 < same["ci_high"]
    assert wer_difference_ci(_utt([1, 2], talks=["x", "x"]), _utt([1, 1]), by_talk=True)["n_units"] == 1
    with pytest.raises(ValueError):
        wer_difference_ci(_utt([1, 2]), _utt([1]))


def test_wer_by_latin_share():
    t = _utt([1, 2, 3, 4]).assign(ref_norm=["يا ناس", "يا ناس يا bonjour", "يا bonjour", "bonjour"])
    r = wer_by_latin_share(t)
    assert list(r["latin_share"]) == ["0 %", "0-25 %", "25-50 %", "50-100 %"]
    assert list(r["wer_norm"]) == [10, 20, 30, 40]

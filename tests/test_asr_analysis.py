"""Tests for src.asr_analysis. All sentences are hand-written (no corpus text)."""

import pandas as pd

from src.asr_analysis import (
    classify_substitution, consonant_skeleton, loop_flags, max_consecutive_repeat, segmentation_events,
    substitution_pairs,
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

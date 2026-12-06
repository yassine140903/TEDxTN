"""Tests for src.scoring. All sentences are hand-written (no corpus text)."""

import math

import jiwer
import pandas as pd
import pytest

from src.scoring import asr_scores, bleu_scores, per_utterance_asr, script_breakdown

EN_REFS = [
    "the cat sat on the mat",
    "we went to the market this morning",
    "she reads a book every single night",
]


# ---------------------------------------------------------------- ASR ---------

def test_identical_strings_give_zero_error():
    s = asr_scores(["ذهب الولد الى السوق"], ["ذهب الولد الى السوق"])
    for view in ("raw", "normalized"):
        assert s[view]["wer"] == 0.0
        assert s[view]["cer"] == 0.0


def test_one_substitution_in_four_words_is_25_wer():
    s = asr_scores(["one two three four"], ["one two three five"])
    assert s["raw"]["wer"] == 25.0
    assert s["raw"]["word_substitutions"] == 1
    assert s["raw"]["word_deletions"] == 0
    assert s["raw"]["word_insertions"] == 0
    assert s["raw"]["ref_words"] == 4


def test_counts_deletions_and_insertions():
    s = asr_scores(["a b c d", "x y"], ["a b c", "x y z"])
    assert s["raw"]["word_deletions"] == 1
    assert s["raw"]["word_insertions"] == 1
    assert s["raw"]["ref_words"] == 6
    assert s["raw"]["wer"] == pytest.approx(100 * 2 / 6)


def test_corpus_wer_matches_jiwer_batch():
    refs = ["a b c d", "x y z", "hello world"]
    hyps = ["a b d", "x q z w", "hello"]
    assert asr_scores(refs, hyps)["raw"]["wer"] == pytest.approx(100 * jiwer.wer(refs, hyps))


def test_cer_excludes_spaces_by_default():
    s = asr_scores(["ab cd"], ["abcd"])
    assert s["raw"]["wer"] == 100.0           # "ab"->"abcd" is a substitution, "cd" a deletion: 2/2
    assert s["raw"]["cer"] == 0.0
    s2 = asr_scores(["ab cd"], ["abcd"], cer_include_spaces=True)
    assert s2["raw"]["cer"] == pytest.approx(100 * 1 / 5)
    assert s2["raw"]["ref_chars"] == 5


def test_normalized_wer_lower_than_raw_for_cosmetic_differences():
    ref = "ذهب أحمد إلى السوق Maintenant"
    hyp = "ذَهَبَ احمد الى السوق، maintenant"
    s = asr_scores([ref], [hyp])
    assert s["raw"]["wer"] == 100.0
    assert s["normalized"]["wer"] == 0.0
    assert s["normalized"]["cer"] == 0.0
    assert s["raw"]["cer"] > 0.0


def test_raw_view_only_collapses_whitespace():
    s = asr_scores(["a  b\tc"], [" a b  c "])
    assert s["raw"]["wer"] == 0.0


def test_custom_normalize_steps_are_used():
    ref, hyp = "Hello", "hello"
    assert asr_scores([ref], [hyp], normalize_steps=())["normalized"]["wer"] == 100.0
    assert asr_scores([ref], [hyp], normalize_steps=("lowercase_latin",))["normalized"]["wer"] == 0.0


def test_empty_reference_is_skipped_not_crashing():
    s = asr_scores(["a b", "", "   ", "c d"], ["a b", "zzz", "", "c x"])
    assert s["n_utterances"] == 4
    assert s["raw"]["n_scored"] == 2
    assert s["raw"]["n_skipped_empty_ref"] == 2
    assert s["raw"]["wer"] == pytest.approx(25.0)


def test_reference_empty_only_after_normalization_is_skipped_in_normalized_view():
    s = asr_scores(["...", "a b"], ["x", "a b"])
    assert s["raw"]["n_skipped_empty_ref"] == 0
    assert s["normalized"]["n_skipped_empty_ref"] == 1


def test_all_empty_references_gives_none_not_error():
    s = asr_scores([""], ["abc"])
    assert s["raw"]["wer"] is None and s["raw"]["cer"] is None


def test_empty_hypothesis_counts_as_all_deletions():
    s = asr_scores(["a b c"], [""])
    assert s["raw"]["wer"] == 100.0
    assert s["raw"]["word_deletions"] == 3


def test_missing_hypotheses_none_and_nan_score_as_all_deletions():
    s = asr_scores(["a b c", "d e", "f g"], [None, float("nan"), "f g"])
    assert s["n_missing_hyp"] == 2
    assert s["n_utterances"] == 3
    for view in ("raw", "normalized"):
        assert s[view]["n_scored"] == 3
        assert s[view]["word_deletions"] == 5
        assert s[view]["word_insertions"] == 0
        assert s[view]["wer"] == pytest.approx(100 * 5 / 7)
    assert asr_scores(["a"], ["a"])["n_missing_hyp"] == 0


def test_missing_hypotheses_in_other_functions():
    refs, hyps = ["a b", "c d"], [None, float("nan")]
    df = per_utterance_asr(refs, hyps)
    assert list(df["hyp_missing"]) == [True, True]
    assert list(df["word_errors_raw"]) == [2, 2]
    assert list(per_utterance_asr(["a"], ["a"])["hyp_missing"]) == [False]
    b = script_breakdown(refs, hyps)
    assert b["n_missing_hyp"] == 2
    assert b["ref_tokens"]["latin"]["deleted"] == 4
    assert bleu_scores(EN_REFS, [None, "", float("nan")])["n_missing_hyp"] == 2


def test_missing_references_are_skipped_not_crashing():
    s = asr_scores(["a b", None, float("nan")], ["a b", "x", "y"])
    assert s["raw"]["n_scored"] == 1
    assert s["raw"]["n_skipped_empty_ref"] == 2
    assert s["n_missing_hyp"] == 0


def test_jiwer_version_is_recorded():
    assert isinstance(asr_scores(["a"], ["a"])["jiwer_version"], str)
    assert isinstance(script_breakdown(["a"], ["a"])["jiwer_version"], str)


def test_length_mismatch_asserts():
    for fn in (asr_scores, per_utterance_asr, script_breakdown, bleu_scores):
        with pytest.raises(AssertionError):
            fn(["a", "b"], ["a"])


def test_asr_scores_is_json_serializable():
    import json
    json.dumps(asr_scores(["a b"], ["a c"]))
    json.dumps(script_breakdown(["a b"], ["a c"]))
    json.dumps(bleu_scores(EN_REFS, EN_REFS))


# ------------------------------------------------------- per utterance -------

def test_per_utterance_rows_and_ids():
    df = per_utterance_asr(["one two three four", "", "x y"], ["one two three five", "q", "x y"],
                           ids=["u1", "u2", "u3"])
    assert list(df["id"]) == ["u1", "u2", "u3"]
    assert df.loc[0, "wer_raw"] == 25.0
    assert math.isnan(df.loc[1, "wer_raw"])
    assert df.loc[2, "wer_norm"] == 0.0
    assert df.loc[0, "word_errors_raw"] == 1 and df.loc[0, "ref_words_raw"] == 4


def test_per_utterance_default_ids_and_aggregation_matches_corpus():
    refs, hyps = ["a b c d", "x y z"], ["a b c", "x y z q r"]
    df = per_utterance_asr(refs, hyps)
    assert list(df["id"]) == [0, 1]
    corpus = 100 * df["word_errors_norm"].sum() / df["ref_words_norm"].sum()
    assert corpus == pytest.approx(asr_scores(refs, hyps)["normalized"]["wer"])


def test_pandas_series_with_gapped_index_is_read_by_position():
    idx = [9, 2, 5]
    refs = pd.Series(["a b", "c d", "e f"], index=idx)
    hyps = pd.Series(["a b", "c x", None], index=idx)
    ids = pd.Series(["u0", "u1", "u2"], index=idx)
    df = per_utterance_asr(refs, hyps, ids=ids)
    assert list(df["id"]) == ["u0", "u1", "u2"]
    assert list(df["ref"]) == ["a b", "c d", "e f"]
    assert list(df["wer_raw"]) == [0.0, 50.0, 100.0]
    assert list(df["hyp_missing"]) == [False, False, True]
    # the other functions also go by position
    assert asr_scores(refs, hyps)["raw"]["word_deletions"] == 2
    assert script_breakdown(refs, hyps)["n_missing_hyp"] == 1


# ------------------------------------------------------ script breakdown -----

def test_script_breakdown_mixed_arabic_french():
    refs = ["ذهبت الى le marche", "ذهبت الى le marche"]
    hyps = ["ذهبت الى la marche", "ذهبت le marche demain"]
    b = script_breakdown(refs, hyps)
    ar, lat = b["ref_tokens"]["arabic"], b["ref_tokens"]["latin"]
    # Arabic ref tokens: 4; one deleted (الى in utterance 2)
    assert (ar["n"], ar["correct"], ar["substituted"], ar["deleted"]) == (4, 3, 0, 1)
    assert ar["sub_del_rate"] == 25.0
    assert (ar["inserted"], ar["ins_rate"]) == (0, 0.0)
    # Latin ref tokens: 4; "le" -> "la" substituted once
    assert (lat["n"], lat["correct"], lat["substituted"], lat["deleted"]) == (4, 3, 1, 0)
    assert lat["sub_del_rate"] == 25.0
    assert (lat["inserted"], lat["ins_rate"]) == (1, 25.0)   # "demain": 1 insertion / 4 latin ref tokens
    # "demain" inserted, attributed to the hypothesis token's script
    assert b["insertions"] == {"arabic": 0, "latin": 1, "other": 0, "total": 1}
    assert b["ref_tokens"]["other"]["n"] == 0
    assert b["ref_tokens"]["other"]["sub_del_rate"] is None
    assert b["ref_tokens"]["other"]["ins_rate"] is None


def test_script_breakdown_uses_normalization():
    b = script_breakdown(["Le marche"], ["le marche"])
    assert b["ref_tokens"]["latin"]["sub_del_rate"] == 0.0
    b_raw = script_breakdown(["Le marche"], ["le marche"], normalize_steps=())
    assert b_raw["ref_tokens"]["latin"]["sub_del_rate"] == 50.0


def test_script_breakdown_skips_empty_refs():
    b = script_breakdown(["", "a b"], ["x", "a b"])
    assert b["n_scored"] == 1 and b["n_skipped_empty_ref"] == 1


# ----------------------------------------------------------------- BLEU ------

def test_bleu_is_100_for_identical_text_in_both_setups():
    s = bleu_scores(EN_REFS, EN_REFS)
    for setup in ("paper", "ours"):
        assert s[setup]["bleu"] == pytest.approx(100.0)
        assert s[setup]["chrf"] == pytest.approx(100.0)


def test_both_setups_ignore_punctuation():
    hyps = [r + "." for r in EN_REFS]
    s = bleu_scores(EN_REFS, hyps)
    assert s["paper"]["bleu"] == pytest.approx(100.0)
    assert s["ours"]["bleu"] == pytest.approx(100.0)


def test_capitalization_only_difference_lowers_paper_but_not_ours():
    hyps = [r.capitalize() for r in EN_REFS]
    s = bleu_scores(EN_REFS, hyps)
    assert s["paper"]["bleu"] < 100.0
    assert s["ours"]["bleu"] == pytest.approx(100.0)
    assert s["ours"]["chrf"] == pytest.approx(100.0)


def test_bleu_signatures_present_and_single_reference():
    s = bleu_scores(EN_REFS, EN_REFS)
    for setup in ("paper", "ours"):
        assert "nrefs:1" in s[setup]["bleu_signature"]
        assert "tok:13a" in s[setup]["bleu_signature"]
        assert s[setup]["chrf_signature"].startswith("nrefs:1")
    assert s["n_segments"] == 3


def test_pandas_na_and_generators_are_handled():
    import pandas as pd
    hyps = pd.Series(["a b", pd.NA], dtype="string")
    s = asr_scores(["a b", "c d"], hyps)
    assert s["n_missing_hyp"] == 1 and s["raw"]["word_deletions"] == 2
    df = per_utterance_asr(["a b", "c d"], (h for h in ["a b", None]))
    assert list(df["hyp_missing"]) == [False, True]

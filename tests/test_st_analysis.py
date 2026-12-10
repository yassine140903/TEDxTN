"""Tests for src.st_analysis. All sentences are hand-written (no corpus text)."""

import pandas as pd
import pytest

from src import st_analysis as st
from src.scoring import bleu_scores

REFS = ["The cat sat on the mat today", "I like strong black coffee in the morning", "We never go there",
        "She bought 3 red apples at the market"]
GOOD = ["the cat sat on the mat today.", "I like strong coffee in the morning", "We never go there",
        "She bought three red apples at the market"]
BAD = ["a dog was here", "coffee I like strong black", "We go there", "She sold apples"]


def _table(hyps, talks=("x", "x", "y", "y"), comet=0.5, refs=REFS):
    n = len(hyps)
    p = pd.DataFrame({"audio_filename": list(talks)[:n], "start": [float(i) for i in range(n)],
                      "end": [i + 1.0 for i in range(n)], "duration": [1.0] * n, "ref": refs[:n], "hyp": hyps})
    c = p[["audio_filename", "start", "end"]].assign(comet=comet)
    return st.st_segment_table(p, c.iloc[::-1])   # reversed: the join must not rely on row order


@pytest.mark.parametrize("hyps", [GOOD, BAD, ["", "I like strong black coffee", "", "x"]])
def test_bleu_from_stats_equals_the_headline_bleu(hyps):
    got = st.bleu_from_stats(st.bleu_stats(REFS, hyps).sum(axis=0))
    assert got == pytest.approx(bleu_scores(REFS, hyps)["ours"]["bleu"], abs=1e-9)


def test_segment_table_chrf_and_comet_join():
    t = _table(GOOD, comet=[0.1, 0.2, 0.3, 0.4])
    assert t["comet"].tolist() == [0.1, 0.2, 0.3, 0.4]
    assert t["chrf"][0] == pytest.approx(100)          # punctuation and case ignored
    assert t["chrf"][1] < 100
    with pytest.raises(ValueError):
        st.st_segment_table(t, t[["audio_filename", "start", "end", "comet"]].iloc[:2])


def test_score_difference_ci_sign_and_errors():
    r = st.score_difference_ci(_table(BAD, comet=0.2), _table(GOOD, comet=0.7), n_boot=200)
    assert r["bleu"]["difference"] > 0 and r["n_units"] == 4
    assert r["comet"]["difference"] == pytest.approx(0.5)
    assert r["comet"]["ci_low"] == pytest.approx(0.5) == r["comet"]["ci_high"]
    same = st.score_difference_ci(_table(GOOD), _table(GOOD), n_boot=50, by_talk=True)
    assert same["n_units"] == 2 and same["bleu"] == {"difference": 0, "ci_low": 0, "ci_high": 0}
    with pytest.raises(ValueError):
        st.score_difference_ci(_table(GOOD), _table(GOOD[:3]))


def test_by_talk_comet_is_weighted_by_segments():
    talks = ("x", "y", "y", "y")
    r = st.score_difference_ci(_table(GOOD, talks, comet=0.0), _table(GOOD, talks, comet=[1.0, 0, 0, 0]), n_boot=20,
                               by_talk=True)
    assert r["comet"]["difference"] == pytest.approx(0.25)


def test_scores_by_group():
    t = {"a": _table(GOOD, comet=[0.0, 1.0, 0.5, 0.5])}
    by_talk = st.scores_by_group(t, t["a"]["audio_filename"], "comet")
    assert by_talk.loc["x"].tolist() == [2, 0.5]
    cats = pd.Series(pd.Categorical(["b", "b", "a", "a"], categories=["a", "b", "c"]))
    bleu = st.scores_by_group(t, cats)
    assert list(bleu.index) == ["a", "b"]              # category order, empty category dropped
    assert bleu.loc["a", "a"] == pytest.approx(bleu_scores(REFS[2:], GOOD[2:])["ours"]["bleu"])
    with pytest.raises(ValueError):
        st.scores_by_group(t, cats, "wer")


def test_latin_share_and_groups():
    assert st.latin_share("يا ناس bonjour à") == 0.5
    assert st.latin_share("") == 0.0
    groups = st.share_group(pd.Series([0.0, 0.25, 0.4, 0.9, 1.0]))
    assert list(groups) == ["0 %", "0-25 %", "25-50 %", "50-99 %", "100 %"]


def test_within_talk_slope_ignores_differences_between_talks():
    x = pd.Series([0.0, 1.0, 10.0, 11.0])
    assert st.within_talk_slope(pd.Series([0.0, 2.0, 100.0, 102.0]), x, ["a", "a", "b", "b"]) == pytest.approx(2)


def test_rank_correlation():
    assert st.rank_correlation(pd.Series([1, 2, 3]), pd.Series([1, 10, 11])) == pytest.approx(1)
    assert st.rank_correlation(pd.Series([1, 2, 3]), pd.Series([9, 5, 1])) == pytest.approx(-1)


def test_negation_and_numbers():
    assert st.has_negation("I don't know") and st.has_negation("It is not") and not st.has_negation("a notable knot")
    assert st.numbers_in("in 2001 I had 10,000 and 5") == {"2001", "10000", "5"}


def test_output_flags():
    p = pd.DataFrame({"ref": ["we go home", "we go home", "we never go home", "it has 3 parts", "ok", "word " * 20],
                      "hyp": ["", "go go go go", "we go home", "it has 3 parts", "كلمة " + "x y " * 5, "one"]})
    f = st.output_flags(p)
    assert f["empty"].tolist() == [True] + [False] * 5
    assert f["loop"].tolist()[1] and not f["loop"][3]
    assert f["negation"].tolist() == [False, False, True, False, False, False]
    assert not f["numbers"].any()
    assert f["too_long"][4] and f["arabic_left"][4] and f["too_short"][5]


@pytest.mark.parametrize("cascade,oracle,origin", [
    ("correct", "faux", "aucune"), ("faux", "correct", "ASR"), ("faux", "partiel", "ASR + MT"),
    ("partiel", "partiel", "MT"), ("partiel", "faux", "MT")])
def test_error_origin(cascade, oracle, origin):
    assert st.error_origin(cascade, oracle) == origin

"""Tests for src.normalize. All sentences are hand-written (no corpus text)."""

import pytest

from src.normalize import (
    DEFAULT_STEPS, STEPS, collapse_whitespace, lowercase_latin, normalize, normalize_digits,
    nfkc, remove_diacritics, remove_format_chars, remove_hesitations, script_of, strip_punctuation,
    unify_alef, unify_alef_maqsura, unify_ta_marbuta,
)


def test_registry_contains_all_default_steps():
    assert all(s in STEPS for s in DEFAULT_STEPS)


def test_nfkc_folds_fullwidth_letters():
    assert nfkc("ＡＢ") == "AB"


def test_remove_diacritics_and_tatweel():
    assert remove_diacritics("كَتَبَ") == "كتب"
    assert remove_diacritics("كـتـب") == "كتب"


def test_unify_alef():
    assert unify_alef("أحمد إسم آخر ٱبن") == "احمد اسم اخر ابن"


def test_ta_marbuta_and_alef_maqsura_are_separate_steps():
    assert unify_ta_marbuta("مدرسة") == "مدرسه"
    assert unify_ta_marbuta("على") == "على"          # does not touch maqsura
    assert unify_alef_maqsura("على") == "علي"
    assert unify_alef_maqsura("مدرسة") == "مدرسة"    # does not touch ta marbuta


def test_normalize_digits_arabic_indic_and_persian():
    assert normalize_digits("٣٤ و ۵۶") == "34 و 56"


def test_lowercase_only_affects_latin():
    assert lowercase_latin("Bonjour ÉCOLE كتاب") == "bonjour école كتاب"


def test_strip_punctuation_arabic_and_latin():
    out = collapse_whitespace(strip_punctuation("مرحبا، كيف حالك؟ Salut! (ok); «oui»."))
    assert out == "مرحبا كيف حالك Salut ok oui"


def test_strip_punctuation_keeps_intra_word_apostrophe():
    assert strip_punctuation("l'école") == "l'école"
    assert strip_punctuation("l’école") == "l'école"            # typographic -> ASCII
    assert collapse_whitespace(strip_punctuation("'bonjour' c'est")) == "bonjour c'est"


def test_strip_punctuation_splits_hyphenated_words():
    assert strip_punctuation("peut-être") == "peut être"


def test_collapse_whitespace():
    assert collapse_whitespace("  a \t b\n\nc  ") == "a b c"


def test_remove_hesitations():
    text = "آ كيفما ااا قال Euh, يعطيك hmm. donc"
    assert remove_hesitations(text) == "كيفما قال يعطيك donc"


def test_remove_hesitations_keeps_real_words():
    assert remove_hesitations("ا آه meuh") == "ا آه meuh"


def test_hesitation_before_alef_works_and_wrong_order_is_rejected():
    assert normalize("آ أحمد", ("remove_hesitations", "unify_alef")) == "احمد"
    with pytest.raises(ValueError, match="before unify_alef"):
        normalize("آ أحمد", ("unify_alef", "remove_hesitations"))


def test_unknown_step_is_rejected():
    with pytest.raises(ValueError, match="unknown"):
        normalize("abc", ("nope",))


def test_normalize_default_pipeline():
    text = "  أَحمد، ذهب إلى SOUQ ٣  !"
    assert normalize(text) == "احمد ذهب الى souq 3"


def test_normalize_respects_custom_steps_and_order():
    assert normalize("أحمد SOUQ", ("lowercase_latin",)) == "أحمد souq"
    assert normalize("أحمد SOUQ", ()) == "أحمد SOUQ"


def test_script_of():
    assert script_of("كتاب") == "arabic"
    assert script_of("directement") == "latin"
    assert script_of("l'école") == "latin"
    assert script_of("123") == "other"
    assert script_of("") == "other"
    assert script_of("كتابbo") == "arabic"        # majority of letters wins
    assert script_of("كتابbook") == "other"       # 4 vs 4: tie -> other


def test_unify_persian_letters():
    from src.normalize import normalize, unify_persian_letters
    assert unify_persian_letters("کتاب یا") == "كتاب يا"
    assert normalize("شکون ی") == normalize("شكون ي")


def test_remove_format_chars():
    lrm, rlm, zwnj, zwsp, bom = (chr(c) for c in (0x200E, 0x200F, 0x200C, 0x200B, 0xFEFF))
    assert remove_format_chars(f"ab{lrm}c{zwnj}d{zwsp}{bom}") == "abcd"
    assert normalize(f"bon{rlm}jour") == "bonjour"
    assert normalize("كت" + zwnj + "اب") == "كتاب"      # ZWNJ inside an Arabic word
    steps = list(DEFAULT_STEPS)
    assert steps.index("remove_format_chars") == steps.index("nfkc") + 1


def test_remove_diacritics_all_arabic_combining_marks():
    hamza_below, quranic, maddah = chr(0x0655), chr(0x06DA), chr(0x0653)
    assert remove_diacritics("ب" + hamza_below) == "ب"   # hamza below on a non-alef letter
    assert remove_diacritics("ب" + quranic) == "ب"       # Quranic annotation mark
    assert remove_diacritics("ب" + maddah) == "ب"        # stray maddah above
    assert remove_diacritics("abc é") == "abc é"         # non-Arabic text untouched


def test_alef_with_maddah_survives_nfkc_then_remove_diacritics():
    alef_madda = chr(0x0622)
    assert remove_diacritics(nfkc(alef_madda)) == alef_madda
    assert remove_diacritics(nfkc(chr(0x0627) + chr(0x0653))) == alef_madda   # decomposed form composes first


def test_strip_punctuation_treats_symbols_as_punctuation():
    for text in ("20" + chr(0x20AC), "20$", "25" + chr(0x00B0)):
        assert collapse_whitespace(strip_punctuation(text)) == text[:2]
    assert normalize("5 + 5 = 10 " + chr(0x00A9)) == "5 5 10"

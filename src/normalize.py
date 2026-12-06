"""ASR text normalization for Tunisian Arabic (Arabic script + French/English code-switching).

The normalization recipe is an *evaluation decision*, so nothing is hard-wired:
every rule is a small function registered in ``STEPS``, and ``normalize`` applies
an ordered list of step names. ``DEFAULT_STEPS`` is only a proposal.

Step ordering matters in two places:
  * ``remove_hesitations`` must run BEFORE ``unify_alef`` (alef unification turns the
    hesitation ``آ`` into a plain ``ا``, which can no longer be recognised).
    ``normalize`` raises ``ValueError`` if the order is violated.
  * ``nfkc`` should come first so that presentation-form letters are canonical
    before any other rule looks at them.
"""

from __future__ import annotations

import re
import string
import unicodedata
from typing import Callable, Iterable

# --------------------------------------------------------------------------- #
# Individual normalization steps (each: str -> str)
# --------------------------------------------------------------------------- #

# Arabic harakat U+064B-U+0652, superscript alef U+0670, tatweel U+0640.
# U+0653 (maddah above) is deliberately NOT removed: it is part of ``آ`` when the
# text is in decomposed form, and NFKC recomposes it anyway.
_DIACRITICS_RE = re.compile("[ً-ْٰـ]")

_ALEF_VARIANTS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا"})
_TA_MARBUTA = str.maketrans({"ة": "ه"})
# Persian yeh/keheh (and Farsi-yeh variants) that Whisper often emits for Arabic ي / ك.
_PERSIAN_LETTERS = str.maketrans({"ی": "ي", "ې": "ي", "ۍ": "ي", "ک": "ك", "ڪ": "ك"})
_ALEF_MAQSURA = str.maketrans({"ى": "ي"})

# Arabic-Indic digits U+0660-0669 and Persian (Extended Arabic-Indic) U+06F0-06F9.
_DIGITS = str.maketrans(
    {chr(0x0660 + i): str(i) for i in range(10)} | {chr(0x06F0 + i): str(i) for i in range(10)}
)

# Characters that can act as an apostrophe. Kept (as ASCII ') only when they sit
# between two letters/digits, e.g. French "l'école"; elsewhere they are punctuation.
_APOSTROPHES = "'’‘ʼ`´"


def _is_punct(ch: str) -> bool:
    """True for any Unicode punctuation (category P*), ASCII punctuation or apostrophe-like char."""
    return unicodedata.category(ch).startswith("P") or ch in string.punctuation or ch in _APOSTROPHES


def nfkc(text: str) -> str:
    """Unicode NFKC (folds presentation forms, full-width chars, ligatures)."""
    return unicodedata.normalize("NFKC", text)


def remove_diacritics(text: str) -> str:
    """Remove Arabic diacritics (U+064B-0652, U+0670) and tatweel (U+0640)."""
    return _DIACRITICS_RE.sub("", text)


def unify_alef(text: str) -> str:
    """Map أ إ آ ٱ to bare ا."""
    return text.translate(_ALEF_VARIANTS)


def unify_persian_letters(text: str) -> str:
    """Map Persian ی/ک (and close variants) to Arabic ي/ك: same letters, different code points."""
    return text.translate(_PERSIAN_LETTERS)


def unify_ta_marbuta(text: str) -> str:
    """Map ة to ه. Debatable: merges distinct words (e.g. final ة vs ه)."""
    return text.translate(_TA_MARBUTA)


def unify_alef_maqsura(text: str) -> str:
    """Map ى to ي. Debatable: merges distinct words."""
    return text.translate(_ALEF_MAQSURA)


def normalize_digits(text: str) -> str:
    """Arabic-Indic and Persian digits -> ASCII digits."""
    return text.translate(_DIGITS)


def lowercase_latin(text: str) -> str:
    """Lowercase Latin script. Arabic has no case, so it is unaffected."""
    return text.lower()


def strip_punctuation(text: str) -> str:
    """Replace punctuation (Arabic ، ؛ ؟, Latin, Unicode P*, ASCII symbols) by a space.

    Choices (documented because they affect scores):
      * punctuation becomes a SPACE, not nothing, so ``peut-être`` -> ``peut être``
        and ``a/b`` -> ``a b`` (two tokens) instead of gluing words together;
      * an apostrophe BETWEEN two letters/digits is kept (typographic variants are
        mapped to ASCII ``'``), so French ``l'école`` stays ONE token ``l'école``;
        a leading/trailing apostrophe is removed;
      * decimal separators are not special-cased: ``3.5`` -> ``3 5``.
    """
    out = []
    n = len(text)
    for i, ch in enumerate(text):
        if not _is_punct(ch):
            out.append(ch)
        elif ch in _APOSTROPHES and 0 < i < n - 1 and text[i - 1].isalnum() and text[i + 1].isalnum():
            out.append("'")
        else:
            out.append(" ")
    return "".join(out)


def collapse_whitespace(text: str) -> str:
    """Collapse runs of whitespace to one space and strip the ends."""
    return " ".join(text.split())


# Hesitation/filler patterns, matched (case-insensitive, full match) against a token
# after stripping leading/trailing punctuation. This set is a PROPOSAL; edit freely.
HESITATION_PATTERNS: tuple[str, ...] = (
    r"آ+",       # Arabic hesitation آ (and repeats)
    r"ا{2,}",    # elongated alef: ااا
    r"م{3,}",    # elongated mim: ممم
    r"e+u+h+",   # French "euh"
    r"h+e+u+",   # French "heu"
    r"h+m+",     # "hm", "hmm"
    r"m{2,}",    # "mm", "mmm"
)


def _edge_stripped(token: str) -> str:
    """Token without leading/trailing punctuation."""
    start, end = 0, len(token)
    while start < end and _is_punct(token[start]):
        start += 1
    while end > start and _is_punct(token[end - 1]):
        end -= 1
    return token[start:end]


def remove_hesitations(text: str, patterns: Iterable[str] = HESITATION_PATTERNS) -> str:
    """Drop standalone hesitation tokens (see ``HESITATION_PATTERNS``).

    Must run before ``unify_alef`` (otherwise ``آ`` has already become ``ا``).
    Only whole tokens are removed; partial words are never touched.
    """
    regexes = [re.compile(p, re.IGNORECASE) for p in patterns]
    kept = [t for t in text.split() if not any(r.fullmatch(_edge_stripped(t)) for r in regexes)]
    return " ".join(kept)


# --------------------------------------------------------------------------- #
# Registry and driver
# --------------------------------------------------------------------------- #

STEPS: dict[str, Callable[[str], str]] = {
    "nfkc": nfkc,
    "remove_diacritics": remove_diacritics,
    "remove_hesitations": remove_hesitations,
    "unify_alef": unify_alef,
    "unify_persian_letters": unify_persian_letters,
    "unify_ta_marbuta": unify_ta_marbuta,
    "unify_alef_maqsura": unify_alef_maqsura,
    "normalize_digits": normalize_digits,
    "lowercase_latin": lowercase_latin,
    "strip_punctuation": strip_punctuation,
    "collapse_whitespace": collapse_whitespace,
}

DEFAULT_STEPS: tuple[str, ...] = (
    "nfkc",
    "remove_diacritics",
    "unify_alef",
    "unify_persian_letters",
    "normalize_digits",
    "lowercase_latin",
    "strip_punctuation",
    "collapse_whitespace",
)
"""Default recipe, agreed with the user on 2026-12-06 (D-006). Hesitations kept; CER excludes spaces.

Left out on purpose: ``unify_ta_marbuta`` / ``unify_alef_maqsura`` (merge distinct
words, more debatable) and ``remove_hesitations`` (changes what counts as an error).
``collapse_whitespace`` is last so the spaces left by punctuation removal are tidied.
"""


def validate_steps(steps: Iterable[str]) -> tuple[str, ...]:
    """Check step names exist and ordering constraints hold; return steps as a tuple."""
    steps = tuple(steps)
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        raise ValueError(f"unknown normalization step(s) {unknown}; available: {sorted(STEPS)}")
    if "remove_hesitations" in steps and "unify_alef" in steps:
        if steps.index("remove_hesitations") > steps.index("unify_alef"):
            raise ValueError("remove_hesitations must come before unify_alef")
    return steps


def normalize(text: str, steps: Iterable[str] = DEFAULT_STEPS) -> str:
    """Apply the named ``steps`` to ``text`` in the given order."""
    for name in validate_steps(steps):
        text = STEPS[name](text)
    return text


# --------------------------------------------------------------------------- #
# Script identification (for the code-switching breakdown)
# --------------------------------------------------------------------------- #

_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))


def _letter_script(ch: str) -> str:
    cp = ord(ch)
    if any(lo <= cp <= hi for lo, hi in _ARABIC_RANGES):
        return "arabic"
    if unicodedata.name(ch, "").startswith("LATIN"):
        return "latin"
    return "other"


def script_of(token: str) -> str:
    """'arabic' | 'latin' | 'other', by majority of the token's letters.

    Digits/punctuation are ignored. No letters, or a tie between Arabic and Latin
    letters, gives 'other'.
    """
    counts = {"arabic": 0, "latin": 0, "other": 0}
    for ch in token:
        if ch.isalpha():
            counts[_letter_script(ch)] += 1
    best = max(counts.values())
    if best == 0:
        return "other"
    winners = [k for k, v in counts.items() if v == best]
    return winners[0] if len(winners) == 1 else "other"

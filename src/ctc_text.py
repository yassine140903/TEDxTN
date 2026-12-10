"""The text side of the CTC model, without torch: label cleaning, character vocabulary and greedy decoding.

Split from `src.ctc` (which re-exports everything here) so that the notebooks can run this code on a machine without
torch. The model predicts one CHARACTER per output frame; the CTC blank is the pad token, id 0.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from src.normalize import normalize

PAD_TOKEN = "[PAD]"          # also the CTC blank
UNK_TOKEN = "[UNK]"
WORD_DELIMITER = "|"         # stands for the space in the vocabulary
CLEAN_STEPS = ("nfkc", "collapse_whitespace")   # light cleaning of training labels (src.normalize step names)
DEFAULT_MIN_CHAR_COUNT = 5   # characters seen fewer times in the training labels become [UNK]


def clean_label(text: str) -> str:
    """Unicode NFKC, whitespace collapsed to single spaces, ends stripped. No lowercasing, no punctuation or diacritic
    removal. Training labels only."""
    return normalize(text, CLEAN_STEPS)


def build_vocab(cleaned_texts: list[str], min_count: int = DEFAULT_MIN_CHAR_COUNT) -> tuple[dict[str, int], dict]:
    """Character vocabulary of already cleaned texts.

    Returns (vocab, info). `vocab` maps token -> id: [PAD] = 0 (the CTC blank), [UNK] = 1, "|" = 2 (the space), then
    the characters seen at least `min_count` times, sorted by code point. Rarer characters are not in the vocabulary
    (the tokenizer maps them to [UNK]); `info` lists them with their counts.

    A literal "|" in a text would be indistinguishable from a space, so it raises instead of being merged silently.
    """
    if min_count < 1:
        raise ValueError("min_count must be >= 1")
    counts = Counter("".join(cleaned_texts))
    counts.pop(" ", None)   # the space is the word delimiter, not a character
    if WORD_DELIMITER in counts:
        raise ValueError(f"the text contains the word delimiter {WORD_DELIMITER!r} ({counts[WORD_DELIMITER]} times)")
    kept = sorted(c for c, n in counts.items() if n >= min_count)
    unk = {c: counts[c] for c in sorted(c for c, n in counts.items() if n < min_count)}
    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1, WORD_DELIMITER: 2}
    vocab.update({c: i for i, c in enumerate(kept, start=len(vocab))})
    info = {"vocab_size": len(vocab), "n_chars": len(kept), "min_count": min_count,
            "n_distinct_chars_seen": len(counts), "n_char_tokens_in_labels": int(sum(counts.values())),
            "unk_chars": unk, "n_unk_char_tokens": int(sum(unk.values()))}
    return vocab, info


def greedy_decode(ids, id_to_token: dict[int, str]) -> list[str]:
    """CTC greedy decoding of argmax ids (batch, frames), one string per row.

    Collapse repeated ids, then drop blanks ([PAD], and any negative id: -100 is the Trainer's padding) and [UNK],
    turn "|" into a space, and collapse whitespace.
    """
    pad_id = next(i for i, t in id_to_token.items() if t == PAD_TOKEN)
    out = []
    for row in np.atleast_2d(np.asarray(ids)):
        row = np.where(row < 0, pad_id, row)
        keep = np.concatenate([[True], row[1:] != row[:-1]]) if len(row) else np.zeros(0, dtype=bool)
        tokens = [id_to_token[int(i)] for i in row[keep]]
        text = "".join(" " if t == WORD_DELIMITER else "" if t in (PAD_TOKEN, UNK_TOKEN) else t for t in tokens)
        out.append(" ".join(text.split()))
    return out

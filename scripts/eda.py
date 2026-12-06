"""Quick EDA of the official TEDxTN segments (M1).

Usage: python scripts/eda.py

Writes numbers and plots to `results/m1_eda/` (committed: counts only, no corpus text) and word lists to
`data/eda/` (gitignored: they contain corpus text). Uses the official CSVs only, not the audio.

Covers: segments, hours, talks and durations per split; transcript and translation lengths; vocabulary and how much
of dev/test vocabulary is unseen in train; share of Latin-script (French/English) tokens per split and per talk;
hesitation tokens; how much the agreed normalization changes the references.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import SPLITS, TALK, asr_segments, join_split, st_segments  # noqa: E402
from src.normalize import HESITATION_PATTERNS, normalize, script_of  # noqa: E402

OUT = REPO_ROOT / "results" / "m1_eda"
TEXT_OUT = REPO_ROOT / "data" / "eda"
WHISPER_MAX_S = 30.0
HESITATION_RE = [re.compile(p, re.IGNORECASE) for p in HESITATION_PATTERNS]


def r(x: float, n: int = 2) -> float:
    return round(float(x), n)


def describe(s: pd.Series) -> dict:
    q = s.quantile([0.1, 0.5, 0.9])
    return {"mean": r(s.mean()), "p10": r(q[0.1]), "median": r(q[0.5]), "p90": r(q[0.9]), "max": r(s.max())}


def tokens_by_script(texts: pd.Series) -> Counter:
    c = Counter()
    for t in texts:
        for tok in t.split():
            c[script_of(tok)] += 1
    return c


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    TEXT_OUT.mkdir(parents=True, exist_ok=True)

    asr = {s: asr_segments(s) for s in SPLITS}
    st = {s: st_segments(s) for s in SPLITS}
    for s in SPLITS:
        asr[s]["norm"] = asr[s]["transcription"].map(normalize)
    summary: dict = {"splits": {}}

    # ---- size, talks, durations, lengths, script mix -----------------------------------------
    vocab = {}
    for s in SPLITS:
        a, m = asr[s], join_split(s)[0]
        words = a["norm"].str.split().str.len()
        scripts = tokens_by_script(a["norm"])
        n_tok = sum(scripts.values())
        has_latin = a["norm"].map(lambda t: any(script_of(w) == "latin" for w in t.split()))
        vocab[s] = Counter(w for t in a["norm"] for w in t.split())
        en_words = st[s]["translation"].str.split().str.len()
        tn_words = st[s]["transcription"].map(normalize).str.split().str.len()
        summary["splits"][s] = {
            "official_rows": len(m),
            "asr_segments": len(a),
            "empty_transcription_rows": int((m["transcription"].fillna("") == "").sum()),
            "st_segments": len(st[s]),
            "talks": int(a[TALK].nunique()),
            "hours": r(a["duration"].sum() / 3600),
            "duration_s": describe(a["duration"]),
            "segments_over_30s": int((a["duration"] > WHISPER_MAX_S).sum()),
            "segments_under_1s": int((a["duration"] < 1).sum()),
            "segments_per_talk": describe(a.groupby(TALK).size()),
            "minutes_per_talk": describe(a.groupby(TALK)["duration"].sum() / 60),
            "words_per_segment_normalized": describe(words),
            "tokens": n_tok,
            "token_share_by_script": {k: r(100 * scripts[k] / n_tok, 1) for k in ("arabic", "latin", "other")},
            "segments_with_latin_token_pct": r(100 * has_latin.mean(), 1),
            "vocabulary_types": len(vocab[s]),
            "translation_words_per_segment": describe(en_words),
            "en_to_tn_word_ratio": r(en_words.sum() / tn_words.sum()),
        }

    # ---- unseen words in dev/test ------------------------------------------------------------
    train_vocab = set(vocab["train"])
    for s in ("dev", "test"):
        v = vocab[s]
        unseen = {w: c for w, c in v.items() if w not in train_vocab}
        unseen_latin = sum(c for w, c in unseen.items() if script_of(w) == "latin")
        summary["splits"][s]["unseen_in_train"] = {
            "type_pct": r(100 * len(unseen) / len(v), 1),
            "token_pct": r(100 * sum(unseen.values()) / sum(v.values()), 1),
            "unseen_tokens_latin_pct": r(100 * unseen_latin / max(1, sum(unseen.values())), 1),
        }
        pd.Series(unseen).sort_values(ascending=False).to_csv(TEXT_OUT / f"unseen_{s}.csv", header=["count"])

    # ---- per-talk Latin share (talk = speaker in TEDx) ---------------------------------------
    rows = []
    for s in SPLITS:
        for talk, g in asr[s].groupby(TALK):
            sc = tokens_by_script(g["norm"])
            rows.append({"split": s, "talk": talk, "latin_pct": 100 * sc["latin"] / max(1, sum(sc.values())),
                         "minutes": g["duration"].sum() / 60})
    per_talk = pd.DataFrame(rows)
    summary["latin_pct_per_talk"] = {s: describe(per_talk.loc[per_talk.split == s, "latin_pct"]) for s in SPLITS}
    shared = set.intersection(*(set(asr[s][TALK]) for s in SPLITS))
    summary["talks_shared_between_splits"] = len(shared)

    # ---- hesitations and normalization effect (on raw transcripts) ---------------------------
    hes, changed, raw_tokens = Counter(), 0, 0
    for s in SPLITS:
        for raw_t, norm_t in zip(asr[s]["transcription"], asr[s]["norm"]):
            raw_toks = raw_t.split()
            raw_tokens += len(raw_toks)
            for tok in raw_toks:
                if any(p.fullmatch(tok) for p in HESITATION_RE):
                    hes[tok] += 1
            changed += sum(a != b for a, b in zip(raw_toks, norm_t.split())) if len(raw_toks) == len(norm_t.split()) \
                else len(raw_toks)
    summary["hesitations"] = {"tokens": sum(hes.values()), "pct_of_tokens": r(100 * sum(hes.values()) / raw_tokens, 2),
                              "distinct_forms": len(hes)}
    summary["normalization_changed_token_pct"] = r(100 * changed / raw_tokens, 2)
    pd.Series(hes).sort_values(ascending=False).to_csv(TEXT_OUT / "hesitations.csv", header=["count"])
    latin_vocab = Counter(w for t in asr["train"]["norm"] for w in t.split() if script_of(w) == "latin")
    pd.Series(latin_vocab).sort_values(ascending=False).head(200).to_csv(TEXT_OUT / "top_latin_train.csv",
                                                                         header=["count"])

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    per_talk.round(2).to_csv(OUT / "per_talk.csv", index=False)

    # ---- plots -------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for s in SPLITS:
        ax[0].hist(asr[s]["duration"], bins=60, range=(0, 32), histtype="step", density=True, label=s)
    ax[0].axvline(WHISPER_MAX_S, color="grey", ls="--", lw=1)
    ax[0].set(xlabel="segment duration (s)", ylabel="density", title="Segment durations")
    ax[0].legend()
    for s in SPLITS:
        ax[1].hist(per_talk.loc[per_talk.split == s, "latin_pct"], bins=24, range=(0, 72), histtype="step",
                   label=s)
    ax[1].set(xlabel="Latin-script tokens in talk (%)", ylabel="talks", title="Code-switching per talk")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(OUT / "durations_and_codeswitching.png", dpi=130)

    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\nwrote {OUT} and word lists in {TEXT_OUT}")


if __name__ == "__main__":
    main()

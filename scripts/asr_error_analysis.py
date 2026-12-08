"""Part A error analysis: run every `src.asr_analysis` analysis on one or more ASR run dirs and save the tables.

Inputs are run dirs written by `src.runs.write_run` (predictions.csv, per_utterance.csv, per_talk.csv, scores.json).
Default: the four Whisper-small runs of M2 (zero-shot and fine-tuned, dev and test). Add more later, e.g. the
large-v3-turbo zero-shot and w2v-BERT runs, by passing their dirs.

Writes, under --out (default results/m2_analysis/):
    summary.json                      one block per run: normalization sensitivity, substitution classes,
                                      segmentation events, loops, OOV, script breakdown, seen/unseen-speaker WER
    <run>/normalization.csv           WER/CER under stricter normalizations
    <run>/substitutions.csv           every substituted word pair with its class
    <run>/top_substitutions.csv       most frequent pairs
    <run>/loops.csv                   segments flagged as repetition loop or runaway length
    <run>/length_buckets.csv          WER by segment duration
    <run>/segmentation_examples.csv   merge/split examples

Usage:
    python scripts/asr_error_analysis.py [RUN_DIR ...] [--out results/m2_analysis]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json  # noqa: E402

import pandas as pd  # noqa: E402

from src import asr_analysis as aa  # noqa: E402
from src import runs  # noqa: E402
from src.data import load_transcriptions  # noqa: E402

M2 = runs.DEFAULT_RESULTS_DIR / "m2_whisper"
DEFAULT_RUNS = [M2 / f"{p}_transcribe_{s}" for p in ("zeroshot_whisper-small", "ft_asr_ft") for s in ("dev", "test")]
LEAKAGE_REPORT = runs.DEFAULT_RESULTS_DIR / "m1_leakage" / "report.json"


def seen_speaker_talks() -> set[str]:
    """Dev/test talks whose speaker name also appears on a train talk (scripts/check_leakage.py)."""
    if not LEAKAGE_REPORT.exists():
        return set()
    return {o["talk"] for o in json.loads(LEAKAGE_REPORT.read_text(encoding="utf-8"))["speaker_overlap"]}


def analyse(run_dir: Path, out_dir: Path, vocab, seen_talks: set[str]) -> dict:
    preds = runs.read_predictions(run_dir / "predictions.csv")
    per_utt = pd.read_csv(run_dir / "per_utterance.csv", encoding="utf-8", keep_default_na=False)
    per_talk = pd.read_csv(run_dir / "per_talk.csv", encoding="utf-8")
    scores = json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))
    out = out_dir / run_dir.name
    out.mkdir(parents=True, exist_ok=True)

    norm = aa.normalization_sensitivity(preds)
    norm.to_csv(out / "normalization.csv", index=False, encoding="utf-8", lineterminator="\n")

    subs = aa.substitution_pairs(preds)
    subs["class"] = [aa.classify_substitution(r, h) for r, h in zip(subs["ref_word"], subs["hyp_word"])]
    subs.to_csv(out / "substitutions.csv", index=False, encoding="utf-8", lineterminator="\n")
    top = subs.groupby(["ref_word", "hyp_word", "class"]).size().rename("count").reset_index()
    top.sort_values("count", ascending=False).head(100).to_csv(out / "top_substitutions.csv", index=False,
                                                               encoding="utf-8", lineterminator="\n")

    seg = aa.segmentation_events(preds)
    pd.DataFrame(seg.pop("examples")).to_csv(out / "segmentation_examples.csv", index=False, encoding="utf-8",
                                             lineterminator="\n")

    loops = aa.loop_flags(preds)
    flagged = loops[loops["loop"] | loops["runaway"]]
    flagged.to_csv(out / "loops.csv", index=False, encoding="utf-8", lineterminator="\n")
    # word errors in flagged segments, from per_utterance (same row order as predictions)
    flagged_errors = int(per_utt.loc[(loops["loop"] | loops["runaway"]).to_numpy(), "word_errors_norm"].sum())

    lb = aa.length_buckets(per_utt, preds["duration"])
    lb.to_csv(out / "length_buckets.csv", index=False, encoding="utf-8", lineterminator="\n")

    def pooled(mask):
        d = per_talk[mask]
        return round(100 * d["word_errors_norm"].sum() / d["ref_words_norm"].sum(), 2) if len(d) else None

    seen_mask = per_talk["audio_filename"].isin(seen_talks)
    total_errors = scores["asr"]["normalized"]
    n_errors = total_errors["word_substitutions"] + total_errors["word_deletions"] + total_errors["word_insertions"]
    return {
        "wer_norm": total_errors["wer"], "cer_norm": scores["asr"]["normalized"]["cer"],
        "word_errors": n_errors,
        "error_types": {k: total_errors[f"word_{k}"] for k in ("substitutions", "deletions", "insertions")},
        "normalization_sensitivity": norm.round(2).to_dict(orient="records"),
        "substitution_classes": subs["class"].value_counts().to_dict(),
        "substitution_class_pct": (100 * subs["class"].value_counts(normalize=True)).round(1).to_dict(),
        "segmentation": seg,
        "loops": {"n_loop": int(loops["loop"].sum()), "n_runaway": int(loops["runaway"].sum()),
                  "n_flagged": len(flagged), "word_errors_in_flagged": flagged_errors,
                  "pct_of_all_word_errors": round(100 * flagged_errors / n_errors, 1) if n_errors else None},
        "oov": aa.oov_breakdown(preds, vocab),
        "script_breakdown": scores["script_breakdown"]["ref_tokens"],
        "speaker_overlap_wer": {"seen_speaker_talks": pooled(seen_mask), "unseen_speaker_talks": pooled(~seen_mask),
                                "n_seen_talks": int(seen_mask.sum())},
        "per_talk_wer_norm": dict(zip(per_talk["audio_filename"], per_talk["wer_norm"].round(2))),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="*", type=Path, default=DEFAULT_RUNS)
    ap.add_argument("--out", type=Path, default=runs.DEFAULT_RESULTS_DIR / "m2_analysis")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    vocab = aa.train_vocabulary(load_transcriptions("train")["transcription"].fillna(""))
    seen = seen_speaker_talks()
    summary = {"train_vocabulary_size": len(vocab), "runs": {}}
    for d in args.run_dirs:
        print(f"analysing {d.name} ...", flush=True)
        summary["runs"][d.name] = analyse(d, args.out, vocab, seen)
    runs.write_json(args.out / "summary.json", summary)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

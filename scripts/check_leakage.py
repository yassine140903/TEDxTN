"""Check the official TEDxTN splits for leakage between train, dev and test.

Three checks, all on the official CSVs (no audio needed):
  1. Talk overlap: does any talk (audio_filename) or YouTube video appear in two splits?
  2. Speaker overlap: the corpus has no speaker column, but every file name ends with the speaker's name and the TEDx
     event. `SPEAKERS` below lists the speaker of each dev/test talk, read by hand from its file name; a train talk whose
     file name contains that name is flagged. Same-name talks are a strong hint of the same person, not a proof
     (the Ooredoo test talk only says "Nizar").
  3. Text overlap: dev/test segments whose normalized transcription also occurs verbatim in train, split by length
     (short ones such as "thank you" are expected; long ones would be real leakage).

Writes results/m1_leakage/report.json and text_overlap.csv, and prints a summary.

Usage:
    python scripts/check_leakage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import runs  # noqa: E402
from src.data import DEFAULT_DIR, TALK, load_transcriptions  # noqa: E402
from src.normalize import normalize  # noqa: E402

OUT_DIR = runs.DEFAULT_RESULTS_DIR / "m1_leakage"
LONG_WORDS = 5   # a shared segment of at least this many words counts as a "long" text overlap

# speaker of each dev/test talk, read from its file name; matched case-insensitively against train file names
SPEAKERS = {
    "Gahaf_mode_travelling_a_journey_in_search_of_truth_Elyes_Alias_Gahaf_Tounsi_TEDxENIB": "Gahaf_Tounsi",
    "Life_of_a_Rubiks_Cube_in_Tunisia_Mahmoud_Ibrahim_TEDxPiloteAriana": "Mahmoud_Ibrahim",
    "Obstacles_what_obstacles_Dhouha_Boukadi_at_TEDxCarthageWomen": "Dhouha_Boukadi",
    "The_harmony_in_chaos_Belkis_Anane_TEDxDjerba": "Belkis_Anane",
    "We_live_until_we_die_and_we_dont_live_while_I_am_dead_inside_Mohamed_Ali_Ben_Hadji_TEDxUniversityofCarthage":
        "Mohamed_Ali_Ben_Hadji",
    "Be_the_woman_you_always_wanted_to_be_Sarah_Arbi_TEDxJendoubaVille": "Sarah_Arbi",
    "La_Reconversion_Vers_La_Passion_Teyssir_Ksouri_TEDxBebDiwen": "Teyssir_Ksouri",
    "Pink_Banana_Good_News_from_Tunisia_Raya_Ben_Guiza_at_TEDxCarthageWomen": "Raya_Ben_Guiza",
    "TEDx_Ooreedo_Nizar": "Nizar",
    "The_invisible_war_of_leadership_Achref_Aouadi_TEDxDjerba": "Achref_Aouadi",
    "What_I_can_do_in_Tunisia_Rabii_Ben_Brahim_TEDxDjerba": "Rabii_Ben_Brahim",
}
SPLITS = ("train", "dev", "test")


def video_ids(data_dir: Path = DEFAULT_DIR) -> pd.DataFrame:
    """file name -> YouTube URL, from the official TEDxTN_URLS.txt."""
    rows = []
    for line in (data_dir / "TEDxTN_URLS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            url, name = line.split(maxsplit=1)
            rows.append({"url": url.strip(), TALK: name.strip()})
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    seg = {s: load_transcriptions(s) for s in SPLITS}
    talks = {s: set(seg[s][TALK]) for s in SPLITS}

    # 1. talks and videos
    talk_overlap = {f"{a}-{b}": sorted(talks[a] & talks[b]) for a, b in (("train", "dev"), ("train", "test"),
                                                                         ("dev", "test"))}
    urls = video_ids()
    split_of = {t: s for s in SPLITS for t in talks[s]}
    urls["split"] = urls[TALK].map(split_of)
    in_corpus = urls.dropna(subset=["split"])
    multi_split_urls = in_corpus.groupby("url")["split"].nunique()
    video_overlap = sorted(multi_split_urls[multi_split_urls > 1].index)

    # 2. speakers
    missing = sorted((talks["dev"] | talks["test"]) - set(SPEAKERS))
    if missing:
        raise SystemExit(f"no speaker listed for {missing}")
    speaker_overlap = []
    for talk, speaker in SPEAKERS.items():
        hits = sorted(t for t in talks["train"] if speaker.lower() in t.lower())
        if hits:
            speaker_overlap.append({"split": split_of[talk], "talk": talk, "speaker": speaker, "train_talks": hits})

    # 3. text
    norm = {s: seg[s]["transcription"].fillna("").map(normalize) for s in SPLITS}
    train_texts = set(norm["train"][norm["train"] != ""])
    rows = []
    for s in ("dev", "test"):
        d = seg[s].assign(norm=norm[s].to_numpy())
        hit = d[d["norm"].isin(train_texts) & (d["norm"] != "")]
        for r in hit.itertuples():
            rows.append({"split": s, TALK: getattr(r, TALK), "start": r.start, "end": r.end,
                         "n_words": len(r.norm.split()), "transcription": r.transcription})
    overlap = pd.DataFrame(rows, columns=["split", TALK, "start", "end", "n_words", "transcription"])
    text_summary = {}
    for s in ("dev", "test"):
        o = overlap[overlap["split"] == s]
        text_summary[s] = {"n_segments": len(seg[s]), "n_in_train": len(o),
                           "n_in_train_long": int((o["n_words"] >= LONG_WORDS).sum()),
                           "pct_in_train": round(100 * len(o) / len(seg[s]), 2)}

    report = {
        "talk_overlap": talk_overlap,
        "video_overlap": video_overlap,
        "speaker_overlap": speaker_overlap,
        "text_overlap": {"normalization": "src.normalize.normalize (default steps)", "long_words": LONG_WORDS,
                         **text_summary},
        "n_talks": {s: len(talks[s]) for s in SPLITS},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs.write_json(OUT_DIR / "report.json", report)
    overlap.to_csv(OUT_DIR / "text_overlap.csv", index=False, encoding="utf-8", lineterminator="\n")

    print("talk overlap:", {k: len(v) for k, v in talk_overlap.items()}, "| video overlap:", len(video_overlap))
    print("speaker overlap (same name in a train talk):")
    for o in speaker_overlap:
        print(f"  {o['split']:4s} {o['speaker']:20s} -> {o['train_talks']}")
    print("text overlap:", text_summary)
    print(f"-> {OUT_DIR}")


if __name__ == "__main__":
    main()

# TEDxTN — Tunisian Dialect ASR and Speech Translation

Joint GenAI / NLP project, Faculté des Sciences de Tunis. Due 20 Dec 2026.

Corpus: [TEDxTN](https://huggingface.co/datasets/fbougares/TEDxTN) — Tunisian Arabic speech with heavy French
code-switching.

## Scope

1. **ASR (required):** Tunisian audio → Tunisian transcription.
2. **Speech-to-text translation (required):** Tunisian audio → English text, end-to-end vs cascade.
3. **Optional extensions:** text normalization, dialect-variant identification.

## Status

Early setup. No results yet. Nothing in this README is a measured number.

## Layout

| Path | Purpose |
|---|---|
| `src/` | Shared code: scoring (WER/CER, sacreBLEU), text normalization, data loading. Notebooks import from here. |
| `scripts/` | Reproducible data pipeline: `fetch_official_csvs.py`, `check_mirror_join.py`, `download_audio.py`, `export_spotchecks.py`. |
| `01_Tunisian_ASR.ipynb` | Part A notebook (repo root). |
| `02_Speech_to_Text_Translation.ipynb` | Part B notebook (repo root). |
| `results/` | Every run's config, seed and metrics. |
| `data/` | **Gitignored.** Local audio and derived files. Rebuilt with the scripts. |

## Data and license

The corpus is released under **CC BY-NC-ND 4.0**. This repo contains no audio and no audio-derived files, and must
not. The official Hugging Face repo ships only CSVs and a URL list. Audio is rebuilt by downloading the videos,
converting to 16 kHz mono WAV and cutting segments from the CSV timestamps (`scripts/download_audio.py`); a verified
community mirror is used for speed (see below).

The official `train/dev/test` splits are talk-level and speaker-disjoint and are used as-is.

### Audio mirror provenance

Segment audio comes from the community mirror
[`Hediske/tedxtn-tunisian-segmented`](https://huggingface.co/datasets/Hediske/tedxtn-tunisian-segmented), pinned to
revision `8eef268bba217bfa2b59b742d472738a1946122f`. It is unofficial, so it was checked against the official CSVs
before use (`scripts/check_mirror_join.py`, report in `results/m0_mirror_join/`):

- **Join key:** the mirror has no talk id or timestamps, but its audio file names are
  `<audio_filename>_<start_ms>_<end_ms>.wav`, which gives an exact join on the official key. 267 keys differ by
  1 ms (the mirror truncates, we round); each has exactly one match.
- **Coverage:** dev 731/731 and test 842/842 segments. Train 15,321/15,702: two whole talks are missing from the
  mirror (`Le_Maghreb_TEDxCarthage_Nabil_Karoui`, `My_Problem_With_Dichotomies_TEDxCarthage_Tarek_Cheniti`, 381
  segments, 0.56 h). Both are hosted on Facebook rather than YouTube.
- **Text:** every matched transcript is identical to the official one, and every duration matches.
- **Audio:** 16 kHz mono WAV. Ten segments across the three splits were listened to and match their transcripts.

The two missing talks were rebuilt from the official URLs with `scripts/download_audio.py --missing` (yt-dlp, ffmpeg
16 kHz mono, cut on the official timestamps) and stored in the mirror's format. Their alignment was checked by ear
(start, middle and end of each talk) and by measuring where segment boundaries fall on pauses: a constant 10–20 ms
offset across each talk, no drift. With them, all 17,275 official ASR segments are covered.

Known corpus quirk: in `Le_Maghreb_TEDxCarthage_Nabil_Karoui` the segment at 1109.575–1114.461 s stops before its last
two transcribed words, which fall in the gap before the next segment. That is the official timestamp, not our cut, and
the segment is kept as released.

`scripts/download_audio.py --all` rebuilds every talk from the official URLs without the mirror.

## Reproducing

_To be filled in._ Training runs on Google Colab; local machine is for data prep, EDA and scoring.

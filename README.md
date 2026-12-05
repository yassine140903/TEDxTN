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
| `scripts/` | Reproducible data pipeline (e.g. `download_audio.py`). |
| `01_Tunisian_ASR.ipynb` | Part A notebook (repo root). |
| `02_Speech_to_Text_Translation.ipynb` | Part B notebook (repo root). |
| `results/` | Every run's config, seed and metrics. |
| `data/` | **Gitignored.** Local audio and derived files. Rebuilt with the scripts. |

## Data and license

The corpus is released under **CC BY-NC-ND 4.0**. This repo contains no audio and no audio-derived files, and must
not. The official Hugging Face repo ships only CSVs and a URL list. Audio is rebuilt by downloading the videos,
converting to 16 kHz mono WAV and cutting segments from the CSV timestamps (`scripts/download_audio.py`, not written
yet).

The official `train/dev/test` splits are talk-level and speaker-disjoint and are used as-is.

### Audio mirror provenance

_To be filled in after M0._ Community mirrors of the segmented audio exist on the Hugging Face Hub, but they are
unofficial. Whichever one is used must be verified against the official CSVs (row counts, exact transcript match,
spot checks) and credited here.

## Reproducing

_To be filled in._ Training runs on Google Colab; local machine is for data prep, EDA and scoring.

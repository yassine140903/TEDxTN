# TEDxTN: Tunisian Dialect ASR and Speech Translation

Joint GenAI / NLP project, Faculté des Sciences de Tunis. Due 20 Dec 2026.

Two tasks on [TEDxTN](https://huggingface.co/datasets/fbougares/TEDxTN), a corpus of Tunisian Arabic TEDx talks with heavy
French code-switching:

1. **Speech recognition (ASR):** Tunisian audio → Tunisian transcription. Notebook
   [`01_Tunisian_ASR.ipynb`](01_Tunisian_ASR.ipynb).
2. **Speech translation (ST):** Tunisian audio → English text, end-to-end model against cascade (ASR, then text
   translation). Notebook [`02_Speech_to_Text_Translation.ipynb`](02_Speech_to_Text_Translation.ipynb).

Both notebooks are in French and are the project's report. By default they read saved results: **no GPU, audio or download
needed.**

**Status:** both required tasks are complete. The optional extensions (text normalization as a task, dialect
identification) were not done.

## Quick start

From the repository root (runs were checked on Windows with Python 3.11):

```
pip install -r requirements.txt
jupyter lab        # or VS Code; if needed: pip install jupyterlab
```

Open the notebooks from the root of the repository and run all cells, **in this order**:

1. `01_Tunisian_ASR.ipynb`: speech recognition;
2. `02_Speech_to_Text_Translation.ipynb`: speech translation, whose cascades use the recognition models of notebook 01.

This is the reading order. Each notebook also runs on its own, because it reads saved results; each takes about a minute at
most.

Both notebooks also show and explain the code that produced the results (section 4.8 in notebook 01, 4.7 in notebook 02).
Two switches, **off by default**, control the parts that need more than the saved results:

| Switch | When set to `True` | Needs |
|---|---|---|
| `RUN_TRAINING` | Downloads the data and reruns the training and inference; new results go to `runs/` | GPU, `requirements-train.txt`, several hours |
| `RUN_DEMO` | Transcribes (notebook 01) or transcribes and translates (notebook 02) one audio file | Fine-tuned weights, `requirements-train.txt` |

## Results

The best checkpoint and the models are chosen on dev; test is only used to measure. One training seed per model. Test has
only 6 talks, so the notebooks give bootstrap confidence intervals for the main differences.

### ASR

Normalized WER / CER in %, lower is better (842 test segments).

| System | Dev | Test | Saved in |
|---|---|---|---|
| Whisper-small, zero-shot | 110.99 / 83.67 | 119.35 / 93.68 | `results/m2_whisper/zeroshot_whisper-small_transcribe_<split>` |
| Whisper-large-v3-turbo, zero-shot | 113.76 / 86.67 | 123.27 / 97.74 | `results/m3_cascades/zeroshot_whisper-large-v3-turbo_transcribe_<split>` |
| Whisper-small, fine-tuned | 37.27 / 17.20 | 36.33 / 18.50 | `results/m2_whisper/ft_asr_ft_transcribe_<split>` |
| **w2v-BERT 2.0 + CTC, fine-tuned** | 24.47 / 8.61 | 25.98 / 10.58 | `results/m4_w2vbert/ft_w2vbert_transcribe_<split>` |

### Speech translation

Higher is better (841 test segments: one has no reference translation). "BLEU" is our score, without punctuation or case.
"BLEU, paper setup" keeps the case: it is our reading of the TEDxTN paper's setup. FT = fine-tuned on TEDxTN.

| System | BLEU dev | BLEU test | BLEU test, paper setup | chrF test | COMET test |
|---|---|---|---|---|---|
| End-to-end Whisper-small, zero-shot | 4.85 | 6.35 | 5.93 | 27.25 | 0.533 |
| End-to-end Whisper-small, fine-tuned | 18.30 | 19.97 | 18.90 | 45.34 | 0.654 |
| Cascade: Whisper FT → NLLB-600M as is | 10.18 | 9.66 | 9.14 | 35.13 | 0.577 |
| Cascade: Whisper FT → NLLB-3.3B as is | 12.48 | 14.24 | 13.43 | 39.18 | 0.607 |
| Cascade: Whisper FT → NLLB-600M FT | 22.03 | 23.71 | 22.67 | 48.66 | 0.658 |
| **Cascade: w2v-BERT FT → NLLB-600M FT** | 26.03 | 29.33 | 28.00 | 53.48 | 0.706 |
| *Oracle: gold transcript → NLLB-600M as is* | 13.36 | 14.30 | 13.34 | 41.66 | 0.654 |
| *Oracle: gold transcript → NLLB-3.3B as is* | 16.98 | 19.96 | 18.79 | 46.23 | 0.690 |
| *Oracle: gold transcript → NLLB-600M FT* | 31.19 | 33.44 | 31.94 | 57.99 | 0.762 |

The oracle rows are a diagnosis, not usable systems: they translate human transcripts, which shows how much the ASR errors
cost.

### Main findings

- **Adaptation is decisive** in both tasks: none of the zero-shot models we tried is usable on Tunisian.
- **w2v-BERT + CTC is the best ASR.** Its gain over Whisper is on Tunisian words; on French words the two are level.
- **The w2v-BERT cascade is the best translation system**, on all 6 test talks. With Whisper as its ASR, the cascade leads
  the end-to-end model in BLEU, but not clearly in COMET.
- **These are comparisons of whole systems:** the models differ in size and training budget, and the cascades also learn
  from transcriptions, which the end-to-end model never sees.
- **Against the paper** (Bougares et al., 2025; its numbers are from its own setup): our WER is higher for the same models
  (36.3 against 27.8 for Whisper-small, 26.0 against 21.4 for w2v-BERT). Our translation BLEU is close for Whisper-small
  (18.9 against 18.5), and our best cascade scores 28.0 against 25.7 for the paper's best system. This is indicative only.

## Where each number comes from

Each run folder in `results/` has `predictions.csv` (reference and output per segment), `config.json` (arguments, model,
decoding, git commit, library versions) and `scores.json`. Notebook section 5.2 recomputes every headline score from the
predictions. COMET is the exception: the saved per-segment scores are averaged again, not recomputed.

| Folder | Content | Produced by |
|---|---|---|
| `m0_mirror_join/` | Audio mirror checked against the official CSVs | `scripts/check_mirror_join.py` |
| `m1_eda/`, `m1_leakage/` | Corpus statistics, split leakage check | `scripts/eda.py`, `scripts/check_leakage.py` |
| `m2_whisper/` | Whisper-small: ASR and end-to-end ST, zero-shot and fine-tuned; training histories | Kaggle run 1 |
| `m2_analysis/` | ASR error analysis tables | `scripts/asr_error_analysis.py` |
| `m3_mt_pilot/` | Choice of the translator, on dev only | Kaggle run 2 |
| `m3_cascades/` | Cascades and oracles; NLLB fine-tuning; Whisper-large-v3-turbo ASR | Kaggle runs 3, 4 and 6 |
| `m4_w2vbert/` | w2v-BERT 2.0 + CTC ASR, training history | Kaggle run 5 |
| `m5_st_analysis/` | ST data statistics; 50 test translations judged once, not blind (see notebook 02, section 6.2) | `scripts/st_data_stats.py` (statistics) |

To rescore any run without a GPU:

```
python scripts/score_predictions.py --predictions results/<run folder>/predictions.csv --task transcribe --out-dir <new folder>
```

Use `--task translate` for a translation run.

## Repository layout

| Path | Purpose |
|---|---|
| `01_Tunisian_ASR.ipynb`, `02_Speech_to_Text_Translation.ipynb` | The two report notebooks |
| `src/` | Shared code the notebooks and scripts import: data loading, normalization, scoring, models, error analysis, demo |
| `scripts/` | Command-line steps: data, training, inference, scoring, analysis, demo |
| `colab/` | Notebooks that ran the GPU work on Kaggle |
| `results/` | Every run's predictions, configuration and scores |
| `tests/` | Unit tests for `src/` and the scripts |
| `data/` | Corpus files and audio, **not in git**, rebuilt by the scripts |

## Dependencies

- `requirements.txt`: notebooks, scoring and analysis (CPU).
- `requirements-train.txt`: adds what training and inference need. It leaves `torch` to the platform (Kaggle and Colab
  already have it; elsewhere, install torch 2.6 or newer first).
- COMET needs `unbabel-comet`, which pins many libraries: install it in a separate environment, or last.
- `scripts/download_audio.py` also needs `ffmpeg`.

Tests: `pip install pytest`, then `python -m pytest tests`. The tests of the training code are skipped unless `torch` and
`requirements-train.txt` are installed.

## Model weights

The fine-tuned weights are too large for this repository. They are in the outputs of our Kaggle notebooks (links below,
**Output** tab). If a page does not open, ask the authors for access, or retrain with the steps below. To try the system
without downloading anything, use the [Kaggle demo](https://www.kaggle.com/code/yassine2003/tedxtn-demo). Otherwise, put each folder where training would write it (`runs/` is
not in git):

| Model | Folder | Training notebook in `colab/` | Weights |
|---|---|---|---|
| w2v-BERT 2.0 + CTC (best ASR) | `runs/w2vbert_ft/best` | `kaggle_w2vbert.ipynb` | [Kaggle](https://www.kaggle.com/code/yassine2003/tedxtn-w2v-bert-asr) |
| NLLB-600M (translator of the best system) | `runs/nllb600m_ft/best` | `kaggle_nllb_ft_comet.ipynb` | [Kaggle](https://www.kaggle.com/code/yassine2003/tedxtn-nllb-translation) |
| Whisper-small, ASR | `runs/asr_ft/best` | `kaggle_train_both.ipynb` | [Kaggle](https://www.kaggle.com/code/yassine2003/tedxtn-whisper-asr-and-st) |
| Whisper-small, end-to-end translation | `runs/st_ft/best` | `kaggle_train_both.ipynb` | [Kaggle](https://www.kaggle.com/code/yassine2003/tedxtn-whisper-asr-and-st) |

The first two are enough for our best system. The pretrained models they start from are public and download automatically from
Hugging Face. The corpus audio is never included (see [Data and license](#data-and-license)).

## Demo: transcribe and translate one audio file

**On Kaggle, nothing to install:** [tedxtn-demo](https://www.kaggle.com/code/yassine2003/tedxtn-demo) (code: `colab/kaggle_demo.ipynb`) already shows the result on three random
test clips. To try your own clip, copy the notebook, add an audio file under **Input**, and choose **Save Version → Save & Run
All** (no GPU needed, about 15 minutes).

**On your own machine,** with the first two weights in place, torch and `requirements-train.txt` installed:

```
python scripts/demo.py my_clip.wav                      # Tunisian transcription, then English translation
python scripts/demo.py my_clip.wav --no-translation     # transcription only: needs only w2v-BERT
```

The clip must last 30 s at most. A 16 kHz mono 16-bit WAV works directly; other formats need `ffmpeg`. A GPU is optional. If
something is missing, the program says what. It was run with the real weights on Kaggle (CPU): on the three clips, its
transcriptions and translations are identical to the saved evaluation outputs.

## Reproducing the experiments (GPU)

### 1. Data

```
python scripts/fetch_official_csvs.py           # official transcriptions and translations, join check
python scripts/fetch_mirror.py                  # segmented audio (~2.8 GB)
python scripts/download_audio.py --missing      # the 2 training talks the mirror lacks
```

### 2. Kaggle runs, in this order

Settings: accelerator **GPU T4 x2**, internet **on**, then **Save Version → Save & Run All**. Each notebook clones this
repository (the branch named in its `BRANCH` variable; set it to `main`) and fetches the data it needs. Runs 1 and 5 train on audio, so they also need the two rebuilt talks, attached as a
Kaggle dataset named `tedxtn-rebuilt-segments` (make it from the `--missing` step above).

| # | Notebook in `colab/` | What it does | Needs |
|---|---|---|---|
| 1 | `kaggle_train_both.ipynb` | Whisper-small: ASR and ST, zero-shot then fine-tuned | `tedxtn-rebuilt-segments`; optional `HF_TOKEN` secret |
| 2 | `kaggle_mt_pilot.ipynb` | Compares three translators on dev | |
| 3 | `kaggle_mt_cascades.ipynb` | Unadapted NLLB cascades, turbo ASR | Transcripts of run 1 |
| 4 | `kaggle_nllb_ft_comet.ipynb` | Fine-tunes NLLB-600M, its cascades, COMET | Transcripts of run 1 |
| 5 | `kaggle_w2vbert.ipynb` | Fine-tunes w2v-BERT 2.0 + CTC for ASR | `tedxtn-rebuilt-segments` |
| 6 | `kaggle_w2vbert_nllb_cascade.ipynb` | Best system: w2v-BERT → NLLB FT | Transcripts of run 5; output of run 4 as a Kaggle input |

- The transcripts of runs 1 and 5 are already in `results/`, so runs 3, 4 and 6 can be repeated on their own. Retraining an
  ASR model gives new transcripts, which must be put in `results/` and pushed first, because the runs clone the repository.
- In the original run 3, the NLLB fine-tuning and COMET parts failed (out of memory, library conflict). Run 4 is the fixed
  version, and the one that counts for both.
- `whisper_runs.ipynb` is an earlier manual version of run 1 for Colab; no reported result needs it.
- To get the fine-tuned weights without retraining, see [Model weights](#model-weights). A rerun gives close but not necessarily
  identical scores.

The same steps as plain commands are in notebook 01 (section 4.7) and notebook 02 (section 4.6). Training recipes are the
`RECIPE` block at the top of each `scripts/*_finetune.py`.

## Data and license

The corpus is released under **CC BY-NC-ND 4.0**. This repository contains no audio, and must not. The official release has
only CSVs and a list of video URLs.

The prediction files under `results/` quote the official dev/test transcriptions and English translations unchanged, as
references next to each model output, so that every number can be checked. That text belongs to the TEDxTN corpus
(Bougares et al., `fbougares/TEDxTN`) and is reproduced for non-commercial research use with attribution.

### Splits

The official train / dev / test splits are used as they are. They share no talk and no video, but they are **not
speaker-disjoint**: judging by the file names, 3 of the 11 dev/test talks are by someone who also speaks in train (one of the
three is only probable). Checked by `scripts/check_leakage.py`, discussed in notebook 01 (sections 2.3 and 6.9).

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

`python scripts/download_audio.py --all` rebuilds every talk from the official URLs without the mirror.

## References

- F. Bougares, S. Mdhaffar, H. Elleuch, Y. Estève. *TEDxTN: A Three-way Speech Translation Corpus for Code-Switched Tunisian
  Arabic – English.* ArabicNLP 2025. https://aclanthology.org/2025.arabicnlp-main.22/
- The models and metrics are referenced at the end of each notebook.

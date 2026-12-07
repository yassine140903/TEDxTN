# TEDxTN — Tunisian Dialect ASR and Speech Translation

Joint GenAI / NLP project, Faculté des Sciences de Tunis. Due 20 Dec 2026.

Corpus: [TEDxTN](https://huggingface.co/datasets/fbougares/TEDxTN) — Tunisian Arabic speech with heavy French
code-switching.

## Scope

1. **ASR (required):** Tunisian audio → Tunisian transcription.
2. **Speech-to-text translation (required):** Tunisian audio → English text, end-to-end vs cascade.
3. **Optional extensions:** text normalization, dialect-variant identification.

## Status

- **Done:** data pipeline and mirror verification (M0), scoring and normalization (M1), Whisper-small zero-shot and
  fine-tuned for ASR and end-to-end speech translation, scored on dev and test (M2).
- **Next:** cascade (ASR → text MT) and oracle cascade, error analysis, notebooks 01 and 02.

### Measured so far (Whisper-small)

Every number below is copied from `results/m2_whisper/<run>/scores.json`; each run folder also has its
`predictions.csv` and `config.json` (model, decoding, data counts, seed, git commit). WER/CER are normalized (`src/normalize.py`;
raw is 0.2–0.4 points higher for the fine-tuned model, 1.2–1.6 for zero-shot); BLEU "ours" is case-insensitive, "paper" is case-sensitive, both without punctuation.

| Model | Task | Dev | Test |
|---|---|---|---|
| zero-shot | ASR, WER / CER | 110.99 / 83.67 | 119.35 / 93.68 |
| fine-tuned (step 2,500) | ASR, WER / CER | 37.27 / 17.20 | 36.33 / 18.50 |
| zero-shot | ST, BLEU ours / paper | 4.85 / 4.58 | 6.35 / 5.93 |
| fine-tuned (step 1,500) | ST, BLEU ours / paper | 18.30 / 17.42 | 19.97 / 18.90 |

Both fine-tunes: Whisper-small, 2,500 steps of effective batch 32 (~5 epochs), one Kaggle T4 each; the checkpoint was
picked automatically on dev (normalized WER for ASR, BLEU "ours" for ST). Training curves and the dev predictions behind
every evaluation are in `results/m2_whisper/training/`. Test was scored once per model and used for nothing else.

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

The prediction files under `results/` (`predictions.csv`, `per_utterance.csv`, `eval_predictions/`) quote the official
dev/test transcriptions and English translations unchanged, as references next to each model output, so every reported
number can be re-checked. That text belongs to the TEDxTN corpus (Bougares et al., `fbougares/TEDxTN`), CC BY-NC-ND 4.0,
and is reproduced here for non-commercial research use with attribution.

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

## Whisper runs

Whisper-small zero-shot and fine-tuned, for ASR (`--task transcribe`) and end-to-end speech translation
(`--task translate`, audio to English). Code: `src/segments.py` (official segments + audio), `src/whisper.py`
(model, collator, batched generation), `src/runs.py` (run writing and scoring, shared with rescoring). Runs need a GPU:
use `colab/whisper_runs.ipynb` on Colab or Kaggle (it installs `requirements-train.txt`, which pins
transformers/accelerate/huggingface_hub and leaves torch to the platform). The fine-tunes are run with
`colab/kaggle_train_both.ipynb`: one Kaggle session with two T4s, the ASR fine-tune on one GPU and the speech-translation
fine-tune on the other, each followed by dev/test scoring of its best checkpoint and the matching zero-shot run. Each job
sees a single GPU, so the batch size is the recipe's.

```
python scripts/fetch_official_csvs.py && python scripts/fetch_mirror.py        # data (once per machine)

# zero-shot or fine-tuned inference on dev and/or test; --model takes a hub name or a local checkpoint folder
python scripts/whisper_infer.py --split dev,test --task transcribe --results-dir <results>
python scripts/whisper_infer.py --model <runs>/asr_ft/best --split dev --task transcribe

# fine-tuning: time a few steps first, then run (re-running the same command resumes)
python scripts/whisper_finetune.py --task transcribe --output-dir <runs>/asr_timing --max-steps 60 --eval-steps 30 --save-steps 30 --eval-limit 64
python scripts/whisper_finetune.py --task transcribe --output-dir <runs>/asr_ft --max-steps <N>

# rescore any predictions.csv without a GPU (also used for the MT cascade)
python scripts/score_predictions.py --predictions <results>/<run>/predictions.csv --task transcribe
```

- **Targets** are the official texts, raw. Normalization happens only at scoring (`src/normalize.py`, D-006).
- **Train filters** (train only): segments longer than 30 s and labels over 448 tokens are dropped, and the counts are
  saved in `config.json`. Dev and test are never filtered; every dev/test segment must have audio.
- **Fine-tuning recipe** is the `RECIPE` block at the top of `scripts/whisper_finetune.py` (agreed defaults). The best
  checkpoint is chosen on dev: normalized WER for transcribe, "ours" BLEU for translate. Test is never touched by
  training.
- **Resume and checkpoints:** `--resume auto` (default) continues from the newest `checkpoint-N` in `--output-dir`;
  `--resume none` refuses a folder that already has checkpoints. Checkpoint rotation keeps the newest and the best
  checkpoint whatever `--save-total-limit` says. With `--push-to-hub` (private repo, token from `HF_TOKEN`) a fresh
  session restores `last-checkpoint` from the hub.

Results layout (`results/<run_name>/`, or the Drive / `/kaggle/working` folder you pass as `--results-dir`):

| File | Content |
|---|---|
| `predictions.csv` | `audio_filename,start,end,duration,ref,hyp` (UTF-8) |
| `config.json` | every argument, model and commit, decoding, split, counts, seed, git commit and dirty flag, library versions, GPU, UTC time, wall time |
| `scores.json` | transcribe: `asr` (WER/CER raw and normalized) and `script_breakdown`; translate: `bleu` (paper and ours, chrF) |
| `per_utterance.csv`, `per_talk.csv` | transcribe only; per-talk rates are sum(errors) / sum(reference units) |

A fine-tuning folder also has `eval_predictions/step-N.csv` (the dev predictions behind every evaluation),
`log_history.json`, `timing.json`, `summary.json` and `best/`.

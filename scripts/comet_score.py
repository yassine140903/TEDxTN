"""Add COMET (Unbabel/wmt22-comet-da) scores to existing translation runs.

Usage (GPU advised; needs `pip install unbabel-comet`, which pins many libraries: install it last or in its own venv):
    python scripts/comet_score.py results/m2_whisper/ft_st_ft_translate_dev results/m3_mt_pilot
    python scripts/comet_score.py results/m3_cascades --batch-size 32 --gpus 1

Each argument is a run dir or a folder searched recursively for run dirs. A run dir qualifies if it has a
predictions.csv and a config.json with task "translate". For every one, the COMET model is fed
    src = the OFFICIAL GOLD transcription of the segment (`st_segments(split).transcription`, joined on the key),
    mt  = the run's hypothesis (`hyp`),   ref = the run's reference (`ref`, the official English translation).
The source is the gold transcription for EVERY system (end-to-end Whisper, oracle cascade and real cascade alike), so
all systems are scored against the same source text and COMET scores are comparable across them. A real cascade's own
ASR output is deliberately not used as source.

Writes next to predictions.csv: comet.json (system score, model, package version, source definition, counts) and
comet_segments.csv (one score per segment). scores.json and the rest of the run are not touched. Run dirs that already
have comet.json are skipped unless --overwrite. The COMET model is loaded once for all run dirs.

Caveat: COMET's encoder (XLM-R) has limited coverage of Tunisian Arabic (dialect, Arabizi, French code-switching), so
the source side contributes a weak signal; much of the score comes from comparing `mt` with `ref`. Read it as a
complement to BLEU / chrF, not as a replacement, and prefer differences between systems over absolute values.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import runs  # noqa: E402
from src.data import KEY, st_segments  # noqa: E402

COMET_MODEL = "Unbabel/wmt22-comet-da"
SOURCE_DEFINITION = ("official gold transcription: st_segments(split).transcription joined on (audio_filename, start, "
                     "end); the same source for every system, whatever ASR text a cascade translated")
COMET_JSON, COMET_CSV = runs.COMET_FILES


def find_run_dirs(paths: list[Path]) -> list[Path]:
    """Run dirs under `paths`, each path being a run dir itself or a folder searched recursively. Sorted, no duplicates.
    A run dir is a folder with predictions.csv and config.json (what `runs.write_run` writes)."""
    found: dict[Path, None] = {}
    for p in paths:
        p = Path(p)
        if not p.is_dir():
            raise SystemExit(f"{p} is not a folder")
        for pred in [p / "predictions.csv", *sorted(p.rglob("predictions.csv"))]:
            if pred.is_file() and (pred.parent / "config.json").is_file():
                found[pred.parent.resolve()] = None
    return sorted(found)


def read_task_split(run_dir: Path) -> tuple[str | None, str | None]:
    """(task, split) from the run's config.json."""
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return cfg.get("task"), cfg.get("split")


def comet_inputs(preds: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    """Predictions + gold source: the table COMET is run on, in the order of `preds`.

    `preds` is a predictions table (KEY, ref, hyp, ...), `seg` is `st_segments(split)` (KEY, transcription,
    translation). Every prediction must match a segment on the key and carry that segment's official translation as
    `ref` (otherwise the wrong split or a different file is being scored); either failure raises ValueError.
    Returns KEY + src, mt, ref.
    """
    m = preds[KEY + ["ref", "hyp"]].merge(seg[KEY + ["transcription", "translation"]], on=KEY, how="left",
                                          validate="one_to_one")
    unmatched = int(m["transcription"].isna().sum())
    if unmatched:
        raise ValueError(f"{unmatched} of {len(m)} predictions have no official segment with that key "
                         "(wrong split in config.json?)")
    n_bad_ref = int((m["ref"] != m["translation"]).sum())
    if n_bad_ref:
        raise ValueError(f"{n_bad_ref} of {len(m)} predictions have a ref that differs from the official translation")
    return pd.DataFrame({**{k: m[k] for k in KEY}, "src": m["transcription"], "mt": m["hyp"].fillna(""),
                         "ref": m["ref"]})


def model_commit(checkpoint_path: str) -> str | None:
    """Commit of the cached hub snapshot, read from the checkpoint path `.../snapshots/<commit>/checkpoints/model.ckpt`."""
    parts = Path(checkpoint_path).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


def comet_version() -> str:
    return importlib.metadata.version("unbabel-comet")


ENCODER_PATCH = ("comet.encoders.xlmr.XLMREncoder.forward reads the model output by name (return_dict=True) instead "
                 "of unpacking a 3-tuple: transformers 5 drops the None pooler from the tuple (COMET builds XLM-R with "
                 "add_pooling_layer=False), so the original unpacking fails; same tensors, same scores")


def patch_xlmr_encoder() -> None:
    """Make unbabel-comet 2.2.x's XLM-R encoder work with transformers 5 (Kaggle's image; see ENCODER_PATCH).

    The replacement returns exactly what the original returns under transformers 4: the CLS vector, the last hidden
    states, the tuple of all layers' hidden states and the attention mask."""
    from comet.encoders import xlmr

    def forward(self, input_ids, attention_mask, **kwargs):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True,
                         return_dict=True)
        return {"sentemb": out.last_hidden_state[:, 0, :], "wordemb": out.last_hidden_state,
                "all_layers": out.hidden_states, "attention_mask": attention_mask}

    xlmr.XLMREncoder.forward = forward


def load_comet(name: str):
    from comet import download_model, load_from_checkpoint

    patch_xlmr_encoder()
    path = download_model(name)
    return load_from_checkpoint(path), model_commit(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dirs", nargs="+", type=Path, help="run dirs or folders containing them")
    ap.add_argument("--model", default=COMET_MODEL)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--gpus", type=int, default=1, help="0 = CPU, 1 = one GPU (more = COMET multi-process mode)")
    ap.add_argument("--overwrite", action="store_true", help="recompute run dirs that already have comet.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    todo = []
    for d in find_run_dirs(args.run_dirs):
        task, split = read_task_split(d)
        if task != "translate":
            continue
        if split not in ("dev", "test", "train"):
            raise SystemExit(f"{d}: config.json has no usable split ({split!r})")
        if (d / COMET_JSON).exists() and not args.overwrite:
            print(f"skip {d} (has {COMET_JSON}; --overwrite to recompute)")
            continue
        todo.append((d, split))
    print(f"{len(todo)} translation run(s) to score")
    if not todo:
        return

    model, commit = load_comet(args.model)
    version = comet_version()
    segments = {}   # st_segments per split, read once
    for d, split in todo:
        t0 = time.monotonic()
        seg = segments.setdefault(split, st_segments(split))
        data = comet_inputs(runs.read_predictions(d / "predictions.csv"), seg)
        out = model.predict(data[["src", "mt", "ref"]].to_dict("records"), batch_size=args.batch_size,
                            gpus=args.gpus, progress_bar=False)
        if len(out.scores) != len(data):
            raise RuntimeError(f"{d}: COMET returned {len(out.scores)} scores for {len(data)} segments")
        seg_scores = data[KEY].copy()
        seg_scores["comet"] = out.scores
        info = runs.base_config(
            vars(args), run_dir=d.name, model=args.model, model_commit=commit, unbabel_comet_version=version,
            split=split, n_segments=len(data), system_score=float(out.system_score),
            source=SOURCE_DEFINITION, encoder_patch=ENCODER_PATCH, n_empty_hyp=int((data["mt"].str.strip() == "").sum()),
            note="XLM-R has limited Tunisian Arabic coverage: weak source-side signal; complement to BLEU/chrF")
        info = runs.finish_config(info, t0)
        for f in runs.COMET_FILES:   # never leave a half-old pair behind
            (d / f).unlink(missing_ok=True)
        seg_scores.to_csv(d / COMET_CSV, index=False, encoding="utf-8", lineterminator="\n")
        runs.write_json(d / COMET_JSON, info)
        print(f"[{d.name}] COMET {out.system_score:.4f} (n={len(data)}, {info['wall_time_s']} s)\n  -> {d}")


if __name__ == "__main__":
    main()

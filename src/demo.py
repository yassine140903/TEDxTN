"""Demo: one audio file -> Tunisian transcription (w2v-BERT + CTC) -> English translation (NLLB), our best system.

It calls the same functions as the evaluation (`src.ctc.transcribe`, `scripts/mt_translate.py`), on one clip instead of
a split. The fine-tuned weights are not in the repository; by default they are looked for where training writes them.

Anything missing (torch, weights, audio, ffmpeg) raises `DemoUnavailable`, whose message (in French, like the
notebooks) says what to do. torch is only imported when the demo really runs.
"""

from __future__ import annotations

import importlib.util
import io
import subprocess
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from src.segments import SAMPLE_RATE, WHISPER_WINDOW_S, PackedBlobs, SegmentDataset, decode_wav

REPO_ROOT = Path(__file__).resolve().parent.parent
ASR_DIR = REPO_ROOT / "runs" / "w2vbert_ft" / "best"
MT_DIR = REPO_ROOT / "runs" / "nllb600m_ft" / "best"
MAX_SECONDS = WHISPER_WINDOW_S   # the models were trained on segments of at most 30 s


class DemoUnavailable(Exception):
    """The demo cannot run here; the message says what is missing."""


def check_ready(asr_dir: Path, mt_dir: Path | None) -> None:
    """Raise DemoUnavailable, listing everything that is missing at once, unless the models can be loaded."""
    missing = [f"la bibliothèque `{m}`, à installer (dépendances : `requirements-train.txt`)"
               for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
    for label, folder in (("w2v-BERT (reconnaissance)", asr_dir), ("NLLB (traduction)", mt_dir)):
        if folder is not None and not ((folder / "config.json").is_file() and any(folder.glob("*.safetensors"))):
            missing.append(f"les poids de {label}, attendus dans {folder} (voir README.md, « Model weights »)")
    if missing:
        raise DemoUnavailable("La démo ne peut pas tourner ici. Il manque :\n" + "\n".join(f"  - {m}" for m in missing))


def _with_ffmpeg(path: Path) -> np.ndarray:
    """Any audio format -> 16 kHz mono float32. Reads a little more than the limit, enough to detect a long file."""
    command = ["ffmpeg", "-v", "error", "-i", str(path), "-t", str(MAX_SECONDS + 1), "-ac", "1", "-ar", str(SAMPLE_RATE),
               "-f", "s16le", "-"]
    try:
        done = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL)
    except FileNotFoundError:
        raise DemoUnavailable(f"{path.name} n'est pas un WAV 16 kHz mono 16 bits : il faut installer ffmpeg pour le "
                              "convertir.") from None
    if done.returncode != 0 or not done.stdout:
        raise DemoUnavailable(f"ffmpeg ne peut pas lire {path} : {done.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(done.stdout, dtype="<i2").astype(np.float32) / 32768.0


def load_audio(path: Path) -> np.ndarray:
    """A clip of at most 30 s as 16 kHz mono float32. WAV in that format needs nothing; the rest needs ffmpeg."""
    path = Path(path)
    if not path.is_file():
        raise DemoUnavailable(f"fichier audio introuvable : {path}")
    try:
        audio = decode_wav(path.read_bytes())
    except (ValueError, wave.Error, EOFError):
        audio = _with_ffmpeg(path)
    if not len(audio):
        raise DemoUnavailable(f"{path} ne contient aucun son")
    if len(audio) > MAX_SECONDS * SAMPLE_RATE:
        raise DemoUnavailable(f"l'extrait dépasse {MAX_SECONDS:.0f} s, la durée maximale des segments d'entraînement : "
                              "choisir un extrait plus court")
    return audio


def one_clip_dataset(audio: np.ndarray) -> SegmentDataset:
    """The clip as a one-item dataset, so that it goes through exactly the same code as the corpus."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(np.round(np.clip(audio, -1, 32767 / 32768) * 32768).astype("<i2").tobytes())
    blobs = PackedBlobs()
    ids = blobs.add_chunk([buffer.getvalue()])
    df = pd.DataFrame({"duration": [len(audio) / SAMPLE_RATE], "text": [""]})
    return SegmentDataset(df, blobs, np.array(ids), report=None)


def transcribe_clip(audio: np.ndarray, asr_dir: Path) -> str:
    """Tunisian transcription: fine-tuned w2v-BERT + greedy CTC, loaded as in scripts/ctc_infer.py."""
    import torch

    from src import ctc

    cuda = torch.cuda.is_available()
    processor = ctc.load_processor(asr_dir)
    model = ctc.load_model(asr_dir)
    if cuda:
        model.half()
    model.to("cuda" if cuda else "cpu").eval()
    return ctc.transcribe(model, processor, one_clip_dataset(audio), batch_size=1, num_workers=0)[0]


def translate_text(text: str, mt_dir: Path) -> str:
    """English translation of a Tunisian text: fine-tuned NLLB, same call as scripts/mt_translate.py."""
    import torch

    from scripts.mt_translate import translate_nllb

    translations, _ = translate_nllb(str(mt_dir), [text], "aeb_Arab", "eng_Latn", batch_size=1, max_new_tokens=200,
                                     fp16=torch.cuda.is_available())
    return translations[0]


def run(audio_path: Path, asr_dir: Path = ASR_DIR, mt_dir: Path | None = MT_DIR) -> dict[str, str | float]:
    """{"duration_s", "transcription"[, "translation"]} for one audio file; no translation if `mt_dir` is None."""
    asr_dir, mt_dir = Path(asr_dir), None if mt_dir is None else Path(mt_dir)
    check_ready(asr_dir, mt_dir)
    audio = load_audio(audio_path)
    import torch

    if not torch.cuda.is_available():
        print("Pas de GPU : calcul sur le processeur, plus lent et gourmand en mémoire (plusieurs Go).")
    out: dict[str, str | float] = {"duration_s": round(len(audio) / SAMPLE_RATE, 2),
                                   "transcription": transcribe_clip(audio, asr_dir)}
    if mt_dir is not None:
        # nothing recognized: nothing to translate (NLLB would invent a sentence)
        out["translation"] = translate_text(out["transcription"], mt_dir) if out["transcription"].strip() else ""
    return out


def show(audio_path: Path, asr_dir: Path = ASR_DIR, mt_dir: Path | None = MT_DIR) -> None:
    """Notebook version of `run`: a small table, or the explanation of what is missing (never an error)."""
    import html

    from IPython.display import HTML, display

    try:
        result = run(audio_path, asr_dir, mt_dir)
    except DemoUnavailable as e:
        print(e)
        return
    labels = {"transcription": "Transcription tunisienne", "translation": "Traduction anglaise"}
    rows = "".join(f"<tr><td style='text-align:left'><b>{label}</b></td><td dir='auto' style='text-align:start'>"
                   f"{html.escape(str(result[key])) or '<i>(vide)</i>'}</td></tr>"
                   for key, label in labels.items() if key in result)
    display(HTML(f"<p><b>{html.escape(Path(audio_path).name)}</b> ({result['duration_s']} s)</p><table>{rows}</table>"))

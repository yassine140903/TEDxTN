"""Demo: transcribe one Tunisian audio clip (30 s at most) and translate it to English with our best system.

Usage (from the repo root; needs requirements-train.txt, torch and the fine-tuned weights, see README.md):
    python scripts/demo.py my_clip.wav
    python scripts/demo.py my_clip.mp3 --asr-model path/to/w2vbert_ft/best --mt-model path/to/nllb600m_ft/best
    python scripts/demo.py my_clip.wav --no-translation

A 16 kHz mono 16-bit WAV needs nothing else; any other format needs ffmpeg. A GPU is optional (slower without).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import demo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("--asr-model", type=Path, default=demo.ASR_DIR, help="best/ folder of scripts/w2vbert_finetune.py")
    ap.add_argument("--mt-model", type=Path, default=demo.MT_DIR, help="best/ folder of scripts/nllb_finetune.py")
    ap.add_argument("--no-translation", action="store_true", help="transcription only (no NLLB needed)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    try:
        result = demo.run(args.audio, args.asr_model, None if args.no_translation else args.mt_model)
    except demo.DemoUnavailable as e:
        raise SystemExit(str(e))
    print("Transcription :", result["transcription"] or "(vide)")
    if "translation" in result:
        print("Traduction    :", result["translation"] or "(vide)")


if __name__ == "__main__":
    main()

"""Rebuild segmented audio for TEDxTN talks from the official video URLs.

Usage:
    python scripts/download_audio.py --talks Le_Maghreb_TEDxCarthage_Nabil_Karoui ...
    python scripts/download_audio.py --missing     # talks the mirror lacks, from results/m0_mirror_join/keys.csv
    python scripts/download_audio.py --all         # every talk in TEDxTN_URLS.txt (full rebuild, slow)

Per talk: yt-dlp fetches the best audio stream (no video) into its own directory under `data/youtube/raw/`, ffmpeg
converts it to 16 kHz mono 16-bit PCM WAV, and each official ASR segment (`src.data.asr_segments`) is cut on its
timestamps. Output is one parquet per talk in `data/youtube/segments/<split>/`, in the mirror's schema
(`audio{bytes, path}`, `sentence`, `duration`) with the mirror's file naming `<talk>_<start_ms>_<end_ms>.wav`, so
`src.mirror` can read both. Everything is under `data/` (gitignored): the corpus license forbids redistributing audio.
Requires ffmpeg on PATH and `pip install yt-dlp`.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import wave
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from src.data import DEFAULT_DIR as OFFICIAL_DIR, SPLITS, TALK, asr_segments  # noqa: E402

RATE = 16000
OUT = REPO_ROOT / "data" / "youtube"
KEYS = REPO_ROOT / "results" / "m0_mirror_join" / "keys.csv"


def read_urls() -> dict[str, str]:
    urls = {}
    for line in (OFFICIAL_DIR / "TEDxTN_URLS.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            url, name = line.split()
            urls[name] = url
    return urls


def missing_talks() -> list[str]:
    k = pd.read_csv(KEYS)
    return sorted(k.loc[k["status"] == "official_only", TALK].unique())


def fetch_wav(talk: str, url: str) -> Path:
    """Download audio and convert to 16 kHz mono WAV. Skips steps whose output already exists."""
    wav = OUT / "wav" / f"{talk}.wav"
    if wav.exists():
        return wav
    raw_dir = OUT / "raw" / talk
    raw_dir.mkdir(parents=True, exist_ok=True)
    if not any(raw_dir.iterdir()):
        subprocess.run([sys.executable, "-m", "yt_dlp", "-f", "bestaudio/best", "--no-playlist",
                        "-o", str(raw_dir / "source.%(ext)s"), url], check=True)
    src = next(p for p in raw_dir.iterdir() if p.name.startswith("source.") and not p.name.endswith(".part"))
    wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src),
                    "-vn", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(wav)], check=True)
    return wav


def wav_bytes(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def cut_segments(talk: str, split: str, wav: Path) -> tuple[Path, int, float]:
    """Cut every official ASR segment of `talk`; returns (parquet path, n segments, talk audio seconds)."""
    segs = asr_segments(split)
    segs = segs[segs[TALK] == talk]
    with wave.open(str(wav), "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (RATE, 1, 2), "unexpected WAV format"
        n_frames = w.getnframes()
        pcm = w.readframes(n_frames)
    total = n_frames / RATE
    late = segs[segs["end"] > total + 0.05]
    if len(late):
        raise ValueError(f"{talk}: {len(late)} segments end after the audio ({total:.1f} s); wrong video version?")
    rows = {"audio": [], "sentence": [], "duration": []}
    for r in segs.itertuples(index=False):
        a, b = round(r.start * RATE), round(r.end * RATE)
        name = f"{talk}_{round(r.start * 1000)}_{round(r.end * 1000)}.wav"
        rows["audio"].append({"bytes": wav_bytes(pcm[2 * a:2 * b]), "path": name})
        rows["sentence"].append(r.transcription)
        rows["duration"].append(float(r.duration))
    table = pa.table({
        "audio": pa.array(rows["audio"], pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
        "sentence": pa.array(rows["sentence"], pa.string()),
        "duration": pa.array(rows["duration"], pa.float64()),
    })
    out = OUT / "segments" / split / f"{talk}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out)
    return out, len(segs), total


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--talks", nargs="+")
    g.add_argument("--missing", action="store_true")
    g.add_argument("--all", action="store_true")
    args = ap.parse_args()

    urls = read_urls()
    talks = sorted(urls) if args.all else missing_talks() if args.missing else args.talks
    split_of = {t: s for s in SPLITS for t in asr_segments(s)[TALK].unique()}
    for talk in talks:
        if talk not in urls or talk not in split_of:
            raise SystemExit(f"unknown talk: {talk}")
        print(f"== {talk} ({split_of[talk]}) {urls[talk]}")
        wav = fetch_wav(talk, urls[talk])
        out, n, total = cut_segments(talk, split_of[talk], wav)
        print(f"   {n} segments from {total / 60:.1f} min of audio -> {out.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

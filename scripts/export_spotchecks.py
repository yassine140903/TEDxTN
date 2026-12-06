"""Export a few mirror segments as WAV for listening spot-checks against the official transcripts.

Usage: python scripts/export_spotchecks.py [--n 10] [--seed 0]

Picks matched segments from each split, spread over short, medium and long durations, and writes them to
`data/spotcheck/` (gitignored: audio and corpus text never leave the machine) with `sheet.csv`, which holds the
official transcription and translation and an empty `verdict` column to fill in while listening. Also checks that
each WAV header is 16 kHz mono and that its length matches the official duration.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from src.data import KEY, join_split  # noqa: E402
from src.mirror import DEFAULT_DIR, join_mirror  # noqa: E402

OUT = REPO_ROOT / "data" / "spotcheck"
SHARES = {"train": 0.6, "dev": 0.2, "test": 0.2}


def wav_info(b: bytes) -> tuple[int, int, float]:
    """(sample_rate, channels, seconds) from a PCM WAV header, walking chunks to find `data`."""
    channels, rate = struct.unpack_from("<HI", b, 22)
    bits = struct.unpack_from("<H", b, 34)[0]
    pos = 12
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack_from("<I", b, pos + 4)[0]
        if cid == b"data":
            return rate, channels, size / (rate * channels * bits // 8)
        pos += 8 + size + (size & 1)
    raise ValueError("no data chunk")


def pick(j: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    m = j[j["status"] == "matched"].copy()
    m["dur_bin"] = pd.qcut(m["duration"], 3, labels=["short", "medium", "long"])
    per_bin = [n // 3 + (i < n % 3) for i in range(3)]
    parts = [g.sample(min(k, len(g)), random_state=seed) for (_, g), k in zip(m.groupby("dur_bin", observed=True), per_bin)]
    return pd.concat(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, share in SHARES.items():
        k = max(1, round(args.n * share))
        j, _ = join_mirror(split)
        sel = pick(j, k, args.seed)
        tr, _ = join_split(split)
        sel = sel.merge(tr[KEY + ["translation"]], on=KEY, how="left")
        for parquet, g in sel.groupby("parquet"):
            audio = pq.read_table(DEFAULT_DIR / "data" / parquet, columns=["audio.bytes"]).column(0)
            for _, r in g.iterrows():
                b = audio[int(r["row"])].as_py()
                b = b["bytes"] if isinstance(b, dict) else b
                rate, ch, secs = wav_info(b)
                name = f"{len(rows) + 1:02d}_{split}_{r['audio_filename'][:40]}_{r['start']:.3f}.wav"
                (OUT / name).write_bytes(b)
                rows.append({
                    "file": name, "split": split, **{c: r[c] for c in KEY},
                    "duration": r["duration"], "wav_seconds": round(secs, 3), "rate": rate, "channels": ch,
                    "header_ok": rate == 16000 and ch == 1 and abs(secs - r["duration"]) <= 0.002,
                    "transcription": r["transcription"], "translation": r["translation"], "verdict": "",
                })
    sheet = pd.DataFrame(rows)
    sheet.to_csv(OUT / "sheet.csv", index=False, encoding="utf-8-sig")  # BOM so Excel shows Arabic correctly
    print(sheet[["file", "duration", "wav_seconds", "header_ok"]].to_string(index=False))
    print(f"\nwrote {len(sheet)} WAVs and sheet.csv to {OUT}")


if __name__ == "__main__":
    main()

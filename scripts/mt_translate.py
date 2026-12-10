"""Translate Tunisian Arabic text to English with a text model, then score it: the MT half of a cascade.

Input text is either the official transcriptions (`--source oracle`, the "oracle cascade": what MT does if ASR were
perfect) or the hypotheses of an ASR run (`--source results/.../predictions.csv`, the real cascade). References are the
official English translations of the speech-translation segments (`src.data.st_segments`, D-002), scored with the same
`src.runs` code as everything else.

Two model families:
  * `nllb`: a seq2seq MT model (e.g. facebook/nllb-200-distilled-600M) with source/target language codes
    (default aeb_Arab -> eng_Latn).
  * `llm`: an instruction-tuned causal LM (e.g. Qwen/Qwen2.5-7B-Instruct) with the fixed prompt `LLM_PROMPT`; the
    first non-empty line of the reply is kept (the prompt asks for the translation only).
Decoding is greedy for both, like Whisper (D-007).

Usage (GPU strongly advised):
    python scripts/mt_translate.py --family nllb --model facebook/nllb-200-distilled-600M --split dev --source oracle \\
        --results-dir results/m3_mt_pilot
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402

from src import runs  # noqa: E402
from src.data import KEY, st_segments  # noqa: E402

FAMILIES = ("nllb", "llm")
LLM_PROMPT = ("Translate the following Tunisian Arabic sentence into English. It may contain French words. "
              "Reply with the English translation only.\n\n{text}")


def load_inputs(split: str, source: str) -> pd.DataFrame:
    """Speech-translation segments of `split` with `src` (text to translate) and `text` (reference translation)."""
    seg = st_segments(split)
    if source == "oracle":
        src_text = seg["transcription"]
    else:
        asr = runs.read_predictions(Path(source))
        m = seg[KEY].merge(asr[KEY + ["hyp"]], on=KEY, how="left", validate="one_to_one")
        n_missing = int(m["hyp"].isna().sum())
        if n_missing:
            raise SystemExit(f"{source}: {n_missing} of {len(seg)} {split} segments have no ASR hypothesis "
                             "(wrong split or wrong file?)")
        src_text = m["hyp"]
    df = seg[KEY + ["duration"]].copy()
    df["src"] = src_text.fillna("").astype(str).to_numpy()
    df["text"] = seg["translation"].to_numpy()
    return df.reset_index(drop=True)


def _batches(order: list[int], size: int):
    for i in range(0, len(order), size):
        yield order[i:i + size]


def _longest_first(texts: list[str]) -> list[int]:
    """Indices sorted by length, longest first: similar lengths share a batch, and an out-of-memory error shows up at
    once. Outputs are written back to their original positions."""
    return sorted(range(len(texts)), key=lambda i: -len(texts[i]))


def translate_nllb(model_name: str, texts: list[str], src_lang: str, tgt_lang: str, batch_size: int,
                   max_new_tokens: int, fp16: bool) -> tuple[list[str], dict]:
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name, src_lang=src_lang)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.float16 if fp16 else torch.float32)
    model.to(device).eval()
    tgt_id = tok.convert_tokens_to_ids(tgt_lang)
    if tgt_id is None or tgt_id == tok.unk_token_id:
        raise SystemExit(f"unknown target language code {tgt_lang!r} for {model_name}")
    out = [""] * len(texts)
    for batch in tqdm(list(_batches(_longest_first(texts), batch_size)), desc="nllb"):
        enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = enc.to(device)
        with torch.inference_mode():
            ids = model.generate(**enc, forced_bos_token_id=tgt_id, num_beams=1, do_sample=False,
                                 max_new_tokens=max_new_tokens)
        for i, t in zip(batch, tok.batch_decode(ids, skip_special_tokens=True)):
            out[i] = t.strip()
    decoding = {"src_lang": src_lang, "tgt_lang": tgt_lang, "num_beams": 1, "do_sample": False,
                "max_new_tokens": max_new_tokens, "input_max_tokens": 256}
    return out, decoding


def first_line(reply: str) -> str:
    """First non-empty line of an LLM reply (it was asked for the translation only)."""
    for line in reply.strip().splitlines():
        if line.strip():
            return line.strip()
    return ""


def translate_llm(model_name: str, texts: list[str], batch_size: int, max_new_tokens: int,
                  fp16: bool) -> tuple[list[str], dict]:
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    tok.padding_side = "left"          # decoder-only generation continues from the right end of every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # device_map="auto" spreads a 7-8B model over both Kaggle T4s in fp16 (no quantization)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16 if fp16 else torch.float32,
                                                 device_map="auto")
    model.eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": LLM_PROMPT.format(text=t)}],
                                       tokenize=False, add_generation_prompt=True) for t in texts]
    out = [""] * len(texts)
    for batch in tqdm(list(_batches(_longest_first(texts), batch_size)), desc="llm"):
        enc = tok([prompts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False)
        enc = enc.to(model.device)
        with torch.inference_mode():
            ids = model.generate(**enc, num_beams=1, do_sample=False, max_new_tokens=max_new_tokens,
                                 pad_token_id=tok.pad_token_id)
        replies = tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, reply in zip(batch, replies):
            out[i] = first_line(reply)
    decoding = {"prompt": LLM_PROMPT, "chat_template": True, "num_beams": 1, "do_sample": False,
                "max_new_tokens": max_new_tokens, "postprocess": "first non-empty line of the reply"}
    return out, decoding


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--family", choices=FAMILIES, required=True)
    ap.add_argument("--model", required=True, help="hub name or local folder")
    ap.add_argument("--split", choices=("dev", "test"), required=True)
    ap.add_argument("--source", default="oracle", help="'oracle' or the predictions.csv of an ASR run")
    ap.add_argument("--src-lang", default="aeb_Arab", help="nllb only")
    ap.add_argument("--tgt-lang", default="eng_Latn", help="nllb only")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--fp16", choices=("auto", "on", "off"), default="auto", help="auto = on if CUDA is available")
    ap.add_argument("--limit", type=int, default=None, help="first N segments only (smoke test; recorded)")
    ap.add_argument("--results-dir", type=Path, default=runs.DEFAULT_RESULTS_DIR)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    import torch

    from src.whisper import device_info, resolved_commit

    source_tag = "oracle" if args.source == "oracle" else "asr"
    run_name = args.run_name or f"mt_{args.model.rstrip('/').split('/')[-1]}_{source_tag}_{args.split}"
    run_dir = args.results_dir / run_name
    runs.check_run_dir(run_dir, args.overwrite)   # fail before loading anything
    fp16 = torch.cuda.is_available() if args.fp16 == "auto" else args.fp16 == "on"

    t0 = time.monotonic()
    data = load_inputs(args.split, args.source)
    if args.limit:
        data = data.head(args.limit)
    texts = data["src"].tolist()
    if args.family == "nllb":
        hyps, decoding = translate_nllb(args.model, texts, args.src_lang, args.tgt_lang, args.batch_size,
                                        args.max_new_tokens, fp16)
    else:
        hyps, decoding = translate_llm(args.model, texts, args.batch_size, args.max_new_tokens, fp16)

    preds = runs.predictions_frame(data, hyps)
    config = runs.base_config(
        vars(args), run_name=run_name, family=args.family, model=args.model, model_commit=resolved_commit(args.model),
        task="translate", split=args.split, source=args.source, decoding=decoding, fp16=fp16, limit=args.limit,
        n_segments=len(data), n_empty_source=int((data["src"].str.strip() == "").sum()), **device_info())
    config = runs.finish_config(config, t0)
    scores = runs.write_run(run_dir, preds, "translate", config, args.overwrite)
    print(f"\n[{run_name}] {runs.headline('translate', scores)}\n  -> {run_dir}")


if __name__ == "__main__":
    main()

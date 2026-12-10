"""Whisper: loading, label/feature collation and batched generation (transformers 5.x, torch).

Language and task are set in exactly two places, from the same two arguments:
  * the TOKENIZER prefix (`<|startoftranscript|><|ar|><|transcribe or translate|><|notimestamps|>`), which builds the
    training labels;
  * the model's GENERATION CONFIG (`language`, `task`), which makes `generate` start from the same prefix.
The deprecated `forced_decoder_ids` is cleared so it cannot override either. Timestamps are off everywhere.

`transformers` is imported inside the functions that need it, so the pure helpers (`build_labels`,
`SpeechCollator` with a stub processor) can be tested without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.segments import SAMPLE_RATE, SegmentDataset

DEFAULT_MODEL = "openai/whisper-small"
DEFAULT_LANGUAGE = "ar"
IGNORE_INDEX = -100   # label value that the loss skips (padding)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def load_processor(name_or_path: str, language: str, task: str):
    """Feature extractor + tokenizer; the tokenizer prefixes every label with language and task, no timestamps."""
    from transformers import WhisperProcessor

    processor = WhisperProcessor.from_pretrained(name_or_path)
    processor.tokenizer.set_prefix_tokens(language=language, task=task, predict_timestamps=False)
    return processor


def configure_generation(model, language: str, task: str, num_beams: int = 1, max_new_tokens: int = 225) -> None:
    """Point the model's generation config at `language`/`task`, greedy by default, no timestamps."""
    gc = model.generation_config
    gc.language = language
    gc.task = task
    gc.forced_decoder_ids = None      # deprecated; the language/task above replace it
    if hasattr(model.config, "forced_decoder_ids"):
        model.config.forced_decoder_ids = None
    gc.return_timestamps = False
    gc.num_beams = num_beams
    gc.max_new_tokens = max_new_tokens
    gc.use_cache = True               # training sets config.use_cache=False; generation must still use the KV cache


def load_model(name_or_path: str, language: str, task: str, num_beams: int = 1, max_new_tokens: int = 225):
    from transformers import WhisperForConditionalGeneration

    model = WhisperForConditionalGeneration.from_pretrained(name_or_path)
    configure_generation(model, language, task, num_beams, max_new_tokens)
    return model


def generation_params(model) -> dict:
    """The decoding settings actually in force, for config.json."""
    gc = model.generation_config
    keys = ("language", "task", "num_beams", "max_new_tokens", "return_timestamps", "do_sample", "use_cache")
    return {k: getattr(gc, k, None) for k in keys}


def resolved_commit(name_or_path: str) -> str | None:
    """Commit hash of the cached hub snapshot of a hub model (None for a local path or if not cached)."""
    if Path(name_or_path).exists():
        return None
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(name_or_path, local_files_only=True)).name
    except Exception:   # provenance only; never stop a run for it
        return None


def device_info() -> dict:
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return {"device": "cuda", "gpu_name": props.name, "gpu_memory_gb": round(props.total_memory / 2**30, 1),
                "cuda": torch.version.cuda}
    return {"device": "cpu", "gpu_name": None, "gpu_memory_gb": None, "cuda": None}


def set_seed(seed: int) -> None:
    from transformers import set_seed as hf_set_seed

    hf_set_seed(seed)


# --------------------------------------------------------------------------- #
# Labels and batches
# --------------------------------------------------------------------------- #

def label_lengths(tokenizer, texts: list[str]) -> list[int]:
    """Token count of each label as the model will see it: prefix + text + end-of-text, special tokens included."""
    return [len(ids) for ids in tokenizer(texts)["input_ids"]]


def build_labels(token_ids: list[list[int]], decoder_start_token_id: int) -> torch.Tensor:
    """Right-pad label ids with -100 (ignored by the loss) and drop the leading decoder start token.

    The tokenizer starts every label with `<|startoftranscript|>`. The model prepends that token again when it
    shifts the labels right to make the decoder input, so keeping it here would put it in twice. (Standard HF
    Whisper fine-tuning recipe.)
    """
    width = max(len(x) for x in token_ids)
    labels = torch.full((len(token_ids), width), IGNORE_INDEX, dtype=torch.long)
    for i, ids in enumerate(token_ids):
        labels[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    if (labels[:, 0] == decoder_start_token_id).all():
        labels = labels[:, 1:]
    return labels


class SpeechCollator:
    """List of {"audio", "text"} items -> {"input_features", "labels"} (labels only if `with_labels`).

    The log-mel features are computed here, in the DataLoader workers, so they overlap with the GPU step. The feature
    extractor pads/truncates every clip to 30 s, so batches always have the shape (batch, 80, 3000).
    """

    def __init__(self, processor, decoder_start_token_id: int | None = None, with_labels: bool = True):
        self.processor = processor
        self.decoder_start_token_id = decoder_start_token_id
        self.with_labels = with_labels

    def __call__(self, items: list[dict]) -> dict:
        audio = [item["audio"] for item in items]
        features = self.processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        batch = {"input_features": features["input_features"]}
        if self.with_labels:
            ids = self.processor.tokenizer([item["text"] for item in items])["input_ids"]
            batch["labels"] = build_labels(ids, self.decoder_start_token_id)
        return batch


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #

def generate_texts(model, processor, dataset: SegmentDataset, *, language: str, task: str, num_beams: int = 1,
                   max_new_tokens: int = 225, batch_size: int = 16, num_workers: int = 2) -> list[str]:
    """One hypothesis string per dataset item, in the dataset's order.

    Items are processed longest audio first: clips of similar length give similar output lengths, so a batch does
    not wait for one long transcription (and an out-of-memory error shows up in the first batch, not the last).
    Results are put back in the original order before returning.
    """
    from tqdm.auto import tqdm

    param = next(model.parameters())
    order = np.argsort(-dataset.df["duration"].to_numpy(), kind="stable")
    loader = DataLoader(dataset.subset(order), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=SpeechCollator(processor, with_labels=False))
    model.eval()
    sorted_hyps: list[str] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"{task} {language}"):
            features = batch["input_features"].to(param.device, dtype=param.dtype)
            ids = model.generate(input_features=features, language=language, task=task, num_beams=num_beams,
                                 max_new_tokens=max_new_tokens, return_timestamps=False)
            sorted_hyps += [t.strip() for t in processor.tokenizer.batch_decode(ids, skip_special_tokens=True)]
    hyps: list[str] = [""] * len(dataset)
    for position, original_index in enumerate(order):
        hyps[int(original_index)] = sorted_hyps[position]
    return hyps

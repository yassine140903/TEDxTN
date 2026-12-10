"""w2v-BERT 2.0 + CTC: character vocabulary, label cleaning, batches, greedy decoding and batched inference (transformers 5.x).

The model predicts one CHARACTER per output frame (blank = the pad token, id 0). Everything here is a small function,
so the parts that need no model (vocabulary, cleaning, decoding, padding masks) can be tested without any download.

Labels vs references: `clean_label` (NFKC + whitespace) is applied to TRAINING LABELS only, to keep the character
inventory small. The references used for scoring are always the raw official texts, normalized by `src.scoring` inside
`runs.score_predictions`; nothing in this module touches them.

The label and decoding functions live in `src.ctc_text` (no torch needed) and are re-exported here.

`transformers` is imported inside the functions that need it, as in `src.whisper`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.ctc_text import (DEFAULT_MIN_CHAR_COUNT, PAD_TOKEN, UNK_TOKEN, WORD_DELIMITER,  # noqa: F401 (re-exported)
                          build_vocab, clean_label, greedy_decode)
from src.segments import SAMPLE_RATE, SegmentDataset
from src.whisper import build_labels

DEFAULT_MODEL = "facebook/w2v-bert-2.0"
BLANK_LOGIT = -1e4           # fits in fp16 (max 65504); used to turn padded frames into blanks


# --------------------------------------------------------------------------- #
# Labels and vocabulary
# --------------------------------------------------------------------------- #

def write_vocab(vocab: dict[str, int], path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(vocab, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #

def build_processor(model_name: str, vocab: dict[str, int]):
    """Feature extractor of `model_name` (SeamlessM4T, 16 kHz) + a CTC tokenizer built from `vocab`.

    The tokenizer only reads a vocab.json at construction, so a throw-away temp file is used: every DDP process can
    build its own processor without waiting for the main process to write the real vocab.json.
    """
    import tempfile

    from transformers import SeamlessM4TFeatureExtractor, Wav2Vec2BertProcessor, Wav2Vec2CTCTokenizer

    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(model_name)
    if feature_extractor.sampling_rate != SAMPLE_RATE:
        raise ValueError(f"expected a {SAMPLE_RATE} Hz feature extractor, got {feature_extractor.sampling_rate}")
    with tempfile.TemporaryDirectory() as tmp:
        write_vocab(vocab, Path(tmp) / "vocab.json")
        # no <s> / </s>: they would be added behind our vocabulary and are never used
        tokenizer = Wav2Vec2CTCTokenizer(str(Path(tmp) / "vocab.json"), unk_token=UNK_TOKEN, pad_token=PAD_TOKEN,
                                         word_delimiter_token=WORD_DELIMITER, bos_token=None, eos_token=None)
    return Wav2Vec2BertProcessor(feature_extractor=feature_extractor, tokenizer=tokenizer)


def load_processor(path: str | Path):
    """Processor saved with `processor.save_pretrained` (best/ folder of a fine-tune)."""
    from transformers import Wav2Vec2BertProcessor

    return Wav2Vec2BertProcessor.from_pretrained(str(path))


def model_kwargs(recipe: dict, vocab_size: int, pad_token_id: int) -> dict:
    """Config overrides for `Wav2Vec2BertForCTC.from_pretrained` from the recipe (keys of RECIPE in the script)."""
    return {"vocab_size": vocab_size, "pad_token_id": pad_token_id, "add_adapter": True,
            "ctc_loss_reduction": recipe["ctc_loss_reduction"], "ctc_zero_infinity": recipe["ctc_zero_infinity"],
            "layerdrop": recipe["layerdrop"], "mask_time_prob": recipe["mask_time_prob"],
            # facebook/w2v-bert-2.0 ships with apply_spec_augment=False, which would silently switch time masking off
            "apply_spec_augment": True,
            "attention_dropout": recipe["attention_dropout"], "hidden_dropout": recipe["hidden_dropout"],
            "feat_proj_dropout": recipe["feat_proj_dropout"], "final_dropout": recipe["final_dropout"]}


def load_model(name_or_path: str | Path, **overrides):
    """`Wav2Vec2BertForCTC`. For the pretrained encoder pass `model_kwargs(...)` (the CTC head is then new); for a
    fine-tuned folder pass nothing."""
    from transformers import Wav2Vec2BertForCTC

    return mean_loss_for_trainer(Wav2Vec2BertForCTC.from_pretrained(str(name_or_path), **overrides))


def mean_loss_for_trainer(model):
    """Tell the Trainer that this model's loss is a plain per-batch mean.

    `Wav2Vec2BertForCTC.forward` takes **kwargs, so the Trainer assumes the loss is normalised by a token count that
    it passes in (`num_items_in_batch`, as for causal LMs). The CTC loss ignores that count, so the Trainer would
    skip the division by the gradient-accumulation steps and multiply the loss by the number of processes: the loss
    (and the gradient clipping, which sees the gradient norm) would be off by accumulation x world size. With
    `accepts_loss_kwargs = False` the Trainer treats the loss as a per-batch mean and scales it correctly.
    """
    model.accepts_loss_kwargs = False
    return model


def model_info(model) -> dict:
    """The config values that define the recipe, as actually in force, for config.json."""
    c = model.config
    keys = ("vocab_size", "pad_token_id", "add_adapter", "adapter_stride", "num_adapter_layers", "ctc_loss_reduction",
            "ctc_zero_infinity", "layerdrop", "mask_time_prob", "mask_time_length", "mask_time_min_masks",
            "apply_spec_augment", "attention_dropout", "hidden_dropout", "feat_proj_dropout", "final_dropout",
            "conformer_conv_dropout", "activation_dropout", "num_hidden_layers", "hidden_size")
    return {"n_parameters": sum(p.numel() for p in model.parameters()), **{k: getattr(c, k, None) for k in keys}}


# --------------------------------------------------------------------------- #
# Batches
# --------------------------------------------------------------------------- #

class CTCCollator:
    """List of {"audio", "text"} items -> {"input_features", "attention_mask"[, "labels"]}.

    Features (80 mel bins, two frames stacked -> 160 x 50 frames/s) are computed here, in the DataLoader workers,
    and padded to the longest clip of the batch with an attention mask. Labels are the cleaned texts as character ids,
    padded with -100 (ignored by the CTC loss).
    """

    def __init__(self, processor, with_labels: bool = True):
        self.processor = processor
        self.with_labels = with_labels

    def __call__(self, items: list[dict]) -> dict:
        features = self.processor.feature_extractor([item["audio"] for item in items], sampling_rate=SAMPLE_RATE,
                                                    padding=True, return_attention_mask=True, return_tensors="pt")
        batch = {"input_features": features["input_features"], "attention_mask": features["attention_mask"]}
        if self.with_labels:
            ids = self.processor.tokenizer([clean_label(item["text"]) for item in items])["input_ids"]
            # no start token to drop in CTC labels: -1 never occurs, so build_labels only pads
            batch["labels"] = build_labels(ids, decoder_start_token_id=-1)
        return batch


# --------------------------------------------------------------------------- #
# Frames, padding and decoding
# --------------------------------------------------------------------------- #

def estimate_output_frames(duration_s: float, adapter_stride: int = 2, adapter_kernel: int = 3,
                           num_adapter_layers: int = 1) -> int:
    """Number of CTC output frames for a clip: 100 mel frames/s stacked in pairs (50/s), then the adapter's stride."""
    n = int(round(duration_s * SAMPLE_RATE))
    frames = max((n - 400) // 160 + 1, 0) // 2
    for _ in range(num_adapter_layers):
        frames = (frames + 2 * (adapter_kernel // 2) - adapter_kernel) // adapter_stride + 1
    return frames


def min_ctc_frames(ids: list[int]) -> int:
    """Frames CTC needs to emit `ids`: one per label plus one blank between two equal neighbours."""
    return len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))


def output_lengths(model, attention_mask: torch.Tensor) -> torch.Tensor:
    """Valid output frames per clip, computed exactly as the model does for the CTC loss."""
    return model._get_feat_extract_output_lengths(attention_mask.sum(-1)).to(torch.long)


def blank_out_padding(logits: torch.Tensor, lengths: torch.Tensor, blank_id: int) -> torch.Tensor:
    """Logits (batch, frames, vocab) with every frame at or after `lengths` replaced by a clear 'blank'.

    The frames behind a clip's end are computed from padding; without this a clip could emit stray characters there.
    """
    pad = torch.arange(logits.shape[1], device=logits.device)[None, :] >= lengths[:, None]
    blank_row = torch.full((logits.shape[-1],), BLANK_LOGIT, dtype=logits.dtype, device=logits.device)
    blank_row[blank_id] = 0
    return torch.where(pad[..., None], blank_row, logits)


def id_to_token_map(processor) -> dict[int, str]:
    return {i: t for t, i in processor.tokenizer.get_vocab().items()}


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #

def transcribe(model, processor, dataset: SegmentDataset, *, batch_size: int = 16, num_workers: int = 2,
               sort_by_length: bool = True) -> list[str]:
    """One hypothesis string per dataset item, in the dataset's order (greedy CTC decoding).

    By default items go through the model longest audio first, so padding is small and an out-of-memory error shows
    up in the first batch, not the last; results are put back in the original order before returning. With
    `sort_by_length=False` the batches are consecutive items, i.e. the batches the Trainer builds during evaluation
    (a clip's last frames depend slightly on how much padding follows it, so only then are the numbers identical).
    """
    from tqdm.auto import tqdm

    param = next(model.parameters())
    blank_id = model.config.pad_token_id
    id_to_token = id_to_token_map(processor)
    order = (np.argsort(-dataset.df["duration"].to_numpy(), kind="stable") if sort_by_length
             else np.arange(len(dataset)))
    loader = DataLoader(dataset.subset(order), batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=CTCCollator(processor, with_labels=False))
    model.eval()
    sorted_hyps: list[str] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc="transcribe"):
            mask = batch["attention_mask"].to(param.device)
            logits = model(input_features=batch["input_features"].to(param.device, dtype=param.dtype),
                           attention_mask=mask).logits
            logits = blank_out_padding(logits, output_lengths(model, mask), blank_id)
            sorted_hyps += greedy_decode(logits.argmax(-1).cpu().numpy(), id_to_token)
    hyps: list[str] = [""] * len(dataset)
    for position, original_index in enumerate(order):
        hyps[int(original_index)] = sorted_hyps[position]
    return hyps

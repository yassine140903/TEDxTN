"""Tests for src.ctc: vocabulary, label cleaning, collator, padding masks, greedy decoding and batched inference.

They need torch and transformers but no download: the feature extractor is built from its default config and the
model is a tiny randomly initialised Wav2Vec2BertForCTC.
"""

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src import ctc  # noqa: E402
from src.whisper import IGNORE_INDEX  # noqa: E402

ID_TO_TOKEN = {0: "[PAD]", 1: "[UNK]", 2: "|", 3: "a", 4: "b", 5: "ا"}


# --------------------------------------------------------------------------- #
# Cleaning and vocabulary
# --------------------------------------------------------------------------- #

def test_clean_label_is_light():
    assert ctc.clean_label("  Hello   World\n") == "Hello World"            # whitespace only collapsed
    assert ctc.clean_label("ﬁx") == "fix"                                    # NFKC folds the ligature
    assert ctc.clean_label("Salut, ça va ? ") == "Salut, ça va ?"                # case, punctuation, accents kept
    assert ctc.clean_label("كَتَبَ") == "كَتَبَ"                                    # Arabic diacritics kept (NFKC-stable)


def test_build_vocab_orders_tokens_and_applies_the_threshold():
    texts = ["aab b", "ab ا", "aaa"]            # a:6 b:3 ا:1 ; one space (delimiter) is not a character
    vocab, info = ctc.build_vocab(texts, min_count=3)
    assert vocab == {"[PAD]": 0, "[UNK]": 1, "|": 2, "a": 3, "b": 4}
    assert info["unk_chars"] == {"ا": 1} and info["n_unk_char_tokens"] == 1
    assert info["vocab_size"] == 5 and info["n_chars"] == 2 and info["min_count"] == 3
    assert info["n_distinct_chars_seen"] == 3


def test_build_vocab_threshold_is_inclusive_and_sorted_by_code_point():
    vocab, info = ctc.build_vocab(["zzzzz yyyy"], min_count=5)
    assert list(vocab) == ["[PAD]", "[UNK]", "|", "z"] and info["unk_chars"] == {"y": 4}
    vocab, _ = ctc.build_vocab(["ba ab"], min_count=1)
    assert list(vocab)[3:] == ["a", "b"]


def test_build_vocab_refuses_a_literal_word_delimiter_and_bad_threshold():
    with pytest.raises(ValueError):
        ctc.build_vocab(["a|b"])
    with pytest.raises(ValueError):
        ctc.build_vocab(["ab"], min_count=0)


def _processor(tmp_path, vocab):
    transformers.SeamlessM4TFeatureExtractor().save_pretrained(tmp_path)    # default config, built locally
    return ctc.build_processor(str(tmp_path), vocab)


def test_processor_tokenizer_matches_our_vocab(tmp_path):
    vocab, _ = ctc.build_vocab(["ab ba ا", "ab"], min_count=2)               # ا is rarer than 2 -> [UNK]
    p = _processor(tmp_path, vocab)
    assert p.tokenizer.get_vocab() == vocab and len(p.tokenizer) == len(vocab)   # no <s>, </s> behind the vocab
    assert (p.tokenizer.pad_token_id, p.tokenizer.unk_token_id) == (0, 1)
    ids = p.tokenizer(["ab ا"])["input_ids"][0]
    assert ids == [vocab["a"], vocab["b"], 2, 1]
    # what the decoder returns for these ids: [UNK] is dropped
    assert ctc.greedy_decode([[vocab["a"], 0, vocab["b"], 2, 1]], ctc.id_to_token_map(p)) == ["ab"]


# --------------------------------------------------------------------------- #
# Greedy decoding and padding
# --------------------------------------------------------------------------- #

def test_greedy_decode_collapses_repeats_then_drops_blanks():
    assert ctc.greedy_decode([[3, 3, 3, 4, 4]], ID_TO_TOKEN) == ["ab"]
    assert ctc.greedy_decode([[3, 3, 0, 3, 4]], ID_TO_TOKEN) == ["aab"]       # a blank between repeats keeps both
    assert ctc.greedy_decode([[0, 0, 3, 0, 0, 4, 0]], ID_TO_TOKEN) == ["ab"]


def test_greedy_decode_word_delimiter_unknown_and_padding():
    assert ctc.greedy_decode([[3, 2, 2, 4, 2]], ID_TO_TOKEN) == ["a b"]          # runs of "|" and a trailing one
    assert ctc.greedy_decode([[2, 3, 2, 0, 2, 4]], ID_TO_TOKEN) == ["a b"]       # leading "|"; blank between "|" repeats
    assert ctc.greedy_decode([[3, 1, 4]], ID_TO_TOKEN) == ["ab"]                  # [UNK] dropped
    assert ctc.greedy_decode([[5, 3, -100, -100], [4, -100, -100, -100]], ID_TO_TOKEN) == ["اa", "b"]
    assert ctc.greedy_decode(np.zeros((2, 3), dtype=int), ID_TO_TOKEN) == ["", ""]   # all blanks
    assert ctc.greedy_decode(np.zeros((1, 0), dtype=int), ID_TO_TOKEN) == [""]


def test_blank_out_padding_makes_frames_after_the_length_blank():
    logits = torch.zeros(2, 4, 6)
    logits[:, :, 3] = 5.0                                   # the model "says" token 3 everywhere
    out = ctc.blank_out_padding(logits, torch.tensor([4, 2]), blank_id=0)
    assert out.argmax(-1).tolist() == [[3, 3, 3, 3], [3, 3, 0, 0]]
    assert torch.equal(out[0], logits[0])                   # a full-length clip is untouched
    half = ctc.blank_out_padding(logits.half(), torch.tensor([1, 1]), 0)   # -1e4 must survive fp16
    assert half.argmax(-1).tolist() == [[3, 0, 0, 0]] * 2 and torch.isfinite(half).all()


def test_frame_estimates():
    assert ctc.estimate_output_frames(2.0) == 50 and ctc.estimate_output_frames(1.0) == 25
    assert ctc.min_ctc_frames([3, 3, 4]) == 4 and ctc.min_ctc_frames([]) == 0 and ctc.min_ctc_frames([3, 4, 3]) == 3


def test_frame_estimate_matches_the_model_and_the_feature_extractor():
    fe = transformers.SeamlessM4TFeatureExtractor()
    model = _tiny_model(vocab_size=6)
    rng = np.random.default_rng(0)
    for seconds in (0.7, 1.0, 2.0, 3.37, 5.0):
        feats = fe([rng.standard_normal(int(seconds * 16000)).astype(np.float32)], sampling_rate=16000,
                   return_tensors="pt", padding=True, return_attention_mask=True)
        real = int(ctc.output_lengths(model, feats["attention_mask"])[0])
        assert real == ctc.estimate_output_frames(seconds), seconds


# --------------------------------------------------------------------------- #
# Collator, tiny model, batched inference
# --------------------------------------------------------------------------- #

def _tiny_model(vocab_size: int):
    cfg = transformers.Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        feature_projection_input_dim=160, vocab_size=vocab_size, pad_token_id=0, add_adapter=True,
        output_hidden_size=32, conv_depthwise_kernel_size=5, layerdrop=0.0, ctc_loss_reduction="mean",
        ctc_zero_infinity=True, mask_time_prob=0.0)
    torch.manual_seed(0)
    return transformers.Wav2Vec2BertForCTC(cfg).eval()


class StubData:
    """The part of SegmentDataset that ctc.transcribe uses."""

    def __init__(self, durations, seed=0):
        rng = np.random.default_rng(seed)
        self.df = pd.DataFrame({"duration": durations})
        self.audio = [rng.standard_normal(int(d * 16000)).astype(np.float32) * 0.1 for d in durations]

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, i):
        return {"audio": self.audio[i], "text": "ab"}

    def subset(self, idx):
        out = StubData.__new__(StubData)
        out.df, out.audio = self.df.iloc[idx].reset_index(drop=True), [self.audio[i] for i in idx]
        return out


def test_collator_pads_features_with_a_mask_and_labels_with_minus_100(tmp_path):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    collator = ctc.CTCCollator(_processor(tmp_path, vocab))
    batch = collator([{"audio": np.zeros(32000, dtype=np.float32), "text": "  ab   ba "},
                      {"audio": np.zeros(16000, dtype=np.float32), "text": "b"}])
    assert batch["input_features"].shape == (2, 99, 160) and batch["attention_mask"].shape == (2, 99)
    assert batch["attention_mask"].sum(-1).tolist() == [99, 49]
    assert batch["labels"].tolist() == [[3, 4, 2, 4, 3], [4] + [IGNORE_INDEX] * 4]     # cleaned: "ab ba"
    assert batch["labels"].dtype == torch.long
    no_labels = ctc.CTCCollator(_processor(tmp_path, vocab), with_labels=False)([{"audio": np.zeros(1600, dtype=np.float32), "text": "x"}])
    assert set(no_labels) == {"input_features", "attention_mask"}


def test_collator_labels_feed_the_ctc_loss(tmp_path):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    model = _tiny_model(len(vocab))
    batch = ctc.CTCCollator(_processor(tmp_path, vocab))(
        [{"audio": np.random.default_rng(1).standard_normal(32000).astype(np.float32), "text": "ab"},
         {"audio": np.random.default_rng(2).standard_normal(16000).astype(np.float32), "text": "b ab"}])
    out = model(**batch)
    assert torch.isfinite(out.loss) and out.logits.shape[:2] == (2, 50)


def test_transcribe_keeps_dataset_order_whatever_the_batching(tmp_path):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    processor = _processor(tmp_path, vocab)
    model = _tiny_model(len(vocab))
    data = StubData([1.0, 3.0, 0.8, 2.0, 1.5])
    by_one = ctc.transcribe(model, processor, data, batch_size=1, num_workers=0)
    batched = ctc.transcribe(model, processor, data, batch_size=3, num_workers=0)
    assert len(by_one) == len(data) and by_one == batched          # same text per item despite padding and re-sorting
    # the first dataset item decoded on its own is the first hypothesis
    solo = ctc.transcribe(model, processor, data.subset([0]), batch_size=1, num_workers=0)
    assert solo[0] == by_one[0]


def test_model_kwargs_turn_time_masking_on():
    # the hub config of facebook/w2v-bert-2.0 has apply_spec_augment=False, under which mask_time_prob does nothing
    recipe = {"ctc_loss_reduction": "mean", "ctc_zero_infinity": True, "layerdrop": 0.0, "mask_time_prob": 0.05,
              "attention_dropout": 0.0, "hidden_dropout": 0.0, "feat_proj_dropout": 0.0, "final_dropout": 0.1}
    kw = ctc.model_kwargs(recipe, vocab_size=77, pad_token_id=0)
    assert kw["apply_spec_augment"] is True and kw["mask_time_prob"] == 0.05 and kw["add_adapter"] is True
    assert transformers.Wav2Vec2BertConfig(**kw).apply_spec_augment is True

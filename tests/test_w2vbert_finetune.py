"""Tests for the pieces of scripts/w2vbert_finetune.py that need transformers installed but no download or GPU."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src import ctc  # noqa: E402
from transformers.trainer_pt_utils import LengthGroupedSampler  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("w2vbert_finetune", REPO / "scripts" / "w2vbert_finetune.py")
ft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ft)

ID_TO_TOKEN = {0: "[PAD]", 1: "[UNK]", 2: "|", 3: "a", 4: "b", 5: "c"}


def test_recipe_is_the_agreed_one():
    r = ft.RECIPE
    assert (r["learning_rate"], r["warmup_steps"], r["weight_decay"], r["max_steps"]) == (5e-5, 500, 0.0, 5000)
    assert r["per_device_train_batch_size"] * 2 * r["gradient_accumulation_steps"] == 32     # on 2 GPUs
    assert (r["per_device_train_batch_size"], r["per_device_eval_batch_size"], r["group_by_length"]) == (4, 8, True)
    assert (r["eval_steps"], r["save_steps"], r["save_total_limit"], r["min_char_count"]) == (500, 500, 2, 5)
    assert (r["layerdrop"], r["mask_time_prob"], r["attention_dropout"], r["hidden_dropout"],
            r["feat_proj_dropout"], r["ctc_loss_reduction"]) == (0.0, 0.05, 0.0, 0.0, 0.0, "mean")
    assert ft.BEST_METRIC == ("wer_norm", False)


def test_train_set_must_match_the_whisper_asr_run():
    same = {"n_before": 15702, "n_over_duration": 4, "n_over_label_len": 0, "n_dropped": 4, "n_kept": 15698}
    ft.check_train_set(same)                                      # no error
    with pytest.raises(SystemExit):
        ft.check_train_set({**same, "n_over_duration": 5, "n_kept": 15697})
    with pytest.raises(SystemExit):
        ft.check_train_set({**same, "n_before": 15700})


def test_output_dir_with_checkpoints_is_refused_unless_overwrite(tmp_path):
    ft.prepare_output_dir(tmp_path, False, True)                                    # empty folder: fine
    ft.prepare_output_dir(tmp_path / "missing", False, True)
    (tmp_path / "checkpoint-500").mkdir()
    (tmp_path / "eval_predictions").mkdir()
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(SystemExit):
        ft.prepare_output_dir(tmp_path, False, True)
    ft.prepare_output_dir(tmp_path, True, False)                                    # not the main process: deletes nothing
    assert (tmp_path / "checkpoint-500").exists()
    ft.prepare_output_dir(tmp_path, True, True)
    assert not (tmp_path / "checkpoint-500").exists() and not (tmp_path / "eval_predictions").exists()
    assert (tmp_path / "config.json").exists()


class StubDev:
    df = pd.DataFrame({"audio_filename": ["t", "t"], "start": [0.0, 1.0], "end": [1.0, 2.0], "duration": [1.0, 1.0],
                       "text": ["a b", "c"]})

    def __len__(self):
        return 2


def _trainer(step=500, main=True):
    return SimpleNamespace(state=SimpleNamespace(global_step=step), is_world_process_zero=lambda: main)


def test_dev_evaluator_saves_predictions_and_returns_metrics(tmp_path):
    ev = ft.DevEvaluator(StubDev(), ID_TO_TOKEN, tmp_path)
    ev.trainer = _trainer()
    ids = np.array([[3, 3, 0, 2, 4, 4, -100], [4, 4, -100, -100, -100, -100, -100]])    # "a b" ok, "c" -> "b"
    out = ev(SimpleNamespace(predictions=ids))
    assert out["wer_norm"] == pytest.approx(100 * 1 / 3)
    assert {"cer_norm", "wer_raw", "cer_raw", "n_empty_hyp"} <= set(out)
    saved = pd.read_csv(tmp_path / "eval_predictions" / "step-500.csv", keep_default_na=False)
    assert saved["hyp"].tolist() == ["a b", "b"] and saved["ref"].tolist() == ["a b", "c"]
    assert list(saved.columns) == ["audio_filename", "start", "end", "duration", "ref", "hyp"]


def test_dev_evaluator_writes_nothing_on_other_processes_but_still_scores(tmp_path):
    ev = ft.DevEvaluator(StubDev(), ID_TO_TOKEN, tmp_path)
    ev.trainer = _trainer(main=False)
    out = ev(SimpleNamespace(predictions=np.array([[3, 2, 4], [5, 5, 5]])))
    assert "wer_norm" in out and not (tmp_path / "eval_predictions").exists()


def test_dev_evaluator_rejects_wrong_number_of_predictions(tmp_path):
    ev = ft.DevEvaluator(StubDev(), ID_TO_TOKEN, tmp_path)
    ev.trainer = _trainer()
    with pytest.raises(RuntimeError):
        ev(SimpleNamespace(predictions=np.array([[3, 4]])))


def test_argmax_logits_keeps_only_ids():
    logits = torch.zeros(2, 5, 4)
    logits[:, :, 2] = 1
    assert ft.argmax_logits(logits, None).shape == (2, 5) and (ft.argmax_logits(logits, None) == 2).all()


def test_step_timer_is_the_whisper_one():
    timer = ft.reuse_step_timer()()
    timer.on_step_end(None, None, None)
    assert timer.durations == []


# --------------------------------------------------------------------------- #
# The Trainer's evaluation path, with a tiny random model: predictions come back in dev order and match the
# inference path (ctc.transcribe) item by item, whatever the batch size
# --------------------------------------------------------------------------- #

class TinyDev:
    """Eval dataset with the columns DevEvaluator needs, audio of different lengths, and __getitem__ for the collator."""

    def __init__(self, durations):
        rng = np.random.default_rng(3)
        n = len(durations)
        self.df = pd.DataFrame({"audio_filename": [f"talk{i % 3}" for i in range(n)], "start": np.arange(n, dtype=float),
                                "end": np.arange(n, dtype=float) + 1, "duration": durations, "text": ["ab ba"] * n})
        self.audio = [rng.standard_normal(int(d * 16000)).astype(np.float32) * 0.1 for d in durations]

    def __len__(self):
        return len(self.audio)

    def __getitem__(self, i):
        return {"audio": self.audio[i], "text": "ab ba"}

    def subset(self, idx):
        out = TinyDev.__new__(TinyDev)
        out.df, out.audio = self.df.iloc[idx].reset_index(drop=True), [self.audio[i] for i in idx]
        return out


def _tiny_model(vocab_size):
    cfg = transformers.Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        feature_projection_input_dim=160, vocab_size=vocab_size, pad_token_id=0, add_adapter=True,
        output_hidden_size=32, conv_depthwise_kernel_size=5, layerdrop=0.0, ctc_loss_reduction="mean",
        ctc_zero_infinity=True, mask_time_prob=0.0)
    torch.manual_seed(0)
    return ctc.mean_loss_for_trainer(transformers.Wav2Vec2BertForCTC(cfg))


def _evaluate_with_trainer(tmp_path, dev, eval_batch_size):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    transformers.SeamlessM4TFeatureExtractor().save_pretrained(tmp_path / "fe")
    processor = ctc.build_processor(str(tmp_path / "fe"), vocab)
    model = _tiny_model(len(vocab))
    out = tmp_path / "run"
    evaluator = ft.DevEvaluator(dev, ctc.id_to_token_map(processor), out)
    args = transformers.TrainingArguments(output_dir=str(out), per_device_eval_batch_size=eval_batch_size, use_cpu=True,
                                          report_to="none", remove_unused_columns=False)
    trainer = ft.CTCTrainer(model=model, args=args, eval_dataset=dev, data_collator=ctc.CTCCollator(processor),
                            processing_class=processor, compute_metrics=evaluator,
                            preprocess_logits_for_metrics=ft.argmax_logits)
    evaluator.trainer = trainer
    metrics = trainer.evaluate()
    assert "eval_wer_norm" in metrics and "eval_loss" in metrics
    saved = pd.read_csv(out / "eval_predictions" / "step-0.csv", keep_default_na=False)
    assert saved["start"].tolist() == dev.df["start"].tolist() and len(saved) == len(dev)
    return saved["hyp"].tolist(), model.eval(), processor


def test_trainer_evaluation_keeps_dev_order(tmp_path):
    # batch size 1: no padding at all, so the Trainer path and the inference path must agree item by item
    dev = TinyDev([1.0, 3.0, 0.8, 2.0, 1.5, 2.5, 0.9])             # not sorted: an order bug would show
    hyps, model, processor = _evaluate_with_trainer(tmp_path, dev, eval_batch_size=1)
    assert hyps == ctc.transcribe(model, processor, dev, batch_size=1, num_workers=0)
    assert len(set(hyps)) > 1                                       # items really differ, so the check means something


def test_trainer_evaluation_equals_unsorted_inference_on_unsorted_dev(tmp_path):
    dev = TinyDev([1.0, 3.0, 0.8, 2.0, 1.5, 2.5, 0.9])             # padded batches of 3, dev order
    hyps, model, processor = _evaluate_with_trainer(tmp_path, dev, eval_batch_size=3)
    assert hyps == ctc.transcribe(model, processor, dev, batch_size=3, num_workers=0, sort_by_length=False)


@pytest.mark.parametrize("eval_batch_size", [3, 8])
def test_trainer_evaluation_matches_inference_with_padded_batches(tmp_path, eval_batch_size):
    # dev sorted longest first, so ctc.transcribe forms the same batches as the Trainer and padding is identical
    dev = TinyDev([3.0, 2.5, 2.0, 1.5, 1.0, 0.9, 0.8])
    hyps, model, processor = _evaluate_with_trainer(tmp_path, dev, eval_batch_size)
    assert hyps == ctc.transcribe(model, processor, dev, batch_size=eval_batch_size, num_workers=0)


def test_trainer_treats_the_ctc_loss_as_a_plain_mean(tmp_path):
    # Without ctc.mean_loss_for_trainer the Trainer would think Wav2Vec2BertForCTC normalises its loss by
    # `num_items_in_batch` (it takes **kwargs) and would skip the gradient-accumulation division and multiply the loss
    # by the number of processes. Checked on the same tiny model with and without the flag.
    args = transformers.TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to="none")
    model = _tiny_model(8)
    assert model.accepts_loss_kwargs is False
    assert transformers.Trainer(model=model, args=args).model_accepts_loss_kwargs is False
    del model.accepts_loss_kwargs
    assert transformers.Trainer(model=model, args=args).model_accepts_loss_kwargs is True


# --------------------------------------------------------------------------- #
# Length-grouped training batches (added after Kaggle run 1 ran out of memory on a batch of long clips)
# --------------------------------------------------------------------------- #

def _train_order(tmp_path, lengths, seed, per_device=2, accum=2):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    dev = TinyDev([1.0] * len(lengths))
    args = transformers.TrainingArguments(output_dir=str(tmp_path / f"o{seed}"), per_device_train_batch_size=per_device,
                                          gradient_accumulation_steps=accum, use_cpu=True, report_to="none",
                                          remove_unused_columns=False)
    trainer = ft.CTCTrainer(model=_tiny_model(len(vocab)), args=args, train_dataset=dev,
                            train_lengths=lengths, length_seed=seed)
    sampler = trainer._get_train_sampler()
    assert isinstance(sampler, LengthGroupedSampler)
    return list(sampler), list(sampler)   # two epochs


def test_train_batches_are_grouped_by_length_longest_first_and_seeded(tmp_path):
    rng = np.random.default_rng(0)
    lengths = rng.uniform(1, 30, size=200).round(2).tolist()
    epoch1, epoch2 = _train_order(tmp_path, lengths, seed=42)
    assert sorted(epoch1) == list(range(200)) and sorted(epoch2) == list(range(200))   # every item once per epoch
    assert lengths[epoch1[0]] == max(lengths)                                           # memory peak at step 1
    assert epoch1 != epoch2                                                             # reshuffled each epoch
    same1, same2 = _train_order(tmp_path, lengths, seed=42)                             # what the other GPU draws
    assert (same1, same2) == (epoch1, epoch2)
    # padding: within the sampler's groups of 4 (per-device 2 x accumulation 2), durations are close
    spread = np.mean([np.ptp([lengths[i] for i in epoch1[k:k + 4]]) for k in range(0, 200, 4)])
    assert spread < 3.0


def test_without_lengths_the_trainer_keeps_its_default_sampler(tmp_path):
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    args = transformers.TrainingArguments(output_dir=str(tmp_path / "o"), use_cpu=True, report_to="none",
                                          remove_unused_columns=False)
    trainer = ft.CTCTrainer(model=_tiny_model(len(vocab)), args=args, train_dataset=TinyDev([1.0, 2.0]))
    assert not isinstance(trainer._get_train_sampler(), LengthGroupedSampler)

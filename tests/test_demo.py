"""Tests for src.demo. The end-to-end tests use tiny RANDOM models: they check the code path, not the quality."""

import wave

import numpy as np
import pytest

from src import demo


def write_wav(path, seconds=1.0, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    samples = (0.2 * np.sin(2 * np.pi * 220 * t) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return samples


# --------------------------------------------------------------------------- #
# Audio and error messages (no torch)
# --------------------------------------------------------------------------- #

def test_load_audio_reads_a_16khz_wav(tmp_path):
    samples = write_wav(tmp_path / "a.wav")
    assert np.array_equal(demo.load_audio(tmp_path / "a.wav"), samples.astype(np.float32) / 32768)


def test_one_clip_dataset_gives_back_the_same_audio(tmp_path):
    write_wav(tmp_path / "a.wav", 0.5)
    audio = demo.load_audio(tmp_path / "a.wav")
    ds = demo.one_clip_dataset(audio)
    assert len(ds) == 1 and np.array_equal(ds[0]["audio"], audio)
    assert ds.subset([0]).df["duration"].tolist() == [0.5]


def test_load_audio_refuses_missing_long_and_unreadable_files(tmp_path):
    with pytest.raises(demo.DemoUnavailable, match="introuvable"):
        demo.load_audio(tmp_path / "none.wav")
    write_wav(tmp_path / "long.wav", 31)
    with pytest.raises(demo.DemoUnavailable, match="30 s"):
        demo.load_audio(tmp_path / "long.wav")
    (tmp_path / "bad.wav").write_bytes(b"not audio")      # ffmpeg missing, or ffmpeg fails: both are explained
    with pytest.raises(demo.DemoUnavailable, match="ffmpeg"):
        demo.load_audio(tmp_path / "bad.wav")


def test_other_formats_say_that_ffmpeg_is_needed(tmp_path, monkeypatch):
    def no_ffmpeg(*args, **kwargs):
        raise FileNotFoundError

    write_wav(tmp_path / "8k.wav", rate=8000)
    monkeypatch.setattr(demo.subprocess, "run", no_ffmpeg)
    with pytest.raises(demo.DemoUnavailable, match="installer ffmpeg"):
        demo.load_audio(tmp_path / "8k.wav")


def test_missing_weights_are_all_listed(tmp_path):
    with pytest.raises(demo.DemoUnavailable) as e:
        demo.check_ready(tmp_path / "asr", tmp_path / "mt")
    assert "w2v-BERT" in str(e.value) and "NLLB" in str(e.value)
    with pytest.raises(demo.DemoUnavailable) as e:
        demo.check_ready(tmp_path / "asr", None)
    assert "NLLB" not in str(e.value)


def test_show_explains_instead_of_failing(tmp_path, capsys):
    pytest.importorskip("IPython")
    demo.show(tmp_path / "a.wav", tmp_path / "asr", tmp_path / "mt")
    assert "Il manque" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
# The whole path, with tiny random models saved to disk like the real ones
# --------------------------------------------------------------------------- #

@pytest.fixture
def tiny_models(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    from src import ctc

    torch.manual_seed(0)
    vocab, _ = ctc.build_vocab(["ab ba"], min_count=1)
    transformers.SeamlessM4TFeatureExtractor().save_pretrained(tmp_path / "fe")
    asr = tmp_path / "asr"
    ctc.build_processor(str(tmp_path / "fe"), vocab).save_pretrained(asr)
    transformers.Wav2Vec2BertForCTC(transformers.Wav2Vec2BertConfig(
        hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
        feature_projection_input_dim=160, vocab_size=len(vocab), pad_token_id=0, add_adapter=True,
        output_hidden_size=32, conv_depthwise_kernel_size=5)).save_pretrained(asr)

    mt = tmp_path / "mt"
    words = ["<s>", "<pad>", "</s>", "<unk>", "aeb_Arab", "eng_Latn", "a", "b"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(single="aeb_Arab $A </s>",
                                                       special_tokens=[("aeb_Arab", 4), ("</s>", 2)])
    transformers.PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", pad_token="<pad>", eos_token="</s>",
                                         unk_token="<unk>").save_pretrained(mt)
    transformers.M2M100ForConditionalGeneration(transformers.M2M100Config(
        vocab_size=len(words), d_model=16, encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
        decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32, max_position_embeddings=512,
        decoder_start_token_id=2)).save_pretrained(mt)
    return asr, mt


def test_audio_to_transcription_to_translation(tiny_models, tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav")
    asr, mt = tiny_models
    # random models may recognize nothing, and then the translation is skipped: fix the transcription's presence
    real = demo.transcribe_clip
    seen = []
    monkeypatch.setattr(demo, "transcribe_clip", lambda audio, d: seen.append(real(audio, d)) or "a b")
    result = demo.run(tmp_path / "a.wav", asr, mt)
    assert result["duration_s"] == 1.0 and result["transcription"] == "a b" and isinstance(result["translation"], str)
    assert isinstance(seen[0], str)                               # the real CTC path ran


def test_transcription_only_and_nothing_recognized(tiny_models, tmp_path, monkeypatch):
    write_wav(tmp_path / "a.wav")
    asr, mt = tiny_models
    assert set(demo.run(tmp_path / "a.wav", asr, None)) == {"duration_s", "transcription"}
    monkeypatch.setattr(demo, "transcribe_clip", lambda audio, d: "")
    assert demo.run(tmp_path / "a.wav", asr, mt)["translation"] == ""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import Wav2Vec2Config

from voishy_scoring.methods import get_method, phoneme
from voishy_scoring.methods.phoneme import Models, Phoneme, load_network, read_audio
from voishy_scoring.phoneme.lexicon import IPA, UnknownWord
from voishy_scoring.phoneme.network import RatingNetwork

CONFIG = Wav2Vec2Config(
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=64,
    conv_dim=[16] * 7,
    num_conv_pos_embedding_groups=4,
)
VOCAB = {"<pad>": 0} | {symbol: i for i, symbol in enumerate(IPA, 1)}
SHE_SEA = [VOCAB[s] for s in ("ʃ", "iː", "s", "iː")]


def listen(audio):
    """Hears "she sea" in a loud recording and nothing clear in a silent one."""
    frames = (len(audio) - 400) // 320 + 1
    logits = torch.zeros(frames, len(VOCAB))
    if audio.abs().max() > 0.01:
        for i in range(frames):
            logits[i, SHE_SEA[i * 4 // frames]] = 12.0
    return logits


@pytest.fixture
def scorer():
    torch.manual_seed(0)
    network = RatingNetwork(CONFIG, len(IPA)).eval()
    return Phoneme(models=Models(listen, network, VOCAB, flag_at=4.0, refuse_below=-3.0))


@pytest.fixture
def record(tmp_path):
    def write(seconds=1.0, rate=16000, channels=1, loudness=0.3):
        t = np.arange(int(seconds * rate)) / rate
        tone = loudness * np.sin(2 * np.pi * 220 * t)
        path = tmp_path / f"{seconds}-{rate}-{channels}-{loudness}.wav"
        sf.write(path, np.column_stack([tone] * channels), rate)
        return path

    return write


def test_one_score_per_sound_word_and_recording(scorer, record):
    got = scorer.score(record(), "She, sea!")
    assert [len(word) for word in got.phones] == [2, 2]
    assert len(got.words) == 2
    values = [got.total, *got.words, *(p for word in got.phones for p in word)]
    assert all(isinstance(v, float) and 0 <= v <= 10 for v in values)


def test_the_flag_threshold_becomes_six(scorer, record):
    scorer.models.rate = lambda *a: (torch.zeros(4), torch.tensor([0.4, 0.2]), torch.tensor(0.4))
    got = scorer.score(record(), "she sea")
    assert got.words == pytest.approx([6.0, 3.0], abs=1e-5)
    assert got.total == pytest.approx(4.0, abs=1e-5)  # only word scores are stretched


@pytest.mark.parametrize(
    ("audio", "text"),
    [
        ({"loudness": 0.0}, "she sea"),
        ({"seconds": 0.0}, "she sea"),
        ({"seconds": 0.02}, "she sea"),
        ({"seconds": 0.05}, "she sea"),
        ({}, "big dog"),
    ],
)
def test_silent_short_or_wrong_audio_is_refused(scorer, record, audio, text):
    got = scorer.score(record(**audio), text)
    assert got.refused and got.total is None


def test_an_unknown_word_is_an_error_with_its_name(scorer, record):
    with pytest.raises(UnknownWord, match="blorpt"):
        scorer.score(record(), "she blorpt")


def test_any_recording_becomes_16_khz_mono(record):
    plain = read_audio(record())
    other = read_audio(record(rate=44100, channels=2))
    assert len(other) == pytest.approx(len(plain), abs=2)
    middle = slice(1000, 15000)
    assert other[middle] == pytest.approx(plain[middle], abs=0.02)


def test_weights_file_brings_its_own_thresholds(tmp_path):
    network = RatingNetwork(CONFIG, len(IPA)).half()
    path = tmp_path / "m.safetensors"
    about = {"flag_at": "4.5", "refuse_below": "-5.5", "sounds": json.dumps(IPA)}
    save_file(network.state_dict(), path, about)
    loaded, flag_at, refuse_below = load_network(path, CONFIG)
    assert (flag_at, refuse_below) == (4.5, -5.5)
    assert next(loaded.parameters()).dtype == torch.float32 and not loaded.training


def test_weights_can_stay_half_and_nothing_is_left_empty(tmp_path):
    network = RatingNetwork(CONFIG, len(IPA)).half()
    path = tmp_path / "m.safetensors"
    about = {"flag_at": "4.5", "refuse_below": "-5.5", "sounds": json.dumps(IPA)}
    save_file(network.state_dict(), path, about)
    loaded, *_ = load_network(path, CONFIG, torch.float16)
    tensors = [*loaded.parameters(), *loaded.buffers()]
    assert {t.dtype for t in tensors} == {torch.float16} and not any(t.is_meta for t in tensors)


def test_weights_for_another_sound_list_are_rejected(tmp_path):
    path = tmp_path / "m.safetensors"
    about = {"flag_at": "4.5", "refuse_below": "-5.5", "sounds": json.dumps(IPA[:-1])}
    save_file({"x": torch.zeros(1)}, path, about)
    with pytest.raises(ValueError, match="sounds"):
        load_network(path, CONFIG)


def test_the_exam_uses_the_datasets_pronunciations():
    word = SimpleNamespace(phones=["S", "IY2"])
    method = get_method("phoneme", [SimpleNamespace(text="SEA", words=[word])])
    assert method.lexicon.sounds("SEA") == [["S", "IY2"]]


@pytest.mark.parametrize("own", [True, False])
def test_the_published_weights_are_used_unless_you_name_your_own(monkeypatch, tmp_path, own):
    asked = []
    monkeypatch.setattr(phoneme, "fetch", lambda *a: asked.append(a) or Path("published"))
    monkeypatch.setattr(phoneme, "load_models", lambda path, device: path)
    monkeypatch.setenv("VOISHY_WEIGHTS", "mine" if own else "")
    assert Phoneme(device="cpu").models == Path("mine" if own else "published")
    assert asked == ([] if own else [(phoneme.WEIGHTS_URL, phoneme.WEIGHTS_SHA256, phoneme.CACHE)])


def test_the_weights_come_from_a_named_beta_release():
    assert "/releases/download/model-v0.1.0-beta/" in phoneme.WEIGHTS_URL
    assert len(phoneme.WEIGHTS_SHA256) == 64


def test_a_rater_for_the_phone_is_named_as_such(tmp_path, monkeypatch):
    network = RatingNetwork(CONFIG, len(IPA))
    network.encoder = torch.nn.Identity()
    path = tmp_path / "m.safetensors"
    about = {"flag_at": "4.5", "refuse_below": "-5.5", "sounds": json.dumps(IPA)}
    save_file(network.state_dict(), path, about)
    monkeypatch.setattr(phoneme, "Wav2Vec2ForCTC", MagicMock())
    phoneme.Wav2Vec2ForCTC.from_pretrained().eval().config = CONFIG
    with pytest.raises(ValueError, match="for the phone"):
        phoneme.load_models(path, "cuda")


def test_the_vocabulary_is_read_as_utf_8(tmp_path, monkeypatch):
    """Windows reads files in another encoding by default. Elsewhere this cannot fail."""
    vocab = tmp_path / "vocab.json"
    vocab.write_text('{"ɪ": 1}', encoding="utf-8")
    monkeypatch.setattr(phoneme, "hf_hub_download", lambda *a, **k: str(vocab))
    monkeypatch.setattr(phoneme, "Wav2Vec2ForCTC", MagicMock())
    monkeypatch.setattr(phoneme, "load_network", lambda *a: (MagicMock(), 6.0, 1.0))
    assert phoneme.load_models(tmp_path, "cuda").vocabulary == {"ɪ": 1}

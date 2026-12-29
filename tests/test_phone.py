import json

import numpy as np
import pytest
import soundfile as sf
import torch
from safetensors.torch import save_file
from torch import nn
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC
from transformers.modeling_outputs import BaseModelOutput

from voishy_scoring import phone
from voishy_scoring.methods.phoneme import Models, Phoneme
from voishy_scoring.phoneme.lexicon import IPA, Lexicon, to_ipa
from voishy_scoring.phoneme.network import RatingNetwork

VOCAB = {"<pad>": 0} | {symbol: i for i, symbol in enumerate(IPA, 1)}
CONFIG = Wav2Vec2Config(
    vocab_size=len(VOCAB),
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    intermediate_size=64,
    conv_dim=[16] * 7,
    num_conv_pos_embedding_groups=4,
    # As in the real base model.
    do_stable_layer_norm=True,
    feat_extract_norm="layer",
    attn_implementation="eager",
)


class Heard(nn.Module):
    """Stands in for the encoder: gives back frames that were made before."""

    frames: torch.Tensor

    def forward(self, audio):
        return BaseModelOutput(last_hidden_state=self.frames[None])


@pytest.fixture(scope="module")
def networks():
    torch.manual_seed(0)
    rating = RatingNetwork(CONFIG, len(IPA)).eval()
    rating.encoder = Heard()
    return Wav2Vec2ForCTC(CONFIG).eval(), rating


@pytest.fixture(scope="module")
def make(networks, tmp_path_factory):
    base, rating = networks

    def run():
        folder = tmp_path_factory.mktemp("phone")
        about = {"flag_at": "4.5", "refuse_below": "-3.74", "sounds": json.dumps(IPA)}
        save_file(rating.state_dict(), folder / "rater.safetensors", about)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(phone, "load_base", lambda: (base, VOCAB))
            phone.export(folder / "rater.safetensors", folder / "out")
        return folder / "out"

    return run


@pytest.fixture(scope="module")
def exported(make):
    return make()


@pytest.mark.parametrize("lengths", [[1], [2, 3, 4], [5] * 30])
def test_rating_equals_the_original(networks, exported, lengths):
    _, rating = networks
    n = sum(lengths)
    rating.encoder.frames = torch.randn(n, 32)
    sounds, doubt = torch.randint(0, len(IPA), (n,)), torch.randn(n, 3)
    spans = [(i, i + 1) for i in range(n)]
    with torch.inference_mode():
        want = rating(torch.zeros(1), spans, sounds, doubt, lengths)
    got = phone.session(exported / phone.RATE).run(
        None,
        {
            "heard": rating.encoder.frames.numpy(),
            "sounds": sounds.numpy(),
            "doubt": doubt.numpy(),
            "words": phone.word_mask(lengths),
        },
    )
    for mine, original in zip(got, want, strict=True):
        assert mine == pytest.approx(original.numpy(), abs=1e-5)


def test_words_file_equals_the_lexicon(exported):
    lines = (exported / phone.WORDS).read_text(encoding="utf-8").splitlines()
    entries = {word: sounds for word, *sounds in map(str.split, lines)}
    assert len(lines) == len(entries) == 126_052
    assert list(entries) == sorted(entries)
    lexicon = Lexicon()
    for word in [w for w in entries if w.isalpha()][::600]:
        assert entries[word] == lexicon.sounds(word)[0]
    assert entries["weather"] == ["W", "EH1", "DH", "ER0"]


def test_every_sound_has_a_place(exported):
    about = json.loads((exported / phone.ABOUT).read_text(encoding="utf-8"))
    assert (about["flag_at"], about["refuse_below"]) == (4.5, -3.74)
    lines = (exported / phone.WORDS).read_text(encoding="utf-8").splitlines()
    for sound in {s for line in lines for s in line.split()[1:]}:
        place = about["sounds"].get(sound) or about["sounds"][sound.rstrip("012")]
        assert place == {"token": VOCAB[to_ipa(sound)], "index": IPA.index(to_ipa(sound))}


def test_phone_scores_like_phoneme(networks, exported, tmp_path):
    base, rating = networks
    phone.write_listening(base, exported / phone.LISTEN)  # 32-bit in place of 8-bit

    def listen(wave):
        rating.encoder.frames = base.wav2vec2(wave[None]).last_hidden_state[0]
        return base(wave[None]).logits[0]

    original = Phoneme(models=Models(listen, rating, VOCAB, flag_at=4.5, refuse_below=-3.74))
    on_phone = phone.Phone(exported)
    refused = set()
    for i, text in enumerate(["she sea", "I think the weather is nice", "a bad day", "so"]):
        t = np.arange(16000 * (i + 1)) / 16000
        wav = tmp_path / f"{i}.wav"
        sf.write(wav, 0.3 * np.sin(2 * np.pi * 150 * (i + 1) * t), 16000)
        want, got = original.score(wav, text), on_phone.score(wav, text)
        refused.add(want.refused)
        assert got.refused == want.refused
        if not want.refused:
            assert got.total == pytest.approx(want.total, abs=1e-3)
            assert got.words == pytest.approx(want.words, abs=1e-3)
    assert refused == {True, False}


def test_check_file_is_repeatable(make):
    first, second = ((make() / phone.CHECK).read_text(encoding="utf-8") for _ in range(2))
    assert first == second
    check = json.loads(first)
    assert check["text"] == "I think the weather is nice today"
    assert len(check["words"]) == 7 and 0 <= check["total"] <= 10
    spoken = [s for word in Lexicon().sounds(check["text"]) for s in word]
    assert "AH0" in spoken  # its own entry, not that of AH
    assert check["sounds"] == [[VOCAB[to_ipa(s)], IPA.index(to_ipa(s))] for s in spoken]
    assert -10 < check["doubt"] < -1  # not multiplied by 0.1
    cases = check["alignments"]
    assert len(cases) == 5
    assert any(a == b for c in cases for a, b in zip(c["targets"], c["targets"][1:], strict=False))
    assert [c["spans"] is None for c in cases].count(True) == 1

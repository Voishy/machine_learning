"""The scorer for a phone: one large 8-bit network that listens, a small one that rates.

python -m voishy_scoring.phone RATER OUT

writes every file the Android app needs. `RATER` is a trained rating network without an
encoder: it rates what the unchanged base model heard.

What an app must do between the two networks:

- Find a sound in `voishy-phone.json` by its exact name first (`AH0`), then without the digit.
  `token` is its column in `logits`, `index` its number for the rating network. Column 0 is blank.
- A span is its first frame and the frame after its last. `heard` is the mean over the span.
- Doubt per sound: mean log-probability, mean gap to the likeliest sound, seconds. The recording is
  unclear if the mean of the first is below `refuse_below`. After that, multiply by 0.1, 0.1 and 1.
- Ratings are 0 to 1. Multiply by 10, then stretch the words so that `flag_at` becomes 6.

`voishy-check.json` has expected results for these steps.
"""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import Tensor, nn
from transformers import Wav2Vec2ForCTC

from voishy_scoring.methods.phoneme import (
    BASE,
    BASE_REVISION,
    Models,
    Phoneme,
    load_network,
)
from voishy_scoring.methods.phoneme import RATE as SAMPLE_RATE
from voishy_scoring.phoneme.align import find_sounds
from voishy_scoring.phoneme.lexicon import _SYMBOLS, _WEAK, IPA, Sounds, to_ipa
from voishy_scoring.phoneme.network import RatingNetwork

VERSION = "0.2.0-beta"
LISTEN = "voishy-listen-int8.onnx"
RATE = "voishy-rate.onnx"
WORDS = "voishy-words.txt"
ABOUT = "voishy-phone.json"
CHECK = "voishy-check.json"
OPSET = 17
CHECK_TEXT = "I think the weather is nice today"


class _Listen(nn.Module):
    def __init__(self, base: Wav2Vec2ForCTC):
        super().__init__()
        self.base = base

    def forward(self, wave: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.base.wav2vec2(wave).last_hidden_state
        return self.base.lm_head(hidden)[0], hidden[0]


def _attend(layer: nn.TransformerEncoderLayer, x: Tensor) -> Tensor:
    attention = layer.self_attn
    size = attention.head_dim
    joined = x @ attention.in_proj_weight.T + attention.in_proj_bias
    query, key, value = (
        joined.reshape(-1, 3, attention.num_heads, size).permute(1, 2, 0, 3).unbind(0)
    )
    share = (query @ key.transpose(1, 2) / size**0.5).softmax(-1)
    return attention.out_proj((share @ value).transpose(0, 1).reshape(-1, attention.embed_dim))


class _Rate(nn.Module):
    """`RatingNetwork` for any number of sounds and words.

    The exporter would fix the number of sounds inside `nn.TransformerEncoder`, so its layers
    are written out here.
    """

    def __init__(self, network: RatingNetwork):
        super().__init__()
        self.network = network

    def forward(
        self, heard: Tensor, sounds: Tensor, doubt: Tensor, words: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        net = self.network
        each = net.join(torch.cat([heard, doubt, net.sound(sounds)], dim=1))
        for layer in net.context.layers:
            each = layer.norm1(each + _attend(layer, each))  # pyright: ignore
            each = layer.norm2(each + layer.linear2(layer.linear1(each).relu()))  # pyright: ignore
        mean = words @ each / words.sum(dim=1, keepdim=True)
        least = (each[None] + (1 - words[:, :, None]) * 1e9).amin(dim=1)
        return (
            net.sound_out(each).sigmoid().flatten(),
            net.word_out(torch.cat([mean, least], dim=1)).sigmoid().flatten(),
            net.total_out(each.mean(dim=0)).sigmoid().squeeze(),
        )


def _write(network: nn.Module, example: tuple[Tensor, ...], path: Path, names, axes) -> None:
    # `eval`: the exporter puts the mode of the outer module back on every part, with dropout.
    with torch.inference_mode():
        torch.onnx.export(
            network.eval(),
            example,
            str(path),
            dynamo=False,
            opset_version=OPSET,
            input_names=names[0],
            output_names=names[1],
            dynamic_axes=axes,
        )


def write_listening(base: Wav2Vec2ForCTC, path: Path) -> None:
    """The base model in 32 bits: symbol scores and what it heard, one row per 20 ms."""
    _write(
        _Listen(base),
        (torch.randn(1, 48000),),
        path,
        (["wave"], ["logits", "hidden"]),
        {"wave": {1: "n"}, "logits": {0: "t"}, "hidden": {0: "t"}},
    )


def _write_rating(network: RatingNetwork, heard_size: int, path: Path) -> None:
    lengths = [2, 3, 4]
    n = sum(lengths)
    example = (
        torch.randn(n, heard_size),
        torch.zeros(n, dtype=torch.int64),
        torch.randn(n, 3),
        torch.from_numpy(word_mask(lengths)),
    )
    _write(
        _Rate(network),
        example,
        path,
        (["heard", "sounds", "doubt", "words"], ["sound", "word", "total"]),
        {
            **{name: {0: "n"} for name in ("heard", "sounds", "doubt", "sound")},
            "words": {0: "w", 1: "n"},
            "word": {0: "w"},
        },
    )


def word_mask(lengths: list[int]) -> np.ndarray:
    """One row per word, 1 where a sound belongs to it."""
    return np.repeat(np.eye(len(lengths), dtype=np.float32), lengths, axis=1)


def session(path: Path) -> ort.InferenceSession:
    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


def _run(network: ort.InferenceSession, given: dict[str, np.ndarray]) -> list[np.ndarray]:
    return [np.asarray(answer) for answer in network.run(None, given)]


class Phone(Phoneme):
    """The rules of `Phoneme` with the exported networks, as the app runs them."""

    name = "phone"

    def __init__(self, folder: Path, known: dict[str, Sounds] | None = None):
        listening, rating = session(folder / LISTEN), session(folder / RATE)
        about = json.loads((folder / ABOUT).read_text(encoding="utf-8"))
        hidden = np.empty(0)

        def listen(wave: Tensor) -> Tensor:
            nonlocal hidden
            logits, hidden = _run(listening, {"wave": wave.numpy()[None]})
            return torch.from_numpy(logits)

        def rate(_, spans, sounds: Tensor, doubt: Tensor, lengths: list[int]):
            heard = np.stack([hidden[start:end].mean(axis=0) for start, end in spans])
            given = {
                "heard": heard,
                "sounds": sounds.numpy(),
                "doubt": doubt.numpy(),
                "words": word_mask(lengths),
            }
            sound, word, total = map(torch.from_numpy, _run(rating, given))
            return sound, word, total

        vocabulary = {to_ipa(name): place["token"] for name, place in about["sounds"].items()}
        models = Models(listen, rate, vocabulary, about["flag_at"], about["refuse_below"])
        super().__init__(known, device="cpu", models=models)


def _check_sound() -> np.ndarray:
    """Four seconds that anyone can make again, as 16-bit samples."""
    t = np.arange(4 * SAMPLE_RATE) / SAMPLE_RATE
    tones = sum(np.sin(2 * np.pi * pitch * t) for pitch in (220, 660, 1400))
    wave = 0.2 * tones * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return np.round(32767 * wave).astype(np.int16)


def _alignments() -> list[dict]:
    """Small tables of symbol scores with the places that `find_sounds` gives."""
    rng = np.random.default_rng(0)
    cases = []
    for frames, targets in (
        (12, [1, 2, 3]),
        (14, [4, 4, 2]),  # the same sound twice needs a blank between
        (5, [1, 3, 3, 2]),  # exactly enough frames
        (60, [5, 1, 2, 2, 4, 3, 1, 5]),
        (4, [1, 3, 3, 2]),  # one frame too few
    ):
        scores = torch.from_numpy(rng.normal(scale=3, size=(frames, 6)))
        table = scores.log_softmax(dim=1).numpy().round(5)
        found = find_sounds(table, targets)
        cases.append(
            {
                "log_probs": table.tolist(),
                "targets": targets,
                "spans": found and found.spans,
                "doubt": found and found.doubt.round(5).tolist(),
            }
        )
    return cases


def _check(folder: Path) -> dict:
    scorer = Phone(folder)
    scorer.models.refuse_below = -np.inf  # tones are not speech
    rate, given = scorer.models.rate, {}

    def keep(wave, spans, sounds: Tensor, doubt: Tensor, lengths: list[int]):
        given["sounds"] = [[scorer.models.vocabulary[IPA[i]], i] for i in sounds.tolist()]
        given["doubt"] = round(float(doubt[:, 0].mean()) * 10, 3)
        return rate(wave, spans, sounds, doubt, lengths)

    scorer.models.rate = keep
    with TemporaryDirectory() as made:
        wav = Path(made) / "tones.wav"
        sf.write(wav, _check_sound(), SAMPLE_RATE)
        got = scorer.score(wav, CHECK_TEXT)
    assert got.total is not None and got.words
    return {
        "sound": "round(32767 * 0.2 * (sin(2*pi*220*t) + sin(2*pi*660*t) + sin(2*pi*1400*t))"
        " * (0.5 + 0.5 * sin(2*pi*3*t))), 4 seconds at 16000 Hz, read as sample / 32768,"
        " scored without refusal",
        "text": CHECK_TEXT,
        **given,
        "total": round(got.total, 3),
        "words": [round(word, 3) for word in got.words],
        "alignments": _alignments(),
    }


def load_base() -> tuple[Wav2Vec2ForCTC, dict[str, int]]:
    base = Wav2Vec2ForCTC.from_pretrained(
        BASE, revision=BASE_REVISION, attn_implementation="eager", dtype=torch.float32
    )
    vocabulary = Path(hf_hub_download(BASE, "vocab.json", revision=BASE_REVISION))
    return base.eval(), json.loads(vocabulary.read_text(encoding="utf-8"))


def _write_text(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def export(rater: Path, out: Path) -> None:
    import cmudict

    out.mkdir(parents=True, exist_ok=True)
    base, vocabulary = load_base()
    network, flag_at, refuse_below = load_network(rater, base.config)
    _write_rating(network, base.config.hidden_size, out / RATE)
    with TemporaryDirectory(dir=out) as made:
        full = Path(made) / "full.onnx"
        write_listening(base, full)
        del base
        quantize_dynamic(
            full,
            out / LISTEN,
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
    first = sorted((word, sounds[0]) for word, sounds in cmudict.dict().items())
    _write_text(out / WORDS, "\n".join(" ".join([word, *sounds]) for word, sounds in first))
    about = {
        "version": VERSION,
        "flag_at": flag_at,
        "refuse_below": refuse_below,
        "sounds": {
            name: {"token": vocabulary[to_ipa(name)], "index": IPA.index(to_ipa(name))}
            for name in sorted({*_SYMBOLS, *_WEAK})
        },
    }
    _write_text(out / ABOUT, json.dumps(about, indent=1))
    _write_text(out / CHECK, json.dumps(_check(out)))


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))

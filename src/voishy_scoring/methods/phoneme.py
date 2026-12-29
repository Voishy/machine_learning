"""The phoneme method (beta): how well was each sound said?

An unchanged phoneme model finds every expected sound in the recording. A copy of it,
trained on expert ratings, then rates the sounds, the words and the whole recording.
"""

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from scipy.signal import resample_poly
from torch import Tensor, nn
from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

from voishy_scoring.methods.base import REFUSED, Scores
from voishy_scoring.phoneme.align import find_sounds
from voishy_scoring.phoneme.compact import keep_half
from voishy_scoring.phoneme.lexicon import IPA, Lexicon, Sounds, to_ipa
from voishy_scoring.phoneme.network import RatingNetwork
from voishy_scoring.phoneme.weights import fetch

RATE = 16000
# The phoneme model needs this many samples for its first frame.
SHORTEST = 400
FLAG_BELOW = 6.0
BASE = "facebook/wav2vec2-lv-60-espeak-cv-ft"
BASE_REVISION = "ae45363bf3413b374fecd9dc8bc1df0e24c3b7f4"
WEIGHTS_URL = (
    "https://github.com/Voishy/machine_learning/releases/download/"
    "model-v0.1.0-beta/voishy-beta.safetensors"
)
WEIGHTS_SHA256 = "76ce9ceb28380d66b55c655dfdf4f3103f23159a4bf83673633f860570e18fd1"
CACHE = Path.home() / ".cache" / "voishy"


@dataclass
class Models:
    listen: Callable[[Tensor], Tensor]  # audio to one row of symbol scores per frame
    rate: Callable[..., tuple[Tensor, Tensor, Tensor]]
    vocabulary: dict[str, int]
    flag_at: float
    refuse_below: float


def read_audio(path: Path) -> np.ndarray:
    """Any recording as 16 kHz mono."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if rate == RATE or not len(mono):
        return mono
    shared = gcd(rate, RATE)
    return resample_poly(mono, RATE // shared, rate // shared).astype(np.float32)


def load_network(
    path: Path, config: Wav2Vec2Config, dtype: torch.dtype = torch.float32
) -> tuple[RatingNetwork, float, float]:
    """The trained network with its flag and refusal thresholds."""
    with safe_open(path, framework="pt") as file:
        about = file.metadata() or {}
        if tuple(json.loads(about.get("sounds", "[]"))) != IPA:
            raise ValueError(f"{path.name} was trained for other sounds")
        state = {name: file.get_tensor(name).to(dtype) for name in file.keys()}  # noqa: SIM118
    # Built without memory, then given the weights: they never exist twice.
    with torch.device("meta"):
        network = RatingNetwork(config, len(IPA))
    if not any(name.startswith("encoder.") for name in state):
        network.encoder = nn.Identity()  # trained on what the base model heard
    network.load_state_dict(state, assign=True)
    return network.eval(), float(about["flag_at"]), float(about["refuse_below"])


def load_models(weights: Path, device: str) -> Models:
    def base_file(name: str) -> str:
        return hf_hub_download(BASE, name, revision=BASE_REVISION)

    # The released weights are 16-bit. On a CPU they stay so, which saves about 1.2 GB.
    dtype = torch.float16 if device == "cpu" else torch.float32
    base = Wav2Vec2ForCTC.from_pretrained(BASE, revision=BASE_REVISION, dtype=dtype).eval()
    network, flag_at, refuse_below = load_network(weights, base.config, dtype)
    if isinstance(network.encoder, nn.Identity):
        raise ValueError(f"{weights.name} has no encoder: it is a rater for the phone")  # noqa: TRY004
    if device == "cpu":
        keep_half(base)
        keep_half(network)
    base.to(device)  # pyright: ignore[reportArgumentType]
    return Models(
        listen=lambda audio: base(audio[None]).logits[0],
        rate=network.to(device),
        vocabulary=json.loads(Path(base_file("vocab.json")).read_text(encoding="utf-8")),
        flag_at=flag_at,
        refuse_below=refuse_below,
    )


class Phoneme:
    name = "phoneme"

    def __init__(
        self,
        known: dict[str, Sounds] | None = None,
        weights: Path | None = None,
        device: str | None = None,
        models: Models | None = None,
    ):
        self.lexicon = Lexicon(known)
        self.device = device or ("cuda" if models is None and torch.cuda.is_available() else "cpu")
        self._weights, self._models = weights, models

    @property
    def models(self) -> Models:
        if self._models is None:
            weights = self._weights or os.environ.get("VOISHY_WEIGHTS")
            path = Path(weights) if weights else fetch(WEIGHTS_URL, WEIGHTS_SHA256, CACHE)
            self._models = load_models(path, self.device)
        return self._models

    @torch.inference_mode()
    def score(self, wav: Path, text: str) -> Scores:
        words = self.lexicon.sounds(text)
        audio = read_audio(wav)
        if len(audio) < SHORTEST:
            return REFUSED
        models = self.models
        wave = torch.from_numpy((audio - audio.mean()) / np.sqrt(audio.var() + 1e-7))
        wave = wave.float().to(self.device)
        symbols = [to_ipa(sound) for word in words for sound in word]
        log_probs = models.listen(wave).float().log_softmax(dim=-1).cpu().numpy()
        found = find_sounds(log_probs, [models.vocabulary[s] for s in symbols])
        if found is None or found.doubt[:, 0].mean() < models.refuse_below:
            return REFUSED
        lengths = [len(word) for word in words]
        sounds, rated, total = models.rate(
            wave,
            found.spans,
            torch.tensor([IPA.index(s) for s in symbols], device=self.device),
            # Scaled as in training.
            torch.tensor(found.doubt * [0.1, 0.1, 1.0], dtype=torch.float32, device=self.device),
            lengths,
        )
        # Stretched so that the model's own flag threshold lands on the rubric's.
        flags = np.interp(rated.cpu().numpy() * 10, [0, models.flag_at, 10], [0, FLAG_BELOW, 10])
        return Scores(
            total=float(total) * 10,
            words=[float(w) for w in flags],
            phones=[(part * 10).tolist() for part in sounds.cpu().split(lengths)],
        )

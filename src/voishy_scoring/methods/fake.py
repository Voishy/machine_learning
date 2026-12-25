"""Fake methods that test the test itself."""

import hashlib
from pathlib import Path

import numpy as np

from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import REFUSED, Scores


class FakeOracle:
    """Returns the expert ratings; refuses anything it has no rating for."""

    name = "fake-oracle"

    def __init__(self, utts: list[Utterance]):
        self._known = {(u.wav, u.text): u for u in utts}

    def score(self, wav: Path, text: str) -> Scores:
        u = self._known.get((wav, text))
        if u is None:
            return REFUSED
        return Scores(
            total=u.expert_total,
            words=[w.expert_accuracy for w in u.words],
            phones=[list(w.expert_phone_accuracy) for w in u.words],
        )


class FakeRandom:
    """Uniform 0-10 scores, stable for the same file name and text."""

    name = "fake-random"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def score(self, wav: Path, text: str) -> Scores:
        key = hashlib.sha256(f"{self.seed}|{wav.name}|{text}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "big"))
        words = text.split()
        return Scores(
            total=float(rng.uniform(0, 10)),
            words=[float(rng.uniform(0, 10)) for _ in words],
            phones=[[float(rng.uniform(0, 10)) for _ in range(2)] for _ in words],
        )

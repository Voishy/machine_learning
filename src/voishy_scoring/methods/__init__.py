"""Method registry."""

from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import Scorer
from voishy_scoring.methods.fake import FakeOracle, FakeRandom
from voishy_scoring.methods.matching_2023 import Matching2023

METHODS = ("fake-oracle", "fake-random", "matching_2023", "phoneme")


def get_method(name: str, utts: list[Utterance] | None = None, seed: int = 0) -> Scorer:
    if name == "fake-oracle":
        return FakeOracle(utts or [])
    if name == "fake-random":
        return FakeRandom(seed)
    if name == "matching_2023":
        return Matching2023()
    if name == "phoneme":
        # Imported here: the other methods must run without PyTorch.
        from voishy_scoring.methods.phoneme import Phoneme

        return Phoneme({u.text: [w.phones for w in u.words] for u in utts or []})
    raise ValueError(f"unknown method: {name}")

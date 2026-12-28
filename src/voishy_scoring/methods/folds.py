"""Scores every speaker with a scorer that never trained on that speaker."""

from collections.abc import Sequence
from pathlib import Path

from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import Scorer, Scores


class FoldScorer:
    """`scorers[i]` was trained without the speakers of `folds[i]`."""

    name = "folds"

    def __init__(self, folds: list[list[Utterance]], scorers: Sequence[Scorer]):
        if len(folds) != len(scorers):
            raise ValueError(f"{len(folds)} folds, {len(scorers)} scorers")
        self._by_id = {u.id: s for fold, s in zip(folds, scorers, strict=True) for u in fold}

    def score(self, wav: Path, text: str) -> Scores:
        # The checks name their changed copies "<recording>-<change>.wav".
        return self._by_id[wav.stem.split("-")[0]].score(wav, text)

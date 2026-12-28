from pathlib import Path

import pytest

from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import Scores
from voishy_scoring.methods.folds import FoldScorer


class Always:
    name = "always"

    def __init__(self, total):
        self.total = total

    def score(self, wav, text):
        return Scores(total=self.total, words=None, phones=None)


def fold(speaker):
    return [Utterance(f"{speaker}00001", speaker, 30, Path("x.wav"), "X", 5.0, [])]


FOLDS = [fold("0001"), fold("0002"), fold("0003")]


def scorer():
    return FoldScorer(FOLDS, [Always(0.0), Always(1.0), Always(2.0)])


def test_each_recording_goes_to_the_scorer_of_its_fold():
    assert [scorer().score(Path(f"{f[0].id}.WAV"), "X").total for f in FOLDS] == [0.0, 1.0, 2.0]


def test_degraded_copies_go_to_the_same_fold():
    assert scorer().score(Path("tmp/000200001-worse.wav"), "X").total == 1.0
    assert scorer().score(Path("WAVE/000200001.WAV"), "X").total == 1.0


def test_unknown_recording_is_an_error():
    with pytest.raises(KeyError, match="999"):
        scorer().score(Path("999.wav"), "X")


def test_every_fold_needs_one_scorer():
    with pytest.raises(ValueError, match="3 folds, 2 scorers"):
        FoldScorer(FOLDS, [Always(0.0), Always(1.0)])

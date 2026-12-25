from pathlib import Path

import numpy as np

from voishy_scoring import dataset
from voishy_scoring.checks import run_checks
from voishy_scoring.methods.base import Scores
from voishy_scoring.methods.fake import FakeOracle, FakeRandom
from voishy_scoring.rubric import load_rubric

RUBRIC = load_rubric(Path(__file__).parent.parent / "rubric.json")


def results(scorer, utts, baseline=None):
    return {r.id: r for r in run_checks(scorer, utts, RUBRIC, baseline)}


def test_oracle_passes_1_to_3(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(FakeOracle(utts), utts)
    assert sorted(got) == list(range(1, 12))
    assert got[1].passed and got[2].passed and got[3].passed
    assert got[9].passed and got[11].passed


def test_random_fails_1_to_3(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(FakeRandom(seed=3), utts)
    assert not (got[1].passed and got[2].passed and got[3].passed)


class Constant:
    name = "constant"

    def score(self, wav, text):
        words = [5.0] * len(text.split())
        return Scores(total=5.0, words=words, phones=None)


def test_missing_level_not_measured(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Constant(), utts)
    assert got[3].value is None and not got[3].passed
    assert "not measured" in got[3].note


def test_constant_scores_not_measurable(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Constant(), utts)
    for i in (1, 2):
        assert not got[i].passed and "not measurable" in got[i].note


def test_check_4_without_baseline_not_measured(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(FakeOracle(utts), utts)
    assert got[4].value is None and not got[4].passed


def test_check_4_beats_weak_baseline(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert results(FakeOracle(utts), utts, Constant())[4].passed


class Jitter:
    name = "jitter"

    def __init__(self):
        self.rng = np.random.default_rng(0)

    def score(self, wav, text):
        return Scores(total=float(self.rng.uniform(0, 10)), words=None, phones=None)


def test_check_11_detects_nondeterminism(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert not results(Jitter(), utts)[11].passed


class Ears:
    """Flags any word that is not in the recording's real sentence."""

    name = "ears"

    def __init__(self, utts):
        self.truth = {u.wav: u.text.split() for u in utts}

    def score(self, wav, text):
        real = self.truth.get(wav)
        if real is None:
            return Scores(None, None, None, refused=True)
        words = [10.0 if w in real else 0.0 for w in text.split()]
        return Scores(total=sum(words) / len(words), words=words, phones=None)


def test_check_8_counts_planted_mistakes(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Ears(utts), utts)
    assert got[8].value == 1.0 and got[8].passed

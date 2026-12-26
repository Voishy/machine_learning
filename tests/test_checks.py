from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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
    assert sorted(got) == [*range(1, 12), 15, 16]
    assert got[1].passed and got[2].passed and got[3].passed
    assert got[9].passed and got[11].passed


def test_random_fails_1_to_3(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(FakeRandom(seed=3), utts)
    assert not got[1].passed and not got[2].passed and not got[3].passed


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


class Scripted:
    """Expert totals with chosen faults, to check each number by hand."""

    name = "scripted"

    def __init__(self, utts, total=lambda u, wav: u.expert_total, word=None, refuse=()):
        self.utts = utts
        self.total, self.word, self.refuse = total, word, refuse

    def score(self, wav, text):
        u = next((u for u in self.utts if wav.name.startswith(u.id)), self.utts[0])
        if u.id in self.refuse:
            return Scores(None, None, None, refused=True)
        words = None if self.word is None else [self.word] * len(text.split())
        return Scores(total=self.total(u, wav), words=words, phones=None)


def test_check_5_uses_adults_only(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    wrong_for_children = lambda u, wav: u.expert_total if u.age >= 18 else 10 - u.expert_total
    got = results(Scripted(utts, total=wrong_for_children), utts)
    assert got[5].value == pytest.approx(1.0)
    assert got[1].value < 0.9


def test_checks_6_and_7_when_every_word_is_flagged(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Scripted(utts, word=0.0), utts)
    assert got[6].value == 1.0 and not got[6].passed
    assert got[7].value == pytest.approx(7 / 21) and not got[7].passed


def test_check_10_measures_the_fall(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    flips = lambda u, wav: 10 - u.expert_total if "worse" in wav.name else u.expert_total
    got = results(Scripted(utts, total=flips), utts)
    assert got[10].value == pytest.approx(2.0) and not got[10].passed


def test_refusing_good_recordings_is_not_measured(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Scripted(utts, refuse={utts[0].id}), utts)
    assert got[1].value is None and "refused 1 of 6" in got[1].note


def test_check_15_counts_low_words_caught(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert results(Scripted(utts, word=0.0), utts)[15].value == 1.0
    missed = results(Scripted(utts, word=10.0), utts)[15]
    assert missed.value == 0.0 and not missed.passed
    # The fixture has 7 low words: four rated 4 and three rated 6. Only 4 is below 6.
    assert results(FakeOracle(utts), utts)[15].value == pytest.approx(4 / 7)


def test_check_15_without_low_words_not_measured(dataset_root):
    utts = [
        replace(u, words=[replace(w, expert_accuracy=10.0) for w in u.words])
        for u in dataset.load_split(dataset_root, "train")
    ]
    got = results(Scripted(utts, word=0.0), utts)[15]
    assert got.value is None and not got.passed and "not measured" in got.note


def test_check_16_catches_squeezed_scores(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    got = results(Scripted(utts, total=lambda u, wav: 9 + u.expert_total / 10), utts)
    assert got[1].passed
    assert got[16].value == pytest.approx(0.1) and not got[16].passed
    assert results(FakeOracle(utts), utts)[16].value == pytest.approx(1.0)


def test_check_16_same_expert_totals_not_measurable(dataset_root):
    utts = [replace(u, expert_total=5.0) for u in dataset.load_split(dataset_root, "train")]
    got = results(FakeRandom(), utts)[16]
    assert got.value is None and not got.passed and "not measurable" in got.note


def test_check_15_counts_refused_low_words_as_missed(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    # The first recording holds one of the 7 low words.
    got = results(Scripted(utts, word=0.0, refuse={utts[0].id}), utts)[15]
    assert got.value == pytest.approx(6 / 7)
    assert "1 in refused recordings" in got.note

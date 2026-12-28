from pathlib import Path

import pytest

from voishy_scoring.dataset import Utterance, Word
from voishy_scoring.methods.base import REFUSED, Scores
from voishy_scoring.pairs import PAIRS, planted_mistakes
from voishy_scoring.rubric import load_rubric

RUBRIC = load_rubric(Path(__file__).parent.parent / "rubric.json")
SOME = [("SEA", "SHE"), ("BIG", "PIG"), ("BAT", "BET"), ("SIT", "SEAT"), ("SHIP", "SHEEP")]


def says(text, n, rating=10.0):
    """n recordings of `text`. Nobody opens the files."""
    words = [Word(word, [], rating, []) for word in text.split()]
    return [
        Utterance(f"{text}-{i}", "0001", 30, Path(f"{text}-{i}.wav"), text, 10.0, words)
        for i in range(n)
    ]


class ByWord:
    """Gives each word the score that `rate(word, its place, what was really said)` returns."""

    name = "by-word"

    def __init__(self, rate):
        self.rate = rate
        self.seen = []

    def score(self, wav, text):
        self.seen.append(text)
        said = wav.stem.split("-")[0].split()
        words = [self.rate(word, said[i]) for i, word in enumerate(text.split())]
        return Scores(total=5.0, words=words, phones=None)


def listens():
    return ByWord(lambda word, said: 10.0 if word == said else 0.0)


def knows_the_words():
    second = {b for _, b in SOME}
    return ByWord(lambda word, said: 0.0 if word in second else 10.0)


def planted(scorer, first=5, second=5, rating=10.0, pairs=SOME):
    utts = [u for a, b in pairs for u in says(a, first, rating) + says(b, second, rating)]
    scores = [scorer.score(u.wav, u.text) for u in utts]
    return planted_mistakes(scorer, utts, scores, RUBRIC, pairs)


def test_each_word_is_in_one_pair():
    words = [word for pair in PAIRS for word in pair]
    assert len(PAIRS) >= 8
    assert len(words) == len(set(words)) == 2 * len(PAIRS)


def test_a_method_that_listens_gets_everything():
    assert planted(listens())[0] == 1.0


@pytest.mark.parametrize("score", [0.0, 10.0])
def test_flagging_everything_or_nothing_gets_zero(score):
    assert planted(ByWord(lambda word, said: score))[0] == 0.0


@pytest.mark.parametrize("first", [5, 50])
def test_knowing_only_the_words_gets_half(first):
    """Also when one direction has far more recordings."""
    assert planted(knows_the_words(), first=first)[0] == 0.5


def test_too_few_recordings_is_not_measured():
    value, note = planted(listens(), second=4)
    assert value is None and "not measured" in note


def test_too_few_pairs_is_not_measured():
    value, note = planted(listens(), pairs=SOME[:4])
    assert value is None and "only 4 pairs" in note


def test_words_rated_below_perfect_are_not_used():
    assert planted(listens(), rating=8.0)[0] is None


class RefusesChanged:
    name = "refuses-changed"

    def score(self, wav, text):
        same = wav.stem.split("-")[0] == text
        return Scores(total=9.0, words=[10.0], phones=None) if same else REFUSED


def test_refusing_the_changed_text_is_not_a_catch():
    assert planted(RefusesChanged())[0] == 0.0


class RefusesRight:
    name = "refuses-right"

    def score(self, wav, text):
        same = wav.stem.split("-")[0] == text
        return REFUSED if same else Scores(total=1.0, words=[0.0], phones=None)


def test_refusing_the_right_text_is_not_a_catch():
    assert planted(RefusesRight())[0] == 0.0


class TotalOnly:
    name = "total-only"

    def score(self, wav, text):
        return Scores(total=5.0, words=None, phones=None)


def test_no_word_scores_is_not_measured():
    value, note = planted(TotalOnly())
    assert value is None and "no word scores" in note


def test_both_words_in_one_recording_are_two_cases():
    scorer = listens()
    utts = [u for a, b in SOME for u in says(f"{a} {b}", 5)]
    scores = [scorer.score(u.wav, u.text) for u in utts]
    scorer.seen.clear()
    assert planted_mistakes(scorer, utts, scores, RUBRIC, SOME)[0] == 1.0
    assert set(scorer.seen) == {f"{word} {word}" for pair in SOME for word in pair}
    assert len(scorer.seen) == 50


def test_another_number_of_words_is_not_measured():
    class Joins(TotalOnly):
        def score(self, wav, text):
            return Scores(total=5.0, words=[5.0, 5.0], phones=None)

    value, note = planted(Joins())
    assert value is None and "no word scores" in note


def test_a_common_word_is_sampled_over_all_recordings():
    scorer = listens()
    utts = [u for a, b in SOME for u in says(a, 200) + says(b, 5)]
    heard = []
    scores = [scorer.score(u.wav, u.text) for u in utts]
    scorer.rate = lambda word, said: 0.0
    score = scorer.score
    scorer.score = lambda wav, text: (heard.append(wav.stem), score(wav, text))[1]
    assert planted_mistakes(scorer, utts, scores, RUBRIC, SOME)[0] == 1.0
    places = [int(name.split("-")[1]) for name in heard if name.startswith("SEA-")]
    assert len(places) == 50 and max(places) >= 190

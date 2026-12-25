import re
from pathlib import Path

import pytest

from voishy_scoring.methods.matching_2023 import PARAGRAPH_2023, Matching2023, match_2023


def test_word_order_ignored():
    assert match_2023("three two one", "one two three") == 10.0


def test_punctuation_counts_against():
    assert match_2023("Hello world", "Hello, world.") == 0.0


def test_case_sensitive():
    assert match_2023("hello", "Hello") == 0.0


def test_empty_transcript():
    assert match_2023("", "Hello world") == 0.0


def test_2023_paragraph_baseline():
    perfect = re.sub(r"[^a-z' ]", "", PARAGRAPH_2023.lower())
    assert match_2023(perfect, PARAGRAPH_2023) == pytest.approx(6.1, abs=0.1)


def test_matching_scorer_uses_transcriber():
    scorer = Matching2023(transcriber=lambda wav: "Hello there")
    scores = scorer.score(Path("x.wav"), "Hello there")
    assert scores.total == 10.0
    assert scores.words is None and scores.phones is None

import re
from pathlib import Path

import pytest

from voishy_scoring.methods.matching_2023 import (
    PARAGRAPH_2023,
    Matching2023,
    match_2023,
    sentence_case,
)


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


def test_sentence_case_of_capitals():
    assert sentence_case("TOM AND I THINK I'M LATE") == "Tom and I think I'm late"


def test_sentence_case_keeps_normal_text():
    assert sentence_case(PARAGRAPH_2023) == PARAGRAPH_2023
    assert sentence_case("") == ""


def test_scorer_reads_capitals_as_a_sentence():
    scorer = Matching2023(transcriber=lambda wav: "I live here")
    assert scorer.score(Path("x.wav"), "I LIVE HERE").total == 10.0

"""The interface every scoring method implements. All scores are 0-10."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Scores:
    total: float | None
    words: list[float] | None
    phones: list[list[float]] | None
    refused: bool = False


REFUSED = Scores(total=None, words=None, phones=None, refused=True)


class Scorer(Protocol):
    name: str

    def score(self, wav: Path, text: str) -> Scores: ...

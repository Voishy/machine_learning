"""Check 8: does the method hear the difference between two words that differ by one sound?"""

import json
from pathlib import Path

from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import Scorer, Scores
from voishy_scoring.rubric import Rubric

PAIRS: list[tuple[str, str]] = [
    (a, b) for a, b in json.loads((Path(__file__).parent / "minimal_pairs.json").read_text())
]
# Recordings needed of each word, and pairs needed for a result.
MIN_CASES = 5
MIN_PAIRS = 5
# Enough for a steady share. Common words appear hundreds of times and each costs a run.
MAX_CASES = 50


def planted_mistakes(
    scorer: Scorer,
    utts: list[Utterance],
    scores: list[Scores],
    rubric: Rubric,
    pairs: list[tuple[str, str]] = PAIRS,
) -> tuple[float | None, str]:
    """The method must accept the word that was said and flag its partner, both ways round.

    `scores` are the method's normal scores of `utts`.
    """
    said: dict[str, list[tuple[int, int]]] = {word: [] for pair in pairs for word in pair}
    for n, u in enumerate(utts):
        for i, word in enumerate(u.words):
            if word.text in said and word.expert_accuracy == rubric.perfect_rating:
                said[word.text].append((n, i))
    for word, places in said.items():
        step = -(-len(places) // MAX_CASES) or 1  # spread over all speakers
        said[word] = places[::step]
    measured = [(a, b) for a, b in pairs if min(len(said[a]), len(said[b])) >= MIN_CASES]
    if len(measured) < MIN_PAIRS:
        return None, f"not measured: only {len(measured)} pairs with enough recordings"
    if any(
        not s.refused and (s.words is None or len(s.words) != len(u.words))
        for s, u in zip(scores, utts, strict=True)
    ):
        return None, "not measured: no word scores"

    def heard(word: str, partner: str) -> int:
        """In how many recordings of `word` both answers are right."""
        right = 0
        for n, i in said[word]:
            normal = scores[n].words
            if normal is None or normal[i] < rubric.flag_below:
                continue
            words = utts[n].text.split()
            changed = " ".join(words[:i] + [partner] + words[i + 1 :])
            got = scorer.score(utts[n].wav, changed).words
            right += got is not None and len(got) == len(words) and got[i] < rubric.flag_below
        return right

    caught = cases = 0
    shares = []
    for a, b in measured:
        for word, partner in ((a, b), (b, a)):
            right = heard(word, partner)
            caught, cases = caught + right, cases + len(said[word])
            shares.append(right / len(said[word]))
    # Both directions weigh the same: a method that knows only the single word can win one of them.
    return sum(shares) / len(shares), (
        f"{caught} of {cases} cases, {len(measured)} pairs in both directions"
    )

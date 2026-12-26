"""Rubric checks 1-11, 15 and 16."""

import json
import operator
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from voishy_scoring import perturb
from voishy_scoring.dataset import Utterance
from voishy_scoring.methods.base import Scorer, Scores
from voishy_scoring.metrics import bootstrap_diff_ci, pearson, rate
from voishy_scoring.rubric import Rubric

PAIRS: dict[str, str] = json.loads((Path(__file__).parent / "minimal_pairs.json").read_text())
OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "==": operator.eq}
# A method may not look good by refusing hard recordings.
MAX_REFUSED = 0.05
REPEAT_ON = 20


@dataclass(frozen=True)
class CheckResult:
    id: int
    name: str
    value: float | None
    mark: float
    passed: bool
    blocking: bool
    note: str


Measure = tuple[float | None, str]


def _kept_totals(
    scores: list[Scores], utts: list[Utterance]
) -> tuple[list[float], list[float], str]:
    """Method and expert totals of the scored recordings, or a note why they cannot be used."""
    kept = [(s.total, u.expert_total) for s, u in zip(scores, utts, strict=True) if not s.refused]
    refused = len(utts) - len(kept)
    if utts and refused / len(utts) > MAX_REFUSED:
        return [], [], f"not measured: refused {refused} of {len(utts)} good recordings"
    if any(mine is None for mine, _ in kept):
        return [], [], "not measured: no recording score"
    return [float(m or 0) for m, _ in kept], [e for _, e in kept], ""


def _total(scores: list[Scores], utts: list[Utterance]) -> Measure:
    mine, expert, problem = _kept_totals(scores, utts)
    if problem:
        return None, problem
    value = pearson(mine, expert)
    return value, f"{len(mine)} recordings" if value is not None else "not measurable"


def _spread(scores: list[Scores], utts: list[Utterance]) -> Measure:
    """How widely the totals vary, next to how widely the experts' totals vary."""
    mine, expert, problem = _kept_totals(scores, utts)
    if problem:
        return None, problem
    if not expert or np.ptp(expert) == 0:
        return None, "not measurable"
    ours, theirs = float(np.std(mine)), float(np.std(expert))
    return ours / theirs, f"method {ours:.2f}, experts {theirs:.2f}"


def _words(scores: list[Scores], utts: list[Utterance]) -> list[tuple[float, float]] | None:
    """(method, expert) for every word, or None if the method has no word scores."""
    pairs = []
    for s, u in zip(scores, utts, strict=True):
        if s.refused:
            continue
        if s.words is None or len(s.words) != len(u.words):
            return None
        pairs += [(m, w.expert_accuracy) for m, w in zip(s.words, u.words, strict=True)]
    return pairs or None


def _phones(scores: list[Scores], utts: list[Utterance]) -> list[tuple[float, float]] | None:
    pairs = []
    for s, u in zip(scores, utts, strict=True):
        if s.refused:
            continue
        if s.phones is None or len(s.phones) != len(u.words):
            return None
        for mine, word in zip(s.phones, u.words, strict=True):
            if len(mine) != len(word.expert_phone_accuracy):
                return None
            pairs += list(zip(mine, word.expert_phone_accuracy, strict=True))
    return pairs or None


def _correlate(pairs: list[tuple[float, float]] | None, level: str) -> Measure:
    if pairs is None:
        return None, f"not measured: no {level} scores"
    value = pearson([m for m, _ in pairs], [e for _, e in pairs])
    return value, f"{len(pairs)} {level}s" if value is not None else "not measurable"


def _low_words_caught(
    words: list[tuple[float, float]], scores: list[Scores], utts: list[Utterance], rubric: Rubric
) -> Measure:
    """Refusing a recording must not hide its badly said words, so those count as missed."""
    worst = rubric.low_rating_at_most
    low = [mine for mine, expert in words if expert <= worst]
    hidden = sum(
        w.expert_accuracy <= worst
        for s, u in zip(scores, utts, strict=True)
        if s.refused
        for w in u.words
    )
    total = len(low) + hidden
    if not total:
        return None, "not measured: no low-rated words"
    caught = sum(mine < rubric.flag_below for mine in low)
    return rate(caught, total), f"{total} low-rated words, {hidden} in refused recordings"


def _better(scores: list[Scores], utts: list[Utterance], baseline: Scorer | None) -> Measure:
    if baseline is None:
        return None, "not measured: no baseline"
    old = [baseline.score(u.wav, u.text) for u in utts]
    rows = [
        (n.total, o.total, u.expert_total, u.speaker)
        for n, o, u in zip(scores, old, utts, strict=True)
        if n.total is not None and o.total is not None
    ]
    if not rows:
        return None, "not measured: no recording score"
    new, before, truth, speakers = zip(*rows, strict=True)
    try:
        low, high = bootstrap_diff_ci(new, before, truth, speakers)
    except ValueError as error:
        return None, f"not measurable: {error}"
    return low, f"95% range {low:.3f} to {high:.3f} against {baseline.name}"


def _planted(scorer: Scorer, utts: list[Utterance], rubric: Rubric) -> Measure:
    """Change one expected word by one sound; the method must flag that word."""
    caught = total = 0
    for u in utts:
        words = u.text.split()
        for i, word in enumerate(words):
            said_well = i < len(u.words) and u.words[i].expert_accuracy == rubric.perfect_rating
            if word in PAIRS and said_well:
                changed = " ".join(words[:i] + [PAIRS[word]] + words[i + 1 :])
                got = scorer.score(u.wav, changed)
                if got.words is None and not got.refused:
                    return None, "not measured: no word scores"
                total += 1
                caught += got.words is not None and got.words[i] < rubric.flag_below
                break
    return rate(caught, total), f"{caught} of {total}" if total else "not measured: no cases"


def _write(folder: Path, name: str, audio: np.ndarray, sample_rate: int) -> Path:
    path = folder / name
    sf.write(path, np.clip(audio, -1, 1), sample_rate)
    return path


def _bad_audio(scorer: Scorer, utts: list[Utterance], folder: Path) -> Measure:
    refused = total = 0
    for i, u in enumerate(utts):
        audio, sr = sf.read(u.wav)
        bad = {
            "silence": perturb.silence(sr, 2),
            "noise": perturb.noise_like(audio, seed=i),
            "cut": perturb.cut(audio, 0.2),
        }
        cases = [(_write(folder, f"{u.id}-{k}.wav", v, sr), u.text) for k, v in bad.items()]
        other = next((o.text for o in utts[i + 1 :] + utts[:i] if o.text != u.text), None)
        if other:
            cases.append((u.wav, other))
        for wav, text in cases:
            total += 1
            refused += scorer.score(wav, text).refused
    return rate(refused, total), f"{refused} of {total} refused"


def _degraded(scorer: Scorer, utts: list[Utterance], clean: Measure, folder: Path) -> Measure:
    if clean[0] is None:
        return None, "not measured: no clean correlation"
    scores = []
    for i, u in enumerate(utts):
        audio, sr = sf.read(u.wav)
        worse = perturb.telephone(perturb.add_noise(audio, 20, seed=i), sr)
        scores.append(scorer.score(_write(folder, f"{u.id}-worse.wav", worse, sr), u.text))
    value, note = _total(scores, utts)
    if value is None:
        return None, note
    return clean[0] - value, f"clean {clean[0]:.3f}, degraded {value:.3f}"


def _repeatable(scorer: Scorer, utts: list[Utterance], first: list[Scores]) -> Measure:
    subset = utts[:REPEAT_ON]
    same = sum(
        all(scorer.score(u.wav, u.text) == first[i] for _ in range(2)) for i, u in enumerate(subset)
    )
    return rate(same, len(subset)), f"{same} of {len(subset)} identical over 3 runs"


def run_checks(
    scorer: Scorer, utts: list[Utterance], rubric: Rubric, baseline: Scorer | None
) -> list[CheckResult]:
    scores = [scorer.score(u.wav, u.text) for u in utts]
    words = _words(scores, utts)
    measures: dict[int, Measure] = {}
    measures[1] = _total(scores, utts)
    measures[2] = _correlate(words, "word")
    measures[3] = _correlate(_phones(scores, utts), "sound")
    measures[4] = _better(scores, utts, baseline)
    adults = [(s, u) for s, u in zip(scores, utts, strict=True) if u.age >= rubric.adult_age]
    measures[5] = _total([s for s, _ in adults], [u for _, u in adults])

    if words is None:
        measures[6] = measures[7] = measures[15] = (None, "not measured: no word scores")
    else:
        perfect = [m for m, e in words if e == rubric.perfect_rating]
        flagged = [e for m, e in words if m < rubric.flag_below]
        measures[6] = (
            rate(sum(m < rubric.flag_below for m in perfect), len(perfect)),
            f"{len(perfect)} perfect words",
        )
        measures[7] = (
            rate(sum(e <= rubric.low_rating_at_most for e in flagged), len(flagged)),
            f"{len(flagged)} flagged words",
        )
        measures[15] = _low_words_caught(words, scores, utts, rubric)

    with tempfile.TemporaryDirectory() as tmp:
        measures[8] = _planted(scorer, utts, rubric)
        measures[9] = _bad_audio(scorer, utts, Path(tmp))
        measures[10] = _degraded(scorer, utts, measures[1], Path(tmp))
    measures[11] = _repeatable(scorer, utts, scores)
    measures[16] = _spread(scores, utts)

    results = []
    for i, rule in sorted(rubric.checks.items()):
        value, note = measures[i]
        passed = value is not None and bool(OPS[rule.op](value, rule.mark))
        results.append(CheckResult(i, rule.name, value, rule.mark, passed, rule.blocking, note))
    return results

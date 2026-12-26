"""Statistics used by the rubric checks."""

from collections.abc import Sequence

import numpy as np
from scipy.stats import pearsonr


def pearson(a: Sequence[float], b: Sequence[float]) -> float | None:
    """Pearson correlation, or None when it is undefined."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(pearsonr(x, y)[0])  # pyright: ignore[reportArgumentType, reportIndexIssue]


def bootstrap_diff_ci(
    new: Sequence[float],
    old: Sequence[float],
    expert: Sequence[float],
    speakers: Sequence[str],
    n: int = 2000,
    seed: int = 0,
) -> tuple[float, float]:
    """95% range of pearson(new) - pearson(old), resampling whole speakers."""
    groups: dict[str, list[int]] = {}
    for index, speaker in enumerate(speakers):
        groups.setdefault(speaker, []).append(index)
    if len(groups) < 2:
        raise ValueError("need at least 2 speakers")
    members = list(groups.values())
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    for _ in range(n):
        picked = [i for g in rng.integers(0, len(members), len(members)) for i in members[g]]
        truth = [expert[i] for i in picked]
        r_new = pearson([new[i] for i in picked], truth)
        r_old = pearson([old[i] for i in picked], truth)
        if r_new is None:
            continue
        # An old method that gives everyone the same score has no agreement at all.
        diffs.append(r_new - (r_old or 0.0))
    if not diffs:
        raise ValueError("correlation is not measurable")
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(low), float(high)


def rate(hits: int, total: int) -> float | None:
    return hits / total if total else None

"""Loads the pass marks. No pass mark lives anywhere else."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# 12-14 are reserved: speed, cost and the report on Indonesian speakers.
REQUIRED = (*range(1, 12), 15, 16)


@dataclass(frozen=True)
class CheckRule:
    id: int
    name: str
    op: Literal[">=", "<=", ">", "=="]
    mark: float
    blocking: bool
    proposed: bool


@dataclass(frozen=True)
class Rubric:
    checks: dict[int, CheckRule]
    flag_below: float
    low_rating_at_most: float
    perfect_rating: float
    adult_age: int
    proposed: bool = False


def load_rubric(path: Path) -> Rubric:
    data = json.loads(path.read_text())
    checks = {c["id"]: CheckRule(**c) for c in data["checks"]}
    missing = [i for i in REQUIRED if i not in checks]
    if missing:
        raise ValueError(f"rubric is missing checks: {missing}")
    d = data["definitions"]
    return Rubric(
        checks,
        d["flag_below"],
        d["low_rating_at_most"],
        d["perfect_rating"],
        d["adult_age"],
        d.get("proposed", False) or any(c.proposed for c in checks.values()),
    )

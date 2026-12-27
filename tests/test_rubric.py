import json
from pathlib import Path

import pytest

from voishy_scoring.rubric import load_rubric

RUBRIC = Path(__file__).parent.parent / "rubric.json"


def test_loads_all_checks():
    rubric = load_rubric(RUBRIC)
    assert sorted(rubric.checks) == [*range(1, 12), 15, 16]
    assert all(c.blocking for c in rubric.checks.values())
    assert rubric.checks[1].mark == 0.70
    assert rubric.flag_below == 6


@pytest.mark.parametrize(
    ("definitions", "check_16", "expected"),
    [(True, False, True), (False, True, True), (False, False, False)],
)
def test_one_proposed_part_makes_the_rubric_proposed(tmp_path, definitions, check_16, expected):
    data = json.loads(RUBRIC.read_text())
    data["definitions"]["proposed"] = definitions
    for check in data["checks"]:
        check["proposed"] = check_16 and check["id"] == 16
    path = tmp_path / "rubric.json"
    path.write_text(json.dumps(data))
    assert load_rubric(path).proposed is expected


@pytest.mark.parametrize("gone", [3, 15, 16])
def test_rejects_missing_check(tmp_path, gone):
    data = json.loads(RUBRIC.read_text())
    data["checks"] = [c for c in data["checks"] if c["id"] != gone]
    broken = tmp_path / "rubric.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=rf"\[{gone}\]"):
        load_rubric(broken)

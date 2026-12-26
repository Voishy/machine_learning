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
    assert rubric.proposed


@pytest.mark.parametrize("gone", [3, 15, 16])
def test_rejects_missing_check(tmp_path, gone):
    data = json.loads(RUBRIC.read_text())
    data["checks"] = [c for c in data["checks"] if c["id"] != gone]
    broken = tmp_path / "rubric.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=rf"\[{gone}\]"):
        load_rubric(broken)

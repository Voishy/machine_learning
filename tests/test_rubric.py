import json
from pathlib import Path

import pytest

from voishy_scoring.rubric import load_rubric

RUBRIC = Path(__file__).parent.parent / "rubric.json"


def test_loads_all_eleven_checks():
    rubric = load_rubric(RUBRIC)
    assert sorted(rubric.checks) == list(range(1, 12))
    assert all(c.blocking for c in rubric.checks.values())
    assert rubric.checks[1].mark == 0.70
    assert rubric.flag_below == 6


def test_rejects_missing_check(tmp_path):
    data = json.loads(RUBRIC.read_text())
    data["checks"] = [c for c in data["checks"] if c["id"] != 3]
    broken = tmp_path / "rubric.json"
    broken.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="3"):
        load_rubric(broken)

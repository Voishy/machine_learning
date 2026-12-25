"""Acceptance tests for the scoring test (V-11). Nabiel owns this file."""

import json
import shutil
from pathlib import Path

import pytest

from voishy_scoring import cli

RUBRIC = Path(__file__).parents[2] / "rubric.json"


@pytest.fixture
def only_1_to_3_block(tmp_path):
    data = json.loads(RUBRIC.read_text())
    for check in data["checks"]:
        check["blocking"] = check["id"] <= 3
    path = tmp_path / "rubric.json"
    path.write_text(json.dumps(data))
    return path


def run(dataset_root, out, method, rubric=RUBRIC, split="train"):
    return cli.main(
        ["--method", method, "--data", str(dataset_root), "--split", split]
        + ["--rubric", str(rubric), "--out", str(out), "--no-download"]
    )


def test_oracle_run_exits_zero_on_checks_1_to_3(dataset_root, tmp_path, only_1_to_3_block):
    assert run(dataset_root, tmp_path / "out", "fake-oracle", only_1_to_3_block) == 0


def test_random_run_exits_nonzero(dataset_root, tmp_path, only_1_to_3_block):
    assert run(dataset_root, tmp_path / "out", "fake-random", only_1_to_3_block) != 0


def test_report_states_asr_substitute(dataset_root, tmp_path, monkeypatch):
    monkeypatch.setattr(
        "voishy_scoring.methods.matching_2023.Matching2023._load",
        lambda self: lambda wav: "hello",
    )
    run(dataset_root, tmp_path / "out", "matching_2023")
    text = (tmp_path / "out" / "report.md").read_text()
    assert "open speech-to-text model" in text


def test_test_split_prints_warning(dataset_root, tmp_path, capsys):
    run(dataset_root, tmp_path / "out", "fake-oracle", split="test")
    assert "TEST HALF" in capsys.readouterr().err


def test_report_json_has_all_eleven_checks(dataset_root, tmp_path):
    run(dataset_root, tmp_path / "out", "fake-oracle")
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert [c["id"] for c in report["checks"]] == list(range(1, 12))


def test_missing_data_is_a_clear_error(dataset_root, tmp_path, capsys):
    shutil.rmtree(dataset_root / "train")
    assert run(dataset_root, tmp_path / "out", "fake-oracle") == 2
    assert "wav.scp" in capsys.readouterr().err

import json
from pathlib import Path

from voishy_scoring import cli, dataset

RUBRIC = Path(__file__).parent.parent / "rubric.json"


def args(root, out, *extra, rubric=RUBRIC):
    return ["--method", "fake-oracle", "--data", str(root), "--out", str(out)] + [
        "--rubric",
        str(rubric),
        "--no-download",
        *extra,
    ]


def test_crashing_scorer_exits_2_not_1(dataset_root, tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise ModuleNotFoundError("faster_whisper")

    monkeypatch.setattr(cli, "run_checks", boom)
    assert cli.main(args(dataset_root, tmp_path / "o")) == 2
    assert "faster_whisper" in capsys.readouterr().err


def test_corrupt_scores_exits_2(dataset_root, tmp_path):
    (dataset_root / "scores.json").write_text("{}")
    assert cli.main(args(dataset_root, tmp_path / "o")) == 2


def test_test_split_refused_while_definitions_are_proposed(dataset_root, tmp_path, capsys):
    data = json.loads(RUBRIC.read_text())
    data["definitions"]["proposed"] = True
    rubric = tmp_path / "rubric.json"
    rubric.write_text(json.dumps(data))
    assert cli.main(args(dataset_root, tmp_path / "o", "--split", "test", rubric=rubric)) == 2
    assert "proposed" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_expected_text_follows_the_rated_words(dataset_root):
    path = dataset_root / "scores.json"
    scores = json.loads(path.read_text())
    uid = dataset.load_split(dataset_root, "train")[0].id
    scores[uid]["text"] = "SHIP.ON THE SEA"
    path.write_text(json.dumps(scores))
    utt = dataset.load_split(dataset_root, "train")[0]
    assert utt.text == "SHIP ON THE SEA"
    assert len(utt.text.split()) == len(utt.words)

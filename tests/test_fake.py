from voishy_scoring import dataset
from voishy_scoring.methods import get_method
from voishy_scoring.methods.fake import FakeOracle, FakeRandom


def test_oracle_returns_expert_scores(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    scores = FakeOracle(utts).score(utts[0].wav, utts[0].text)
    assert scores.total == 9
    assert scores.words == [w.expert_accuracy for w in utts[0].words]
    assert not scores.refused


def test_oracle_refuses_what_it_does_not_know(dataset_root, tmp_path):
    utts = dataset.load_split(dataset_root, "train")
    assert FakeOracle(utts).score(utts[0].wav, "OTHER WORDS").refused
    assert FakeOracle(utts).score(tmp_path / "noise.wav", utts[0].text).refused


def test_random_is_seeded(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    a = FakeRandom(seed=1).score(utts[0].wav, utts[0].text)
    assert a == FakeRandom(seed=1).score(utts[0].wav, utts[0].text)
    assert get_method("fake-random", seed=1).score(utts[0].wav, utts[0].text) == a

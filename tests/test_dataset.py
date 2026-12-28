import io
import urllib.error
from email.message import Message

import pytest

from voishy_scoring import dataset


def test_loads_fixture(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert len(utts) == 6
    first = utts[0]
    assert first.speaker == "0001" and first.age == 8
    assert first.expert_total == 9
    assert first.words[0].expert_accuracy == 10
    # phones are rated 0-2 in the dataset and 0-10 here
    assert first.words[0].expert_phone_accuracy == [10, 7.5]


def test_speaker_split_has_no_overlap(dataset_root):
    train, val = dataset.speaker_split(dataset.load_split(dataset_root, "train"))
    assert train and val
    assert not {u.speaker for u in train} & {u.speaker for u in val}


def test_folds_share_no_speaker(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    folds = dataset.speaker_folds(utts, k=3)
    speakers = [{u.speaker for u in fold} for fold in folds]
    assert sum(len(s) for s in speakers) == len(set.union(*speakers)) == 3
    assert sorted(u.id for fold in folds for u in fold) == sorted(u.id for u in utts)


def test_folds_are_stable(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    assert dataset.speaker_folds(utts, 3) == dataset.speaker_folds(list(reversed(utts)), 3)


def test_more_folds_than_speakers_is_an_error(dataset_root):
    with pytest.raises(ValueError, match="3 speakers"):
        dataset.speaker_folds(dataset.load_split(dataset_root, "train"), k=4)


def test_fixed_sample_is_stable(dataset_root):
    utts = dataset.load_split(dataset_root, "train")
    ids = [u.id for u in dataset.fixed_sample(utts, 3)]
    assert len(ids) == 3
    assert ids == [u.id for u in dataset.fixed_sample(utts, 3)]


def test_missing_file_names_it(dataset_root):
    wav = dataset.load_split(dataset_root, "train")[0].wav
    wav.unlink()
    with pytest.raises(FileNotFoundError, match=wav.name):
        dataset.load_split(dataset_root, "train")


def test_bad_checksum_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(dataset, "ARCHIVE_SHA256", "0" * 64)
    monkeypatch.setattr(dataset, "_fetch", lambda url, dest: dest.write_bytes(b"wrong"))
    with pytest.raises(ValueError, match="checksum"):
        dataset.download(tmp_path)


class Server:
    """Stands in for the dataset server: gives each answer in turn."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, url, timeout):
        self.calls += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)


def http_error(code):
    return urllib.error.HTTPError("https://example.org", code, "error", Message(), None)


@pytest.fixture
def waits(monkeypatch):
    seen = []
    monkeypatch.setattr(dataset.time, "sleep", seen.append)
    return seen


@pytest.mark.parametrize(
    "problem", [http_error(503), http_error(429), urllib.error.URLError("down"), TimeoutError()]
)
def test_fetch_tries_again_after_a_server_problem(tmp_path, monkeypatch, waits, problem):
    server = Server(problem, problem, b"data")
    monkeypatch.setattr(dataset.urllib.request, "urlopen", server)
    dataset._fetch("https://example.org", tmp_path / "file")
    assert (tmp_path / "file").read_bytes() == b"data"
    assert waits == [10, 20]


def test_fetch_gives_up_after_five_tries(tmp_path, monkeypatch, waits):
    server = Server(*[http_error(503)] * 9)
    monkeypatch.setattr(dataset.urllib.request, "urlopen", server)
    with pytest.raises(urllib.error.HTTPError, match="503"):
        dataset._fetch("https://example.org", tmp_path / "file")
    assert server.calls == 5 and waits == [10, 20, 40, 80]


def test_fetch_does_not_repeat_a_wrong_address(tmp_path, monkeypatch, waits):
    server = Server(*[http_error(404)] * 9)
    monkeypatch.setattr(dataset.urllib.request, "urlopen", server)
    with pytest.raises(urllib.error.HTTPError, match="404"):
        dataset._fetch("https://example.org", tmp_path / "file")
    assert server.calls == 1 and waits == []

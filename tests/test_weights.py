import hashlib
import io

import pytest

from voishy_scoring.phoneme.weights import fetch

GOOD = b"weights"
SHA = hashlib.sha256(GOOD).hexdigest()
URL = "https://example.com/release/model.safetensors"


class Server:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), 0

    def __call__(self, url, timeout):
        self.calls += 1
        return io.BytesIO(self.answers.pop(0))


def test_a_good_file_is_downloaded_once(tmp_path):
    server = Server(GOOD)
    path = fetch(URL, SHA, tmp_path / "new", server)
    assert (path.name, path.read_bytes()) == ("model.safetensors", GOOD)
    assert fetch(URL, SHA, tmp_path / "new", server) == path
    assert server.calls == 1


def test_a_damaged_download_is_tried_again(tmp_path):
    assert fetch(URL, SHA, tmp_path, Server(b"half", GOOD)).read_bytes() == GOOD


def test_a_damaged_file_on_disk_is_replaced(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"old")
    assert fetch(URL, SHA, tmp_path, Server(GOOD)).read_bytes() == GOOD


def test_a_file_that_stays_wrong_is_an_error_and_is_not_kept(tmp_path):
    with pytest.raises(ValueError, match="model.safetensors"):
        fetch(URL, SHA, tmp_path, Server(b"bad", b"bad"))
    assert list(tmp_path.iterdir()) == []


def test_only_https_is_used(tmp_path):
    with pytest.raises(ValueError, match="https"):
        fetch("http://example.com/m", SHA, tmp_path, Server(GOOD))

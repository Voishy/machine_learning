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

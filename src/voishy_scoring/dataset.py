"""speechocean762 (OpenSLR 101). The data is never committed to this repo."""

import hashlib
import json
import random
import sys
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ARCHIVE_URL = "https://www.openslr.org/resources/101/speechocean762.tar.gz"
# Taken from the first real download, 2026-12-26.
ARCHIVE_SHA256 = "876c34b828c2ebcc35ba2ff1ba5947d50e6b0162fc4a4af91db0942422b3bdd5"

# Seconds before each new try when the server has a problem.
RETRY_WAITS = (10, 20, 40, 80)


@dataclass(frozen=True)
class Word:
    text: str
    phones: list[str]
    expert_accuracy: float  # 0-10
    expert_phone_accuracy: list[float]  # 0-10


@dataclass(frozen=True)
class Utterance:
    id: str
    speaker: str
    age: int
    wav: Path
    text: str
    expert_total: float  # 0-10
    words: list[Word]


def _pairs(path: Path) -> dict[str, str]:
    lines = path.read_text().splitlines()
    return dict(line.split(maxsplit=1) for line in lines if line.strip())


def _word(raw: dict) -> Word:
    phones = raw["phones"]
    return Word(
        text=raw["text"],
        phones=phones.split() if isinstance(phones, str) else list(phones),
        expert_accuracy=float(raw["accuracy"]),
        expert_phone_accuracy=[float(p) * 5 for p in raw["phones-accuracy"]],
    )


def _find(root: Path, pattern: str) -> Path:
    found = sorted(root.rglob(pattern))
    if not found:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return found[0]


def load_split(root: Path, split: Literal["train", "test"]) -> list[Utterance]:
    scores = json.loads(_find(root, "scores.json").read_text())
    scp_path = _find(root, f"{split}/wav.scp")
    folder = scp_path.parent
    base = folder.parent
    ages = _pairs(folder / "spk2age")
    speakers = _pairs(folder / "utt2spk")
    utts = []
    for uid, rel in sorted(_pairs(scp_path).items()):
        wav = base / rel
        if not wav.is_file():
            raise FileNotFoundError(f"missing audio file: {wav}")
        entry = scores[uid]
        speaker = speakers[uid]
        utts.append(
            Utterance(
                id=uid,
                speaker=speaker,
                age=int(ages[speaker]),
                wav=wav,
                # The rated words, so a method's word scores line up with the experts'.
                text=" ".join(w["text"] for w in entry["words"]),
                expert_total=float(entry["total"]),
                words=[_word(w) for w in entry["words"]],
            )
        )
    return utts


def speaker_split(
    utts: list[Utterance], val_share: float = 0.2, seed: int = 0
) -> tuple[list[Utterance], list[Utterance]]:
    speakers = sorted({u.speaker for u in utts})
    random.Random(seed).shuffle(speakers)
    held = set(speakers[: max(1, round(len(speakers) * val_share))])
    return [u for u in utts if u.speaker not in held], [u for u in utts if u.speaker in held]


def speaker_folds(utts: list[Utterance], k: int = 5, seed: int = 0) -> list[list[Utterance]]:
    """k groups of recordings. No speaker is in two of them."""
    speakers = sorted({u.speaker for u in utts})
    if len(speakers) < k:
        raise ValueError(f"cannot make {k} folds of {len(speakers)} speakers")
    random.Random(seed).shuffle(speakers)
    ordered = sorted(utts, key=lambda u: u.id)
    return [[u for u in ordered if u.speaker in set(speakers[i::k])] for i in range(k)]


def fixed_sample(utts: list[Utterance], n: int = 200, seed: int = 0) -> list[Utterance]:
    ordered = sorted(utts, key=lambda u: u.id)
    if n >= len(ordered):
        return ordered
    return sorted(random.Random(seed).sample(ordered, n), key=lambda u: u.id)


def _is_temporary(error: OSError) -> bool:
    """A busy or unreachable server may recover. A wrong address will not."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500 or error.code == 429
    return isinstance(error, (urllib.error.URLError, TimeoutError, ConnectionError))


def _fetch(url: str, dest: Path) -> None:
    for wait in (*RETRY_WAITS, None):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, dest.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            return
        except OSError as error:
            if wait is None or not _is_temporary(error):
                raise
            print(f"download failed ({error}), next try in {wait} seconds", file=sys.stderr)
            time.sleep(wait)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(root: Path) -> None:
    """Fetch and unpack the dataset once. Keeps the checksum next to the data."""
    root.mkdir(parents=True, exist_ok=True)
    stamp = root / "archive.sha256"
    if stamp.is_file() and (not ARCHIVE_SHA256 or stamp.read_text() == ARCHIVE_SHA256):
        return
    archive = root / "speechocean762.tar.gz"
    _fetch(ARCHIVE_URL, archive)
    actual = sha256(archive)
    if ARCHIVE_SHA256 and actual != ARCHIVE_SHA256:
        archive.unlink()
        raise ValueError(f"checksum mismatch for {archive.name}: got {actual}")
    if not ARCHIVE_SHA256:
        print(f"WARNING: dataset checksum is not pinned yet: {actual}", file=sys.stderr)
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    stamp.write_text(actual)
    archive.unlink()

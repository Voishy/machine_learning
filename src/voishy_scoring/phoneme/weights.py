"""Download model files and check that they are the right ones."""

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

ATTEMPTS = 2


def _is(path: Path, sha256: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest() == sha256


def fetch(url: str, sha256: str, folder: Path, open_url: Callable = urllib.request.urlopen) -> Path:
    """The file at `url`, downloaded only if a good copy is not there yet."""
    if not url.startswith("https://"):
        raise ValueError(f"only https is allowed: {url}")
    path = folder / url.rsplit("/", 1)[-1]
    if _is(path, sha256):
        return path
    folder.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    try:
        for _ in range(ATTEMPTS):
            with open_url(url, timeout=60) as answer, part.open("wb") as file:
                shutil.copyfileobj(answer, file)
            if _is(part, sha256):
                part.replace(path)
                return path
    finally:
        part.unlink(missing_ok=True)
    raise ValueError(f"{path.name} from {url} is damaged or not the expected file")

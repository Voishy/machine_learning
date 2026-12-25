"""A tiny speechocean762-shaped dataset, generated so no audio is committed."""

import json

import numpy as np
import pytest
import soundfile as sf

SENTENCES = [
    "SHIP ON THE SEA",
    "I LIVE HERE",
    "A BIG BAT",
    "THEY THINK SO",
    "LOOK AT THAT FULL MOON",
    "PLEASE SIT DOWN",
]
SPEAKERS = [("0001", 8), ("0002", 25), ("0003", 30)]


def build_dataset(root):
    scores: dict = {}
    for split in ("train", "test"):
        offset = 0 if split == "train" else 100
        scp, ages, utt2spk, texts = [], [], [], []
        for s, (speaker, age) in enumerate(SPEAKERS):
            speaker_id = f"{int(speaker) + offset:04d}"
            ages.append(f"{speaker_id} {age}")
            for u in range(2):
                index = s * 2 + u
                uid = f"{speaker_id}{u:05d}"
                rel = f"WAVE/SPEAKER{speaker_id}/{uid}.WAV"
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                t = np.arange(8000) / 16000
                sf.write(root / rel, 0.3 * np.sin(2 * np.pi * (200 + 40 * index) * t), 16000)
                words = []
                for w, word in enumerate(SENTENCES[index].split()):
                    accuracy = [10, 4, 8, 10, 6][(index + w) % 5]
                    words.append(
                        {
                            "text": word,
                            "accuracy": accuracy,
                            "phones": "AH0 B",
                            "phones-accuracy": [accuracy / 5, max(accuracy / 5 - 0.5, 0)],
                        }
                    )
                scores[uid] = {
                    "text": SENTENCES[index],
                    "total": [9, 4, 7, 5, 8, 3][index],
                    "words": words,
                }
                scp.append(f"{uid} {rel}")
                utt2spk.append(f"{uid} {speaker_id}")
                texts.append(f"{uid} {SENTENCES[index]}")
        folder = root / split
        folder.mkdir(parents=True, exist_ok=True)
        for name, lines in (
            ("wav.scp", scp),
            ("spk2age", ages),
            ("utt2spk", utt2spk),
            ("text", texts),
        ):
            (folder / name).write_text("\n".join(lines) + "\n")
    (root / "scores.json").write_text(json.dumps(scores))
    return root


@pytest.fixture
def dataset_root(tmp_path):
    return build_dataset(tmp_path / "speechocean762")

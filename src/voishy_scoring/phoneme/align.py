"""Find each expected sound in the output of a phoneme model."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch
from torchaudio.functional import forced_align, merge_tokens

FRAME_SECONDS = 0.02
BLANK = 0


@dataclass(frozen=True)
class Alignment:
    spans: list[tuple[int, int]]
    # One row per sound: its log-probability, the gap to the likeliest sound, seconds.
    doubt: np.ndarray


def find_sounds(log_probs: np.ndarray, targets: list[int]) -> Alignment | None:
    """None if there is too little audio for the text. `log_probs`: frames x symbols."""
    # The same sound twice in a row needs a blank frame between the two.
    needed = len(targets) + sum(a == b for a, b in pairwise(targets))
    if not targets or len(log_probs) < needed:
        return None
    table = torch.from_numpy(np.array(log_probs, dtype=np.float32))
    path, _ = forced_align(table[None], torch.tensor([targets]), blank=BLANK)
    found = merge_tokens(path[0], torch.zeros(len(table)), blank=BLANK)
    likeliest = table[:, BLANK + 1 :].max(dim=1).values
    spans, doubt = [], []
    for sound, target in zip(found, targets, strict=True):
        start, end = int(sound.start), int(sound.end)
        expected = table[start:end, target]
        gap = expected - likeliest[start:end]
        spans.append((start, end))
        doubt.append([float(expected.mean()), float(gap.mean()), (end - start) * FRAME_SECONDS])
    return Alignment(spans, np.array(doubt))

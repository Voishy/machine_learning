"""The trained part: rates each sound, each word and the whole recording."""

import torch
from torch import Tensor, nn
from transformers import Wav2Vec2Config, Wav2Vec2Model

SYMBOL_SIZE = 32
DOUBT_SIZE = 3
SIZE = 256


class RatingNetwork(nn.Module):
    """Attribute names are fixed: they are the names inside the weights file."""

    def __init__(self, config: Wav2Vec2Config, n_sounds: int):
        super().__init__()
        self.encoder: nn.Module = Wav2Vec2Model(config)
        self.sound = nn.Embedding(n_sounds, SYMBOL_SIZE)
        joined = config.hidden_size + DOUBT_SIZE + SYMBOL_SIZE
        self.join = nn.Sequential(nn.LayerNorm(joined), nn.Linear(joined, SIZE))
        layer = nn.TransformerEncoderLayer(SIZE, nhead=4, dim_feedforward=512, batch_first=True)
        self.context = nn.TransformerEncoder(layer, num_layers=2)
        self.sound_out = nn.Linear(SIZE, 1)
        self.word_out = nn.Linear(2 * SIZE, 1)
        self.total_out = nn.Linear(SIZE, 1)

    def forward(
        self,
        audio: Tensor,
        spans: list[tuple[int, int]],
        sounds: Tensor,
        doubt: Tensor,
        word_lengths: list[int],
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Ratings from 0 to 1: per sound, per word, and one for the recording."""
        frames = self.encoder(audio[None]).last_hidden_state[0]
        heard = torch.stack([frames[start:end].mean(dim=0) for start, end in spans])
        joined = self.join(torch.cat([heard, doubt, self.sound(sounds)], dim=1))
        each = self.context(joined[None])[0]
        words = torch.stack(
            [torch.cat([w.mean(dim=0), w.amin(dim=0)]) for w in each.split(word_lengths)]
        )
        return (
            self.sound_out(each).sigmoid().flatten(),
            self.word_out(words).sigmoid().flatten(),
            self.total_out(each.mean(dim=0)).sigmoid().squeeze(),
        )

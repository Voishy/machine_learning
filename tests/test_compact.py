from copy import deepcopy

import pytest
import torch
from test_phoneme import CONFIG
from torch import nn
from transformers import Wav2Vec2ForCTC

from voishy_scoring.phoneme.compact import keep_half
from voishy_scoring.phoneme.lexicon import IPA
from voishy_scoring.phoneme.network import RatingNetwork

AUDIO = torch.sin(torch.arange(16000) / 20)


def listen(model):
    return [model(AUDIO[None]).logits]


def rate(model):
    spans, doubt = [(0, 10), (10, 20), (20, 40)], torch.ones(3, 3)
    return model(AUDIO, spans, torch.tensor([1, 2, 3]), doubt, [2, 1])


@pytest.fixture(params=[(Wav2Vec2ForCTC, listen), (lambda c: RatingNetwork(c, len(IPA)), rate)])
def model_and_run(request):
    torch.manual_seed(0)
    build, run = request.param
    # Released weights are 16-bit, so rounding must not be part of the comparison.
    return build(deepcopy(CONFIG)).eval().half().float(), run


def test_answers_stay_the_same(model_and_run):
    model, run = model_and_run
    with torch.inference_mode():
        before = run(model)
        after = run(keep_half(model.half()))
    for old, new in zip(before, after, strict=True):
        assert torch.equal(old, new)


def test_large_layers_are_half_before_and_after_a_call(model_and_run):
    model, run = model_and_run
    keep_half(model.half())
    # The rating part's small "context" layers stay in 32 bits.
    large = [
        module
        for name, module in model.named_modules()
        if name.endswith(("_proj", "_dense")) and not name.startswith("context")
    ]
    assert large
    for _ in range(2):
        assert {layer.weight.dtype for layer in large} == {torch.float16}
        with torch.inference_mode():
            run(model)


def test_weights_are_half_again_after_an_error():
    layer = keep_half(nn.Linear(4, 4).half())
    with pytest.raises(RuntimeError):
        layer(torch.zeros(1, 5))
    assert layer.weight.dtype == torch.float16

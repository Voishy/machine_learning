"""Run a model whose weights stay in 16 bits, to halve its memory."""

import torch
from torch import nn

_LAYERS = (nn.Linear, nn.Conv1d, nn.LayerNorm, nn.GroupNorm, nn.Embedding)


def _full(weight: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(weight.data.float(), requires_grad=False)


def _weights(module: nn.Module) -> dict[str, nn.Parameter]:
    return {name: w for name, w in module.named_parameters(recurse=False)}


def _widen_while_running(layer: nn.Module) -> None:
    half, forward = _weights(layer), layer.forward

    def run(*args, **kwargs):
        for name, weight in half.items():
            setattr(layer, name, _full(weight))
        try:
            return forward(*args, **kwargs)
        finally:
            for name, weight in half.items():
                setattr(layer, name, weight)

    layer.forward = run


def keep_half(model: nn.Module) -> nn.Module:
    """Simple layers use 32-bit copies only while they run. Other weights become 32-bit.

    `model` holds 16-bit weights. The answers equal those of a 32-bit model.
    One call at a time: two threads would swap each other's weights.
    """
    # PyTorch's fast path reads the weights of these layers without calling them.
    skipped = {
        id(part)
        for encoder in model.modules()
        if isinstance(encoder, nn.TransformerEncoder)
        for part in encoder.modules()
    }
    for module in list(model.modules()):
        # The exact type: a parametrised layer computes its weight in its own way.
        if type(module) in _LAYERS and id(module) not in skipped:
            _widen_while_running(module)
        else:
            for name, weight in _weights(module).items():
                setattr(module, name, _full(weight))
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(module, name, buffer.float())
    return model

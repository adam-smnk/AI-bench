import math

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
import torch.nn as nn

_SCALE = math.sqrt(2.0 / math.pi)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4, 4096]))
def _new_gelu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        v = x[tile].to(torch.float32)
        inner = _SCALE * (v + 0.044715 * v * v * v)
        out[tile] = (0.5 * v * (1.0 + torch.tanh(inner))).to(x.dtype)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _new_gelu(x)

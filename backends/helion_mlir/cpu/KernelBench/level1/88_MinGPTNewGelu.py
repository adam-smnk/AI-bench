import math

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
import torch.nn as nn

_SCALE = math.sqrt(2.0 / math.pi)


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[4, 4096]))
def _new_gelu(x: torch.Tensor) -> torch.Tensor:
    """NewGELU of ``[M, N]``, computed in f32."""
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
        if (
            x.device.type != "cpu"
            or x.dtype not in (torch.float32, torch.bfloat16)
            or x.numel() == 0
        ):
            inner = x + 0.044715 * torch.pow(x, 3.0)
            return 0.5 * x * (1.0 + torch.tanh(_SCALE * inner))
        rows = x.contiguous().view(-1, x.shape[-1] if x.dim() else 1)
        return _new_gelu(rows).view(x.shape)

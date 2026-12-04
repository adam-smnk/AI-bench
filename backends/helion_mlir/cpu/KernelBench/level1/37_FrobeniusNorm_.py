import helion
import helion.language as hl
import torch
import torch.nn as nn

from helion_mlir_cpu_utils import pair_sum
from helion_mlir_cpu_utils import supports_pair_sum


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[16384]))
def _scale(x: torch.Tensor, factor: torch.Tensor) -> torch.Tensor:
    """``x`` ``[N]`` times the f32 ``factor`` ``[1]``."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile].to(torch.float32) * factor[0]).to(x.dtype)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not supports_pair_sum(x, x):
            return x / torch.norm(x, p="fro")
        flat = x.contiguous().view(-1)
        squares = pair_sum(flat, flat, torch.mul, dtype=torch.float32)
        return _scale(flat, torch.rsqrt(squares).view(1)).view_as(x)

import helion.language as hl
import torch
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


@per_config(backend="mlir")
def _hinge_loss(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean of ``max(0, 1 - x * target)`` for ``[B, N]`` and ``[N]``, as ``[1]``."""
    b, n = x.shape
    hl.specialize(b)
    hl.specialize(n)
    lanes = hl.register_block_size(n)
    row = torch.empty([b], dtype=torch.float32, device=x.device)
    out = torch.empty([1], dtype=x.dtype, device=x.device)
    for i in hl.grid(b):
        acc = hl.zeros([lanes], dtype=torch.float32)
        for tile in hl.tile(n, block_size=lanes):
            product = x[i, tile].to(torch.float32) * target[tile].to(torch.float32)
            acc = acc + torch.clamp_min(1.0 - product, 0.0)
        row[i] = acc.sum(0)
    hl.barrier()
    for i in hl.grid(1):
        out[i] = (row[:].to(torch.float64).sum() / (b * n)).to(x.dtype)
    return out


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x, t = predictions, targets
        # Targets [B] broadcast over the last dimension: the spec's inputs are square.
        if (
            x.dim() != 2
            or t.shape != x.shape[1:]
            or x.dtype != t.dtype
            or x.dtype not in (torch.float32, torch.bfloat16)
            or x.shape[0] == 0
            or x.shape[1] < 2
        ):
            return torch.mean(torch.clamp(1 - x * t, min=0))
        # 256 lanes: 16 registers of running sums hide the latency of an add.
        kernel = _hinge_loss((min(x.shape[1], 256),))
        return kernel(x.contiguous(), t.contiguous()).view(())

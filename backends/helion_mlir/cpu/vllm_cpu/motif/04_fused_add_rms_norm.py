import helion.language as hl
from helion_mlir_backend import output_pool
import torch
import torch.nn as nn

from helion_mlir_cpu_utils import per_config


@per_config(backend="mlir")
def _fused_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: hl.constexpr,
    gemma: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    hl.specialize(hidden)
    out = output_pool.empty_like(x)
    total = output_pool.empty_like(x)
    for tile in hl.tile(rows):
        v = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(x.dtype)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if gemma:
            w = w + 1.0
        out[tile, :] = (v * w).to(x.dtype)
    return out, total


class Model(nn.Module):
    def __init__(self, hidden_size, eps, gemma=False):
        super().__init__()
        self.eps = eps
        self.gemma = bool(gemma)
        self.weight = nn.Parameter(torch.randn(hidden_size))

    def forward(self, x: torch.Tensor, residual: torch.Tensor):
        # A tile's f32 rows stay in L1.
        kernel = _fused_add_rms_norm((max(1, 4096 // x.shape[1]),))
        return kernel(
            x, residual, self.weight, hl.constexpr(self.eps), hl.constexpr(self.gemma)
        )

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
import torch.nn as nn


def _rms_norm(x3: torch.Tensor, eps: hl.constexpr) -> torch.Tensor:
    """RMS normalization of ``x3`` ``[B, C, H*W]`` over the channels ``C``, one channel
    after the other in long rows. Tiles of all channels take a short row of each, and
    these share a few cache sets if the channels lie a power of two apart."""
    b, c, hw = x3.shape
    out = torch.empty_like(x3)
    for tile_b, tile_l in hl.tile([b, hw]):
        total = hl.zeros([tile_b, tile_l], dtype=torch.float32)
        for i in range(c):
            v = x3[tile_b, i, tile_l].to(torch.float32)
            total = total + v * v
        rms = torch.rsqrt(total * (1.0 / c) + eps)
        for i in range(c):
            v = x3[tile_b, i, tile_l].to(torch.float32)
            out[tile_b, i, tile_l] = (v * rms).to(x3.dtype)
    return out


_KERNELS: dict[int, helion.Kernel] = {}


def _kernel(columns: int) -> helion.Kernel:
    if columns not in _KERNELS:
        _KERNELS[columns] = helion.kernel(
            _rms_norm, backend="mlir", config=helion.Config(block_sizes=[1, columns])
        )
    return _KERNELS[columns]


class Model(nn.Module):
    def __init__(self, num_features: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c = x.shape[:2]
        x3 = x.contiguous().view(b, c, -1)
        # Long rows (swept for 16 to 1000 channels), while every thread gets a tile.
        columns = 2048
        while columns > 256 and b * (x3.shape[2] // columns) < torch.get_num_threads():
            columns //= 2
        return _kernel(columns)(x3, hl.constexpr(self.eps)).view_as(x)

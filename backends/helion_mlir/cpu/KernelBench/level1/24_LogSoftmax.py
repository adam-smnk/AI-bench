import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
import torch.nn as nn


def _log_softmax(x: torch.Tensor) -> torch.Tensor:
    """Row log-softmax in passes over column chunks: maxima, sums of
    exponentials, then the output. A tile of few rows keeps them in L2 for the
    later passes. It subtracts the maximum first: added to the logarithm of the sum,
    a large one would round that away."""
    m, n = x.shape
    hl.specialize(n)
    block_n = hl.register_block_size(n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m, block_n], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            top = torch.maximum(top, x[tile_m, tile_n].to(torch.float32))
        row_top = torch.amax(top, dim=-1, keepdim=True)
        total = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            total = total + torch.exp(x[tile_m, tile_n].to(torch.float32) - row_top)
        log_total = torch.log(total.sum(-1, keepdim=True))
        for tile_n in hl.tile(n, block_size=block_n):
            v = x[tile_m, tile_n].to(torch.float32) - row_top
            out[tile_m, tile_n] = (v - log_total).to(x.dtype)
    return out


_KERNELS: dict[tuple[int, int], helion.Kernel] = {}


def _kernel(block_n: int, rows: int) -> helion.Kernel:
    # The column block is registered first.
    key = (block_n, rows)
    if key not in _KERNELS:
        _KERNELS[key] = helion.kernel(
            _log_softmax,
            backend="mlir",
            config=helion.Config(block_sizes=[block_n, rows]),
        )
    return _KERNELS[key]


class Model(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim not in (1, -1) or x.dim() != 2:
            raise ValueError(
                f"expected a row log-softmax of a 2-D tensor, got dim={self.dim}"
            )
        m, n = x.shape
        # Rows per tile: few enough to stay in L2 between passes (<= 1 MiB of f32),
        # at most 16, and every thread gets a tile; 1024-wide chunks swept best.
        rows = max(1, min(16, (1 << 18) // n, m // torch.get_num_threads()))
        return _kernel(min(n, 1024), rows)(x)

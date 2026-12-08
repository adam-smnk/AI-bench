import helion.language as hl
import torch
import torch.nn as nn

from helion_mlir_cpu_utils import per_config

_IGNORE = -100


@per_config(backend="mlir")
def _cross_entropy(
    x: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean of ``logsumexp(row) - row[target]`` over the rows of ``[B, C]`` whose
    target isn't ignored, and the number of targets out of range, as ``[1]`` each."""
    b, c = x.shape
    hl.specialize(b)
    hl.specialize(c)
    lanes = hl.register_block_size(c)
    loss = torch.empty([b], dtype=torch.float32, device=x.device)
    counts = torch.empty([b], dtype=torch.float32, device=x.device)
    outside = torch.empty([b], dtype=torch.int64, device=x.device)
    out = torch.empty([1], dtype=x.dtype, device=x.device)
    invalid = torch.empty([1], dtype=torch.int64, device=x.device)
    for i in hl.grid(b):
        top = hl.full([lanes], float("-inf"), dtype=torch.float32)
        for tile in hl.tile(c, block_size=lanes):
            top = torch.maximum(top, x[i, tile].to(torch.float32))
        peak = top.amax(0)
        acc = hl.zeros([lanes], dtype=torch.float32)
        for tile in hl.tile(c, block_size=lanes):
            acc = acc + torch.exp(x[i, tile].to(torch.float32) - peak)
        # A target out of range reads row[0]; its loss isn't used.
        t = target[i]
        index = t.clamp(0, c - 1)
        term = torch.log(acc.sum(0)) + (peak - x[i, index].to(torch.float32))
        loss[i] = torch.where(t == _IGNORE, 0.0, term)
        counts[i] = torch.where(t == _IGNORE, 0.0, 1.0)
        outside[i] = torch.where((t != _IGNORE) & ((t < 0) | (t >= c)), 1, 0)
    hl.barrier()
    for i in hl.grid(1):
        total = loss[:].to(torch.float64).sum()
        out[i] = (total / counts[:].to(torch.float64).sum()).to(x.dtype)
        invalid[i] = outside[:].sum()
    return out, invalid


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        x, t = predictions, targets
        if (
            x.dim() == 2
            and t.shape == x.shape[:1]
            and t.dtype == torch.int64
            and x.dtype in (torch.float32, torch.bfloat16)
            and x.shape[0] > 0
            and x.shape[1] > 1
        ):
            # 256 lanes: 16 registers of running sums hide the latency of an add.
            kernel = _cross_entropy((min(x.shape[1], 256),))
            loss, invalid = kernel(x.contiguous(), t.contiguous())
            if not invalid.item():
                return loss.view(())
        # Also raises torch's error for a target out of range.
        return torch.nn.functional.cross_entropy(x, t)

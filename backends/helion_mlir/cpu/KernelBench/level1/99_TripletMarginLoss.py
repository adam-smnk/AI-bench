import helion.language as hl
import torch
import torch.nn as nn

from helion_mlir_cpu_utils import per_config

# nn.TripletMarginLoss's defaults: added to the differences of the Euclidean distance.
_EPS = 1e-6


@per_config(backend="mlir")
def _triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: hl.constexpr,
) -> torch.Tensor:
    """Mean over the rows of ``[B, N]`` of ``max(0, margin + |a-p| - |a-n|)``, as
    ``[1]``. Of long rows, the difference of the two f32 norms, large against the loss,
    has most of its error."""
    b, n = anchor.shape
    hl.specialize(b)
    hl.specialize(n)
    lanes = hl.register_block_size(n)
    loss = torch.empty([b], dtype=torch.float32, device=anchor.device)
    out = torch.empty([1], dtype=anchor.dtype, device=anchor.device)
    for i in hl.grid(b):
        near = hl.zeros([lanes], dtype=torch.float32)
        far = hl.zeros([lanes], dtype=torch.float32)
        for tile in hl.tile(n, block_size=lanes):
            a = anchor[i, tile].to(torch.float32)
            p = a - positive[i, tile].to(torch.float32) + _EPS
            q = a - negative[i, tile].to(torch.float32) + _EPS
            near = near + p * p
            far = far + q * q
        gap = torch.sqrt(near.sum(0)) - torch.sqrt(far.sum(0))
        loss[i] = torch.clamp_min(margin + gap, 0.0)
    hl.barrier()
    for i in hl.grid(1):
        out[i] = (loss[:].to(torch.float64).sum() / b).to(anchor.dtype)
    return out


class Model(nn.Module):
    def __init__(self, margin: float = 1.0):
        super().__init__()
        # Refuses a margin that isn't positive, as the reference.
        self.loss_fn = nn.TripletMarginLoss(margin=margin)

    def forward(
        self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor
    ) -> torch.Tensor:
        a, p, n = anchor, positive, negative
        if (
            a.dim() != 2
            or not a.shape == p.shape == n.shape
            or not a.dtype == p.dtype == n.dtype
            or a.dtype not in (torch.float32, torch.bfloat16)
            or a.shape[0] == 0
            or a.shape[1] < 2
        ):
            return self.loss_fn(a, p, n)
        # 256 lanes for each of the two running sums: 16 registers hide the latency
        # of an add.
        kernel = _triplet_loss((min(a.shape[1], 256),))
        return kernel(
            a.contiguous(),
            p.contiguous(),
            n.contiguous(),
            hl.constexpr(self.loss_fn.margin),
        ).view(())

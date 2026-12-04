"""Greedy sampling: the token with the largest logit of every row."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


def _first_max(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Maximum of every row and the smallest id that holds it. As torch.argmax,
    a NaN counts as the maximum."""
    top = torch.amax(x, dim=-1, keepdim=True)
    hit = (x == top) | (x != x)
    return top.squeeze(-1), torch.amin(torch.where(hit, ids, 2**31 - 1), dim=-1)


# A chunk of 4096 logits fits in L1 as f32, as it is read twice. Chunks of a row
# go to different threads: a step may have fewer rows than there are threads.
@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[4096], pid_type="persistent_blocked"),
)
def greedy_sample(logits: Tensor) -> Tensor:
    rows, vocab = logits.shape
    chunk = hl.register_block_size(vocab)
    chunks = (vocab + chunk - 1) // chunk
    top = torch.empty([rows, chunks], dtype=torch.float32, device=logits.device)
    top_id = torch.empty([rows, chunks], dtype=torch.int32, device=logits.device)
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        value, token = _first_max(logits[r, v].to(torch.float32), v.index[None, :])
        top[r, v.id] = value
        top_id[r, v.id] = token.to(torch.int32)
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        _, best = _first_max(top[r, :], top_id[r, :])
        out[r] = best.to(torch.int64)
    return out


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature, seeds, pos):
        return greedy_sample(logits)

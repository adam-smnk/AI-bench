"""Token ids whose log-probabilities a step returns, with a validity mask."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8]))
def logprob_token_ids(
    sampled: Tensor,
    topk_ids: Tensor,
    idx_mapping: Tensor,
    num_token_ids: Tensor,
    token_ids: Tensor,
    num_cols: hl.constexpr,
) -> tuple[Tensor, Tensor]:
    rows, num_topk = topk_ids.shape
    ids = torch.empty([rows, 1 + num_cols], dtype=torch.int64, device=sampled.device)
    valid = torch.empty_like(ids, dtype=torch.bool)
    for r in hl.tile(rows, block_size=1):
        ids[r, 0] = sampled[r]
        valid[r, 0] = True
        slot = idx_mapping[r.begin]
        num_own = num_token_ids[slot]
        for c in hl.tile(num_cols):
            own = token_ids[slot, c]
            top = topk_ids[r.begin, c.index.clamp(max=num_topk - 1)]
            used = torch.where(num_own > 0, c.index < num_own, c.index < num_topk)
            token = torch.where(used, torch.where(num_own > 0, own, top), 0)
            ids[r.begin, c + 1] = token.to(torch.int64)
            valid[r.begin, c + 1] = used
    return ids, valid


class Model(nn.Module):
    def __init__(self, num_cols):
        super().__init__()
        self.num_cols = num_cols

    def forward(self, sampled, topk_ids, idx_mapping, num_token_ids, token_ids):
        return logprob_token_ids(
            sampled, topk_ids, idx_mapping, num_token_ids, token_ids, self.num_cols
        )

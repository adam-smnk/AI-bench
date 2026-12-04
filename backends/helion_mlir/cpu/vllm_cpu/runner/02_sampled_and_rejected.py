"""Numbers of sampled and of rejected tokens of every request."""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


# At most a few hundred requests: one tile holds them all, which is less work
# than starting the threads.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[256]))
def sampled_and_rejected(
    num_sampled: Tensor,
    seq_lens: Tensor,
    cu_num_logits: Tensor,
    idx_mapping: Tensor,
    prefill_len: Tensor,
) -> tuple[Tensor, Tensor]:
    num_rejected = torch.empty_like(num_sampled)
    for r in hl.tile(idx_mapping.size(0)):
        prefilling = seq_lens[r] < prefill_len[idx_mapping[r]]
        sampled = torch.where(prefilling, 0, num_sampled[r])
        num_logits = cu_num_logits[r.index + 1] - cu_num_logits[r]
        num_sampled[r] = sampled
        num_rejected[r] = torch.where(prefilling, 0, num_logits - sampled)
    return num_sampled, num_rejected


class Model(nn.Module):
    def forward(self, num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len):
        return sampled_and_rejected(
            num_sampled, seq_lens, cu_num_logits, idx_mapping, prefill_len
        )

"""Token ids whose log-probabilities a step returns, with a validity mask.

Column 0 is the sampled token. The others are the request's own list, if it has
one, else the top-k tokens of the row. Unused columns are 0 and not valid.
idx_mapping holds the state slot of every row.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, num_cols):
        super().__init__()
        self.num_cols = num_cols

    def forward(self, sampled, topk_ids, idx_mapping, num_token_ids, token_ids):
        num_topk = topk_ids.shape[1]
        own = token_ids[idx_mapping, : self.num_cols]
        top = nn.functional.pad(topk_ids, (0, self.num_cols - num_topk))
        num_own = num_token_ids[idx_mapping][:, None]
        count = torch.where(num_own > 0, num_own, num_topk)
        valid = torch.arange(self.num_cols, device=sampled.device) < count
        ids = torch.where(num_own > 0, own, top).masked_fill_(~valid, 0)
        ids = torch.cat([sampled[:, None], ids.to(sampled.dtype)], dim=1)
        return ids, nn.functional.pad(valid, (1, 0), value=True)

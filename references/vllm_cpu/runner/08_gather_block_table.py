"""Block table of a step: the rows of its requests from the persistent table.

One KV cache group: vLLM's kernel takes a table of pointers with one entry per
group, here each call handles one group. idx_mapping holds the state slot of
every request, num_blocks the number of blocks each slot holds. Rows of batch
past the requests are padding and become 0. Entries past a request's blocks are
never read by the model; they are 0 here, as batch is 0 before the call.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def forward(self, idx_mapping, table, num_blocks, batch):
        num_reqs = idx_mapping.shape[0]
        held = torch.arange(table.shape[1], device=table.device)
        held = held < num_blocks[idx_mapping][:, None]
        batch[:num_reqs] = torch.where(held, table[idx_mapping], 0)
        batch[num_reqs:] = 0
        return batch

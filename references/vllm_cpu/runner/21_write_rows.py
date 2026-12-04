"""Runs of values written into rows of the request state, in place.

Write w puts contents[offsets[w]] to contents[offsets[w + 1]] into row
indices[w], from column starts[w] on.
"""

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, max_len):
        super().__init__()
        self.max_len = max_len

    def forward(self, output, indices, starts, contents, offsets):
        lens = offsets.diff()
        num_values = int(offsets[-1])
        row = torch.repeat_interleave(indices, lens)
        column = torch.arange(num_values)
        column += torch.repeat_interleave(starts - offsets[:-1], lens)
        output[row, column] = contents[:num_values]
        return output

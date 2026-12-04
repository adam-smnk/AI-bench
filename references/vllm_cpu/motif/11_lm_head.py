"""Language model head: logits[ROWS, V] = x[ROWS, H] @ W[V, H]^T.

One row per sequence that samples a token. Not adapted from other code.
"""

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, hidden_size, vocab_size):
        super().__init__()
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, x):
        return self.lm_head(x)

"""Dense linear layer without bias: y[ROWS, N] = x[ROWS, K] @ W[N, K]^T.

The projections of a decoder layer (fused QKV, O, fused gate and up, down)
are instances of it with different dims. Not adapted from other code; the
arithmetic is that of vLLM's default_unquantized_gemm.
"""

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.linear(x)

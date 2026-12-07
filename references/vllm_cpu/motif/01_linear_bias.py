"""Dense linear layer with bias: y[ROWS, N] = x[ROWS, K] @ W[N, K]^T + b[N].

The op of vLLM's CPU ``onednn_mm`` (``csrc/cpu/dnnl_kernels.cpp``), which
``UnquantizedLinearMethod`` runs for bf16 linear layers on x86 with AMX; its
test (``tests/kernels/test_onednn.py``) runs it with and without bias. Without
bias it is ``01_linear``. Not adapted from other code.
"""

import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)

    def forward(self, x):
        return self.linear(x)

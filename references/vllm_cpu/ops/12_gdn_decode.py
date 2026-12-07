"""One decode step of Gated DeltaNet with its gating, one token per request:
g = -exp(A_log) softplus(a + dt_bias), beta = sigmoid(b), q and k
L2-normalized, value head h reading query/key head h // (v_heads / qk_heads);
the delta rule updates state[indices[r]] ([v_heads, K, V]) in place. Returns
[batch, 1, v_heads, V] in q's dtype and the state. vLLM's CPU op
fused_sigmoid_gating_delta_rule_update_cpu.

Adapted from vLLM (https://github.com/vllm-project/vllm), Apache-2.0,
Copyright contributors to the vLLM project; see NOTICE and LICENSE-vllm:
  tests/kernels/mamba/cpu/test_cpu_gdn_ops.py: ref_gated_delta_rule, ref_l2norm
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2norm(x):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + 1e-5)


class Model(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, q, k, v, a, b, A_log, dt_bias, state, indices):
        heads = v.size(2)
        group = heads // q.size(2)
        softplus = F.softplus(a.float() + dt_bias.float(), beta=1.0, threshold=20.0)
        decay = torch.exp(-torch.exp(A_log.float()) * softplus)
        beta = torch.sigmoid(b.float())
        qn = _l2norm(q[0].float()).repeat_interleave(group, dim=1) * q.size(-1) ** -0.5
        kn = _l2norm(k[0].float()).repeat_interleave(group, dim=1)
        rows = indices.long()
        s = state[rows].float() * decay[..., None, None]
        memory = (s * kn[..., None]).sum(dim=2)
        delta = (v[0].float() - memory) * beta[..., None]
        s = s + kn[..., None] * delta[:, :, None, :]
        out = (s * qn[..., None]).sum(dim=2)
        state[rows] = s.to(state.dtype)
        return out.unsqueeze(1).to(q.dtype), state

"""Helion MLIR CPU kernels for the region vLLM's attention layers run between the
qkv GEMM and attention: split of ``qkv`` into q, k (v stays a view), per-head
RMSNorm of q and k (Qwen3: ``q_norm``/``k_norm``, optional), and NeoX-style
rotary embedding with ``cos_sin_cache`` rows gathered at ``positions``
(``RotaryEmbedding.forward_static``, ``vllm/model_executor/layers/
rotary_embedding/base.py:160-218``). On x86, vLLM runs this region as
``forward_native`` under Inductor; this kernel replaces it.

The cache is vLLM's: ``[max_position, rotary_dim]``, cos in the first half of
a row, sin in the second, in the model dtype; its values carry any scaling
(llama3 changes only the inverse frequencies), so one kernel serves plain and
llama3 RoPE. Math in f32, one rounding per output. Here ``rotary_dim ==
head_size`` (full rotary); partial rotary is refused."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import per_config

_DTYPES = (torch.bfloat16, torch.float32)


@per_config(backend="mlir")
def _rope_heads_kernel(
    x4: Tensor,
    positions: Tensor,
    cache3: Tensor,
    w2: Tensor,
    out4: Tensor,
    eps: hl.constexpr,
    norm: hl.constexpr,
) -> None:
    # x4 [T, H, 2, half] (a view of qkv: q or k heads), cache3 [P, 2, half],
    # w2 [2, half] f32 norm weight, out4 [T, H, 2, half].
    tokens, heads, _, half = x4.shape
    hl.specialize(half)
    for t, h in hl.tile([tokens, heads]):
        cos = cache3[positions[t], 0, :].to(torch.float32)
        sin = cache3[positions[t], 1, :].to(torch.float32)
        x1 = x4[t, h, 0, :].to(torch.float32)
        x2 = x4[t, h, 1, :].to(torch.float32)
        if norm:
            ms = ((x1 * x1).sum(-1, keepdim=True) + (x2 * x2).sum(-1, keepdim=True)) * (
                0.5 / half
            )
            r = torch.rsqrt(ms + eps)
            x1 = x1 * r * w2[0, :][None, None, :]
            x2 = x2 * r * w2[1, :][None, None, :]
        c = cos[:, None, :]
        s = sin[:, None, :]
        out4[t, h, 0, :] = (x1 * c - x2 * s).to(out4.dtype)
        out4[t, h, 1, :] = (x2 * c + x1 * s).to(out4.dtype)


def _tiles(tokens: int, heads: int) -> tuple[int, int]:
    """Whole rows of heads per tile when tokens are many (one gather of cos/sin
    per token serves every head); few tokens: one head per tile so threads
    get work."""
    threads = max(1, torch.get_num_threads())
    bt = 1
    while bt < 8 and tokens >= 2 * bt * threads:
        bt *= 2
    bh = heads if tokens >= threads else max(1, heads // max(1, threads // max(tokens, 1)))
    bh = 1 << (max(1, bh).bit_length() - 1)  # power of two
    return bt, bh


def _check(qkv, positions, cache, q_heads, kv_heads, head_size):
    if qkv.dtype not in _DTYPES or qkv.dim() != 2:
        raise TypeError("qkv: [tokens, (q_heads + 2 kv_heads) * head_size], bf16 or f32")
    if qkv.shape[1] != (q_heads + 2 * kv_heads) * head_size:
        raise ValueError(f"qkv width {qkv.shape[1]} vs heads {q_heads}+2x{kv_heads}, d {head_size}")
    if head_size % 2:
        raise ValueError("odd head_size")
    if cache.dim() != 2 or cache.shape[1] != head_size:
        raise NotImplementedError("cos_sin_cache must be [P, head_size] (full rotary)")
    if positions.dim() != 1 or positions.shape[0] != qkv.shape[0]:
        raise ValueError("positions: [tokens]")
    if positions.dtype not in (torch.int64, torch.int32):
        raise TypeError("positions: int64 or int32")


def qk_norm_rope(
    qkv: Tensor,
    positions: Tensor,
    cos_sin_cache: Tensor,
    q_heads: int,
    kv_heads: int,
    head_size: int,
    q_weight: Tensor | None = None,
    k_weight: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """``q, k`` of ``qkv.split([q, kv, kv])`` after per-head RMSNorm (if weights
    are given) and NeoX RoPE at ``positions``: new ``[tokens, heads * head_size]``
    tensors in qkv's dtype. Positions must be in ``[0, max_position)`` (as vLLM's
    ``index_select``, out of range is undefined here: not checked per call)."""
    _check(qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size)
    tokens = qkv.shape[0]
    half = head_size // 2
    q = output_pool.empty((tokens, q_heads * head_size), dtype=qkv.dtype, device=qkv.device)
    k = output_pool.empty((tokens, kv_heads * head_size), dtype=qkv.dtype, device=qkv.device)
    if tokens == 0:
        return q, k
    x4 = qkv.contiguous().view(tokens, q_heads + 2 * kv_heads, 2, half)
    cache3 = cos_sin_cache.to(qkv.dtype).contiguous().view(-1, 2, half)
    norm = q_weight is not None
    if norm != (k_weight is not None):
        raise ValueError("q_weight and k_weight: both or neither")
    ones = None
    qw = (q_weight if norm else (ones := torch.ones(head_size))).float().view(2, half)
    kw = (k_weight if norm else ones).float().view(2, half)
    for x, w, out, heads in (
        (x4[:, :q_heads], qw, q, q_heads),
        (x4[:, q_heads : q_heads + kv_heads], kw, k, kv_heads),
    ):
        kern = _rope_heads_kernel(_tiles(tokens, heads))
        kern(x, positions, cache3, w, out.view(tokens, heads, 2, half),
             hl.constexpr(float(eps)), hl.constexpr(norm))
    return q, k

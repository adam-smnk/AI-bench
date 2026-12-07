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


@per_config(backend="mlir")
def _rope_partial_kernel(
    x3: Tensor,
    positions: Tensor,
    cache3: Tensor,
    stream: Tensor,
    w: Tensor,
    out3: Tensor,
    rot: hl.constexpr,
    eps: hl.constexpr,
    norm: hl.constexpr,
    plus_one: hl.constexpr,
) -> None:
    # Partial rotary (the first ``rot`` of ``d`` dims rotate, NeoX halves; the
    # rest pass) with mRoPE positions: positions [3, T] (T/H/W streams; text:
    # three equal rows), stream [rot // 2] int32: which stream a frequency
    # takes (vLLM's interleaved or sectioned layout, made on the host).
    # x3 [T, H, d] (a view of qkv), cache3 [P, 2, rot // 2], w [d] f32.
    tokens, heads, d = x3.shape
    hl.specialize(d)
    half = rot // 2
    for t, h in hl.tile([tokens, heads]):
        c0 = cache3[positions[0, t], 0, :].to(torch.float32)
        s0 = cache3[positions[0, t], 1, :].to(torch.float32)
        c1 = cache3[positions[1, t], 0, :].to(torch.float32)
        s1 = cache3[positions[1, t], 1, :].to(torch.float32)
        c2 = cache3[positions[2, t], 0, :].to(torch.float32)
        s2 = cache3[positions[2, t], 1, :].to(torch.float32)
        sel = stream[:][None, :]
        cos = torch.where(sel == 1, c1, torch.where(sel == 2, c2, c0))[:, None, :]
        sin = torch.where(sel == 1, s1, torch.where(sel == 2, s2, s0))[:, None, :]
        x = x3[t, h, :].to(torch.float32)
        if norm:
            wv = w[:]
            if plus_one:
                wv = wv + 1.0
            x = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * wv[None, None, :]
        x1 = x[:, :, 0:half]
        x2 = x[:, :, half:rot]
        out3[t, h, 0:half] = (x1 * cos - x2 * sin).to(out3.dtype)
        out3[t, h, half:rot] = (x2 * cos + x1 * sin).to(out3.dtype)
        out3[t, h, rot:d] = x[:, :, rot:d].to(out3.dtype)


def mrope_streams(rotary_dim: int, section: list[int] | None, interleaved: bool) -> Tensor:
    """Per frequency (``rotary_dim // 2``), the position stream it takes:
    vLLM's ``apply_interleaved_rope`` (channel c: H if c % 3 == 1 and
    c < 3 * section[1], W if c % 3 == 2 and c < 3 * section[2], else T) or the
    sectioned layout (``section`` consecutive runs). ``None``: all T."""
    half = rotary_dim // 2
    if section is None:
        return torch.zeros(half, dtype=torch.int32)
    c = torch.arange(half)
    if interleaved:
        s = torch.zeros(half, dtype=torch.int32)
        s[(c % 3 == 1) & (c < section[1] * 3)] = 1
        s[(c % 3 == 2) & (c < section[2] * 3)] = 2
        return s
    return torch.repeat_interleave(torch.arange(len(section), dtype=torch.int32),
                                   torch.tensor(section))


def qk_norm_partial_rope(
    qkv: Tensor,
    positions: Tensor,
    cos_sin_cache: Tensor,
    q_heads: int,
    kv_heads: int,
    head_size: int,
    rotary_dim: int,
    streams: Tensor,
    q_weight: Tensor | None = None,
    k_weight: Tensor | None = None,
    eps: float = 1e-6,
    plus_one: bool = False,
    q_width: int | None = None,
) -> tuple[Tensor, Tensor]:
    """As :func:`qk_norm_rope` with partial rotary and mRoPE positions
    (``[T]`` or ``[3, T]``): ``q, k`` of ``qkv`` (q columns ``q_width``,
    default ``q_heads * head_size``; then k, v), new tensors."""
    if positions.dim() == 1:
        positions = positions.expand(3, -1)
    tokens = qkv.shape[0]
    qw_ = q_width if q_width is not None else q_heads * head_size
    if qkv.dim() != 2 or qkv.shape[1] != qw_ + 2 * kv_heads * head_size:
        raise ValueError("qkv width")
    if cos_sin_cache.shape[1] != rotary_dim or rotary_dim % 2 or rotary_dim > head_size:
        raise ValueError("cos_sin_cache must be [P, rotary_dim], rotary_dim even <= head_size")
    if positions.shape != (3, tokens):
        raise ValueError("positions: [T] or [3, T]")
    q = output_pool.empty((tokens, q_heads * head_size), dtype=qkv.dtype, device=qkv.device)
    k = output_pool.empty((tokens, kv_heads * head_size), dtype=qkv.dtype, device=qkv.device)
    if tokens == 0:
        return q, k
    qkv = qkv.contiguous()
    cache3 = cos_sin_cache.to(qkv.dtype).contiguous().view(-1, 2, rotary_dim // 2)
    pos = positions.contiguous()
    norm = q_weight is not None
    ones = torch.ones(head_size)
    qx = qkv[:, : q_heads * head_size].view(tokens, q_heads, head_size)
    kx = qkv[:, qw_ : qw_ + kv_heads * head_size].view(tokens, kv_heads, head_size)
    for x, w, out, heads in (
        (qx, q_weight, q, q_heads),
        (kx, k_weight, k, kv_heads),
    ):
        kern = _rope_partial_kernel(_tiles(tokens, heads))
        kern(x, pos, cache3, streams, (w if norm else ones).float(),
             out.view(tokens, heads, head_size), hl.constexpr(rotary_dim),
             hl.constexpr(float(eps)), hl.constexpr(norm), hl.constexpr(bool(plus_one)))
    return q, k

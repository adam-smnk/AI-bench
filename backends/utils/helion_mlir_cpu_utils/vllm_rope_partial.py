"""Work in progress, not tested: partial rotary with mRoPE position streams
(Qwen3.5: rotary 64 of head 256, interleaved T/H/W sections), built on
``vllm_rope``. Not part of the layer kernels' landing."""

from __future__ import annotations

import helion.language as hl
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_rope import _tiles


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

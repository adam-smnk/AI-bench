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

import threading

import helion.language as hl
import helion_mlir_backend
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


# Up to this many elements of q (or k), one tile: no parallel region, whose
# start costs more than such work (as in vllm_norm).
_ONE_TILE_ELEMENTS = 16384


def _tiles(tokens: int, heads: int, head_size: int = 0) -> tuple[int, int]:
    """Whole rows of heads per tile when tokens are many (one gather of cos/sin
    per token serves every head); few tokens: one head per tile so threads
    get work; tiny grids: one tile."""
    if tokens * heads * head_size <= _ONE_TILE_ELEMENTS and head_size:
        return 1 << max(0, tokens - 1).bit_length(), 1 << max(0, heads - 1).bit_length()
    # One token per tile in every case: at Llama-3.1-8B T = 4096 (no norm),
    # tiles of 1 / 2 / 4 / 8 tokens x 32 q heads take 62.9 / 74.9 / 96.3 /
    # 102.5 us (k6 probe rope_tiles1.log).
    threads = max(1, torch.get_num_threads())
    bt = 1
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


@per_config(backend="mlir")
def _rope_qk_kernel(
    x4: Tensor,
    positions: Tensor,
    cache3: Tensor,
    qw: Tensor,
    kw: Tensor,
    oq: Tensor,
    ok: Tensor,
    q_heads: hl.constexpr,
    eps: hl.constexpr,
    norm: hl.constexpr,
) -> None:
    # q and k in one call from the whole qkv: x4 [T, Hq + 2 Hkv, 2, half]
    # (contiguous; k heads read at h + q_heads: strided views of q or k as
    # arguments would leave the native call path, k6 probe rope_refuse1),
    # cache3 [P, 2, half], qw / kw [2, half], oq [T, Hq, 2, half],
    # ok [T, Hkv, 2, half].
    tokens = x4.shape[0]
    half = x4.shape[3]
    kv_heads = ok.shape[1]
    hl.specialize(half)
    for t, h in hl.tile([tokens, q_heads]):
        cos = cache3[positions[t], 0, :].to(torch.float32)[:, None, :]
        sin = cache3[positions[t], 1, :].to(torch.float32)[:, None, :]
        x1 = x4[t, h, 0, :].to(torch.float32)
        x2 = x4[t, h, 1, :].to(torch.float32)
        if norm:
            ms = ((x1 * x1).sum(-1, keepdim=True) + (x2 * x2).sum(-1, keepdim=True)) * (
                0.5 / half
            )
            r = torch.rsqrt(ms + eps)
            x1 = x1 * r * qw[0, :].to(torch.float32)[None, None, :]
            x2 = x2 * r * qw[1, :].to(torch.float32)[None, None, :]
        oq[t, h, 0, :] = (x1 * cos - x2 * sin).to(oq.dtype)
        oq[t, h, 1, :] = (x2 * cos + x1 * sin).to(oq.dtype)
    for tk, hk in hl.tile([tokens, kv_heads]):
        kcos = cache3[positions[tk], 0, :].to(torch.float32)[:, None, :]
        ksin = cache3[positions[tk], 1, :].to(torch.float32)[:, None, :]
        kx1 = x4[tk, hk.index + q_heads, 0, :].to(torch.float32)
        kx2 = x4[tk, hk.index + q_heads, 1, :].to(torch.float32)
        if norm:
            kms = ((kx1 * kx1).sum(-1, keepdim=True) + (kx2 * kx2).sum(-1, keepdim=True)) * (
                0.5 / half
            )
            kr = torch.rsqrt(kms + eps)
            kx1 = kx1 * kr * kw[0, :].to(torch.float32)[None, None, :]
            kx2 = kx2 * kr * kw[1, :].to(torch.float32)[None, None, :]
        ok[tk, hk, 0, :] = (kx1 * kcos - kx2 * ksin).to(ok.dtype)
        ok[tk, hk, 1, :] = (kx2 * kcos + kx1 * ksin).to(ok.dtype)


class _Entry:
    __slots__ = ("call", "lock", "ones")

    def __init__(self, call, ones) -> None:
        self.call, self.lock, self.ones = call, threading.Lock(), ones


_REFUSED = object()
_PREPARED: dict[tuple, _Entry] = {}
_PREPARE_LOCK = threading.Lock()


def _refused(*_: object) -> object:
    return _REFUSED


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
    ``index_select``, out of range is undefined here: not checked per call).

    The first call of a form (dtype, tokens, heads, head size, cache shape,
    norm, eps) runs the kernel and records a native prepared call; later calls
    of the form take it (qkv, positions, the cache, the weights and the outputs
    vary; anything it refuses takes the checked path). Without it, the
    kernel's own call path costs ~40 us per call at T = 1 against ~8 us for the
    prepared call (k6 probe rope_cost2)."""
    norm = q_weight is not None
    key = (qkv.dtype, tuple(qkv.shape), q_heads, kv_heads, head_size,
           tuple(cos_sin_cache.shape), positions.dtype, norm, eps)
    entry = _PREPARED.get(key)
    if entry is not None and entry.call is not None:
        q = torch.empty((qkv.shape[0], q_heads * head_size), dtype=qkv.dtype)
        k = torch.empty((qkv.shape[0], kv_heads * head_size), dtype=qkv.dtype)
        qw = q_weight if norm else entry.ones
        kw = k_weight if norm else entry.ones
        with entry.lock:
            if entry.call(qkv, positions, cos_sin_cache, qw, kw, q, k) is not _REFUSED:
                return q, k
    return _rope_checked(qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size,
                         q_weight, k_weight, eps, key)


def _rope_checked(qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size,
                  q_weight, k_weight, eps, key):
    _check(qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size)
    norm = q_weight is not None
    if norm != (k_weight is not None):
        raise ValueError("q_weight and k_weight: both or neither")
    if norm and (q_weight.shape != (head_size,) or k_weight.shape != (head_size,)):
        raise ValueError("q_weight / k_weight: [head_size]")
    tokens = qkv.shape[0]
    half = head_size // 2
    q = torch.empty((tokens, q_heads * head_size), dtype=qkv.dtype)
    k = torch.empty((tokens, kv_heads * head_size), dtype=qkv.dtype)
    if tokens == 0:
        return q, k
    plain = qkv.is_contiguous() and cos_sin_cache.is_contiguous() and (
        cos_sin_cache.dtype == qkv.dtype)
    qkv_c = qkv.contiguous()
    x4 = qkv_c.view(tokens, q_heads + 2 * kv_heads, 2, half)
    cache3 = cos_sin_cache.to(qkv.dtype).contiguous().view(-1, 2, half)
    pos = positions.contiguous()
    ones = torch.ones(head_size, dtype=qkv.dtype)
    if norm:
        qw = q_weight.contiguous()
        kw = k_weight.contiguous().to(qw.dtype)
    else:
        qw = kw = ones
    args = (x4, pos, cache3, qw.view(2, half), kw.view(2, half),
            q.view(tokens, q_heads, 2, half), k.view(tokens, kv_heads, 2, half))
    bound = (hl.constexpr(q_heads), hl.constexpr(float(eps)), hl.constexpr(norm))
    kern = _rope_qk_kernel(
        _tiles(tokens, q_heads, head_size) + _tiles(tokens, kv_heads, head_size))
    with _PREPARE_LOCK:
        kern(*args, *bound)
        if plain and key not in _PREPARED and (not norm or (
                q_weight.is_contiguous() and k_weight.is_contiguous()
                and q_weight.dtype == k_weight.dtype)):
            everything = (*args, *bound)
            # The caller's tensors as they are: qkv, the cache, the weights and
            # the outputs stand for the kernel's views of them.
            views = [tuple(qkv.shape), None, tuple(cos_sin_cache.shape), (head_size,),
                     (head_size,), (tokens, q_heads * head_size),
                     (tokens, kv_heads * head_size)]
            call = helion_mlir_backend.prepared_call(
                kern.bind(everything), everything, range(len(args)), _refused, views=views)
            _PREPARED[key] = _Entry(call, ones)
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

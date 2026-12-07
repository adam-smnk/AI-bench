"""Paged attention over a block-table KV cache, with the interface of vLLM's CPU
attention ops (``vllm._cpu_ops``): ``cpu_attn_reshape_and_cache``,
``cpu_attn_get_scheduler_metadata`` and ``cpu_attention_with_kv_cache``.

The cache layout is vLLM's ``vec`` ISA layout, for every ISA and dtype: in the
``[num_blocks, num_kv_heads, block_size, head_dim]`` caches, a block of a KV
head holds K column-major (``[head_dim, block_size]``) and V row-major
(``[block_size, head_dim]``), written by :func:`reshape_and_cache` and read by
:func:`attention_with_kv_cache`. Like vLLM's, K and V may be two views of one
tensor (``[..., 2 * block_size, D]`` split in two): the kernels then read the
one tensor through contiguous views at row offsets, so no strided view is
copied.

The scheduler metadata (:class:`AttentionPlan`) is built once per step from the
sequence lengths, as vLLM's is: work items of up to ``q_tile`` query tokens of one
request, all query heads of one KV head, and a range of KV blocks (a KV split,
if allowed). Attention runs in two phases of one kernel: (1) per work item, an
online softmax over its blocks into item-owned partial results; (2) per token
and head, the combination of its items (and the attention sink) into the
output.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import math
import threading

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

# Growth of a row maximum (in scaled logits) below which the stale maximum is
# kept: exponentials stay below e^8, well within f32 and bf16 range.
_RESCALE_THRESHOLD = 8.0  # (written as a literal in the kernels)
# Bounds of a row's KV window relative to its position: "unbounded".
_FAR = 1 << 30
# Work item fields (int32): request, query tokens [begin, end), KV length, KV
# position of the first query token, KV blocks [begin, end), window offsets.
_REQ, _QB, _QE, _KVL, _P0, _KB0, _KB1, _LO, _HI = range(9)
_FIELDS = 9


def _dot_nt(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b.T`` of ``[M, K]`` and ``[N, K]``; bf16 operands in AMX's VNNI
    layouts, ``[M, K/2, 2]`` and ``[K/2, N, 2]``."""
    if not vnni:
        return torch.einsum("mk,nk->mn", a, b)
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0), b.size(1) // 2, 2).permute(1, 0, 2)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _dot_nn(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b`` of ``[M, K]`` and ``[K, N]``, VNNI layouts as in ``_dot_nt``."""
    if not vnni:
        return torch.einsum("mk,kn->mn", a, b)
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0) // 2, 2, b.size(1)).permute(0, 2, 1)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _exp_bf16(x: Tensor) -> Tensor:
    """``exp(x)`` of f32 ``x <= _RESCALE_THRESHOLD`` at bf16's accuracy (the
    weights are rounded to bf16 for the AMX dot anyway): a cubic in ``x / 64``,
    squared six times; relative error below 8e-4 for ``|x| <= 8``. The clamp is
    past where the 64th power underflows, so masked scores weigh nothing."""
    y = torch.clamp(x, min=-96.0) * 0.015625
    p = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0)))
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    return p * p


ROWS_TARGET = 64  # rows per prefill work item (swept 32/64/128 on EMR: 64 best overall)
T_DOT = False  # dev switch (probe A/B): f32 QK as mk,kn over K^T
SPLIT_BALANCED = True  # dev switch (probe A/B): KV split chunks by the total work
SPLIT_MIN_BLOCKS = 2
SPLIT_MAX = 32
AMX_MIN_ROWS = 2  # dev switch (probe A/B): fewest rows per item for AMX dots
_FP8_KINDS = {"auto": 0, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 2}


def _fp8_decode(b: Tensor, kind: int) -> Tensor:
    """fp8 bytes (as int32) to f32: sign, exponent and mantissa moved into an f32's
    bits, scaled by 2^(127 - bias); subnormal bytes land on f32 subnormals, which the
    scale makes exact. e4m3fn's NaN bytes (0x7F, 0xFF) read as +-480."""
    if kind == 1:  # e4m3fn: bias 7, 3 mantissa bits
        bits = ((b & 0x80) << 24) | ((b & 0x7F) << 20)
        return bits.view(torch.float32) * 1.329227995784916e36  # 2^120
    bits = ((b & 0x80) << 24) | ((b & 0x7F) << 21)  # e5m2: bias 15, 2 mantissa bits
    return bits.view(torch.float32) * 5.192296858534828e33  # 2^112


def _fp8_encode(x: Tensor, kind: int) -> Tensor:
    """f32 to fp8 bytes (int32 0..255), rounded to nearest even as torch's casts,
    saturated at the largest finite value (vLLM's CPU quantization saturates; torch's
    e4m3fn cast gives NaN past 448). Integer arithmetic only: the dropped mantissa
    bits round up past half, and at half to even; a subnormal result is the full
    mantissa shifted right by 141 - e (e4m3) or 134 - e (e5m2), rounded the same way."""
    xi = x.view(torch.int32)
    sign = (xi >> 24) & 0x80
    ai = xi & 0x7FFFFFFF
    e = ai >> 23
    mant = (ai & 0x7FFFFF) | torch.where(e > 0, 0x800000, 0)
    if kind == 1:
        drop, rebias, min_e, top, sub_shift = 20, 120 << 3, 121, 0x7E, 141
    else:
        drop, rebias, min_e, top, sub_shift = 21, 112 << 2, 113, 0x7B, 134
    normal = ((ai + ((1 << (drop - 1)) - 1) + ((ai >> drop) & 1)) >> drop) - rebias
    shift = torch.clamp(sub_shift - e, min=1, max=31)
    subnormal = (mant + ((1 << (shift - 1)) - 1) + ((mant >> shift) & 1)) >> shift
    q = torch.where(e < min_e, subnormal, normal)
    return torch.clamp(q, max=top) | sign


def _paged_attention(
    q: Tensor,
    kc: Tensor,
    vc: Tensor,
    bt: Tensor,
    work: Tensor,
    tok: Tensor,
    slopes: Tensor,
    sinks: Tensor,
    out: Tensor,
    obuf: Tensor,
    mbuf: Tensor,
    lbuf: Tensor,
    scale: hl.constexpr,
    softcap: hl.constexpr,
    group: hl.constexpr,
    q_tile: hl.constexpr,
    nsplit: hl.constexpr,
    block: hl.constexpr,
    k_row0: hl.constexpr,
    v_row0: hl.constexpr,
    vnni: hl.constexpr,
    use_alibi: hl.constexpr,
    use_sink: hl.constexpr,
    fp8: hl.constexpr,
    k_scale: hl.constexpr,
    v_scale: hl.constexpr,
    k_cols: hl.constexpr,
    t_dot: hl.constexpr,
) -> Tensor:
    """``q`` is the query viewed ``[T * H, D]``; ``kc`` ``[NB, HK, RK, BS]`` holds a
    block's K transposed in rows ``k_row0...+D``, ``vc`` ``[NB, HK, RV, D]`` its V in
    rows ``v_row0...+BS``. Rows of a
    work item: token ``i``, head ``g`` of the item's KV head at ``i * group + g``;
    its partial result goes to ``obuf[w, hk]`` (normalized), ``mbuf``/``lbuf``
    (the softmax's maximum and sum). ``tok[t]`` = (first item, row) of token t."""
    _, D = q.shape
    T, H, _ = out.shape
    _, HK, _, _ = kc.shape
    W = work.size(0)
    hl.specialize(D)
    hl.specialize(H)
    BS = block
    rows = q_tile * group
    for w, hk in hl.grid([W, HK]):
        req = work[w, 0]
        qb = work[w, 1]
        qe = work[w, 2]
        kvl = work[w, 3]
        p0 = work[w, 4]
        kb0 = work[w, 5]
        kb1 = work[w, 6]
        lo = work[w, 7]
        hi = work[w, 8]
        ti = hl.arange(q_tile)
        gi = hl.arange(group)
        # Rows past the item's tokens read its last token: finite, never stored.
        tokens = torch.minimum(qb + ti, qe - 1)
        idx = (tokens[:, None] * H + (hk * group + gi)[None, :]).reshape(rows)
        if vnni:
            qt = q[idx, :]
        else:
            qt = q[idx, :].to(torch.float32)
        qpos = (p0 + ti)[:, None].expand(q_tile, group).reshape(rows)
        if use_alibi:
            slope = slopes[(hk * group + gi)[None, :].expand(q_tile, group).reshape(rows)]
        top = hl.full([rows], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([rows], dtype=torch.float32)
        acc = hl.zeros([rows, D], dtype=torch.float32)
        for j in hl.grid(kb0, kb1):
            blk = bt[req, j]
            if fp8 > 0 and not k_cols:
                kf = _fp8_decode(kc[blk, hk, k_row0 : k_row0 + BS, :].to(torch.int32), fp8) * k_scale
                vf = _fp8_decode(vc[blk, hk, v_row0 : v_row0 + BS, :].to(torch.int32), fp8) * v_scale
                if vnni:
                    kt = kf.to(q.dtype)
                    v = vf.to(q.dtype)
                else:
                    kt = kf
                    v = vf
            elif fp8 > 0:
                # fp8 bytes to f32 (times the scales), then the dots' type.
                kf = _fp8_decode(kc[blk, hk, k_row0 : k_row0 + D, :].to(torch.int32), fp8) * k_scale
                vf = _fp8_decode(vc[blk, hk, v_row0 : v_row0 + BS, :].to(torch.int32), fp8) * v_scale
                if vnni:
                    kt = kf.to(q.dtype)
                    v = vf.to(q.dtype)
                else:
                    kt = kf
                    v = vf
            elif not k_cols and vnni:
                kt = kc[blk, hk, k_row0 : k_row0 + BS, :]
                v = vc[blk, hk, v_row0 : v_row0 + BS, :]
            elif not k_cols:
                kt = kc[blk, hk, k_row0 : k_row0 + BS, :].to(torch.float32)
                v = vc[blk, hk, v_row0 : v_row0 + BS, :].to(torch.float32)
            elif vnni:
                kt = kc[blk, hk, k_row0 : k_row0 + D, :]
                v = vc[blk, hk, v_row0 : v_row0 + BS, :]
            else:
                kt = kc[blk, hk, k_row0 : k_row0 + D, :].to(torch.float32)
                v = vc[blk, hk, v_row0 : v_row0 + BS, :].to(torch.float32)
            s = hl.zeros([rows, BS], dtype=torch.float32)
            if k_cols:  # K blocks [D, BS]
                s = s + _dot_nn(qt, kt, vnni)
            elif t_dot:  # K blocks [BS, D], f32: as a product with K^T (dev switch)
                s = s + torch.einsum("mk,kn->mn", qt, kt.permute(1, 0))
            else:  # K blocks [BS, D]
                s = s + _dot_nt(qt, kt, vnni)
            s = s * scale
            if softcap > 0.0:
                s = softcap * torch.tanh(s * (1.0 / softcap))
            kpos = j * BS + hl.arange(BS)
            if use_alibi:
                s = s + slope[:, None] * (kpos[None, :] - qpos[:, None]).to(torch.float32)
            ok = (
                (kpos[None, :] >= (qpos + lo)[:, None])
                & (kpos[None, :] <= (qpos + hi)[:, None])
                & (kpos[None, :] < kvl)
            )
            s = torch.where(ok, s, -3.4028234663852886e38)
            maxima = torch.amax(s, dim=-1)
            # Not "> threshold": a NaN row must open this too.
            # _RESCALE_THRESHOLD as a literal: a module float is a run-time scalar
            # argument, which keeps the call off the native path.
            if torch.logical_not(torch.amax(maxima - top) <= 8.0):
                new_top = torch.maximum(top, maxima)
                alpha = torch.exp(top - new_top)
                total = total * alpha
                acc = acc * alpha[:, None]
                top = new_top
            x = s - top[:, None]
            if vnni:
                p = _exp_bf16(x)
                acc = acc + _dot_nn(p.to(q.dtype), v, vnni)
            else:
                p = torch.exp(x)
                acc = acc + _dot_nn(p, v, vnni)
            total = total + p.sum(-1)
        obuf[w, hk, :, :] = acc / (total[:, None] + 1.0e-37)
        mbuf[w, hk, :] = top
        lbuf[w, hk, :] = total
    hl.barrier()
    for t, h in hl.grid([T, H]):
        w0 = tok[t, 0]
        r = tok[t, 1] * group + h % group
        kh = h // group
        if nsplit == 1 and not use_sink:
            out[t, h, :] = obuf[w0, kh, r, :].to(out.dtype)
        else:
            mx = mbuf[w0, kh, r]
            if nsplit > 1:  # (an empty static_range fails in Helion's type propagation)
                for s in hl.static_range(1, nsplit):
                    mx = torch.maximum(mx, mbuf[w0 + s, kh, r])
            if use_sink:
                sink = sinks[h]
                mx = torch.maximum(mx, sink)
            num = hl.zeros([D], dtype=torch.float32)
            den = hl.zeros([], dtype=torch.float32)
            for s in hl.static_range(nsplit):
                wgt = lbuf[w0 + s, kh, r] * torch.exp(mbuf[w0 + s, kh, r] - mx)
                num = num + obuf[w0 + s, kh, r, :] * wgt
                den = den + wgt
            if use_sink:
                den = den + torch.exp(sink - mx)
            out[t, h, :] = (num / (den + 1.0e-37)).to(out.dtype)
    return out


def _write_rows(
    x: Tensor,
    cache: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    fp8: hl.constexpr,
    inv_scale: hl.constexpr,
) -> Tensor:
    """``cache[s // block, h, row0 + s % block, :] = x[t, h, :]`` for each token
    ``t`` with slot ``s = slots[t] >= 0``; tokens with a negative slot are
    skipped, as in vLLM."""
    T, HK, D = x.shape
    hl.specialize(D)
    for h, t in hl.grid([HK, T]):
        s = slots[t]
        if s >= 0:
            if fp8 > 0:
                q8 = _fp8_encode(x[t, h, :].to(torch.float32) * inv_scale, fp8)
                cache[s // block, h, row0 + s % block, :] = q8.to(cache.dtype)
            else:
                cache[s // block, h, row0 + s % block, :] = x[t, h, :].to(cache.dtype)
    return cache


def _write_cols(
    x: Tensor,
    cache_t: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    fp8: hl.constexpr,
    inv_scale: hl.constexpr,
) -> Tensor:
    """``cache_t[s // block, h, row0 + d, s % block] = x[t, h, d]``: ``x`` written
    transposed (column-major blocks), for each token with slot ``s = slots[t] >= 0``."""
    T, HK, D = x.shape
    hl.specialize(D)
    for h, t in hl.grid([HK, T]):
        s = slots[t]
        if s >= 0:
            if fp8 > 0:
                q8 = _fp8_encode(x[t, h, :].to(torch.float32) * inv_scale, fp8)
                cache_t[s // block, h, row0 : row0 + D, s % block] = q8.to(cache_t.dtype)
            else:
                cache_t[s // block, h, row0 : row0 + D, s % block] = x[t, h, :].to(cache_t.dtype)
    return cache_t


_ATTN_KERNELS: dict[tuple, helion.Kernel] = {}
_WRITE_KERNEL: list[helion.Kernel] = []
_WRITE_COLS_KERNEL: list[helion.Kernel] = []


def _attention_kernel() -> helion.Kernel:
    key = ()
    if key not in _ATTN_KERNELS:
        _ATTN_KERNELS[key] = helion.kernel(
            _paged_attention, backend="mlir", config=helion.Config(block_sizes=[])
        )
    return _ATTN_KERNELS[key]


def _write_kernel() -> helion.Kernel:
    if not _WRITE_KERNEL:
        _WRITE_KERNEL.append(
            helion.kernel(_write_rows, backend="mlir", config=helion.Config(block_sizes=[]))
        )
    return _WRITE_KERNEL[0]


def _write_cols_kernel() -> helion.Kernel:
    if not _WRITE_COLS_KERNEL:
        _WRITE_COLS_KERNEL.append(
            helion.kernel(_write_cols, backend="mlir", config=helion.Config(block_sizes=[]))
        )
    return _WRITE_COLS_KERNEL[0]


def _rows_view(cache: Tensor) -> tuple[Tensor, int] | None:
    """``cache`` ``[NB, HK, BS, D]`` as a row window of a contiguous ``[NB, HK, R, D]``
    tensor (itself if contiguous): that tensor and the window's first row."""
    nb, hk, bs, d = cache.shape
    if cache.is_contiguous():
        return cache, 0
    if cache.stride(3) == 1 and cache.stride(2) == d and cache.stride(1) % d == 0 \
            and cache.stride(0) == hk * cache.stride(1):
        rows = cache.stride(1) // d
        row0 = (cache.storage_offset() % cache.stride(1)) // d
        if (cache.storage_offset() % cache.stride(1)) % d == 0 and row0 + bs <= rows:
            first = cache.storage_offset() - row0 * d
            return cache.as_strided((nb, hk, rows, d), (hk * rows * d, rows * d, d, 1), first), row0
    return None


def _transposed_view(base: Tensor, row0: int, bs: int) -> tuple[Tensor, int] | None:
    """The contiguous ``[NB, HK, R, D]`` ``base`` read as ``[NB, HK, R * D / BS, BS]``,
    and the row where the block window at ``row0`` starts in it."""
    nb, hk, rows, d = base.shape
    if (rows * d) % bs or (row0 * d) % bs:
        return None
    return base.view(nb, hk, rows * d // bs, bs), row0 * d // bs


def _k_cols(isa: str) -> bool:
    """Whether the ISA's cache layout stores K blocks column-major (all but AMX)."""
    return isa != "amx"


def _cache_base(
    key_cache: Tensor, value_cache: Tensor, k_cols: bool
) -> tuple[Tensor, Tensor, int, int]:
    """Contiguous views to read K (transposed blocks ``[.., RK, BS]`` with
    ``k_cols``, else ``[.., RK, D]``) and V (``[.., RV, D]``) from, and the rows
    where a block's K and V start in them."""
    bs = key_cache.size(2)
    k = _rows_view(key_cache)
    v = _rows_view(value_cache)
    if not k_cols:
        if k is not None and v is not None:
            return k[0], v[0], k[1], v[1]
        return key_cache.contiguous(), value_cache.contiguous(), 0, 0
    if k is not None and v is not None:
        kt = _transposed_view(*k, bs)
        if kt is not None:
            return kt[0], v[0], kt[1], v[1]
    nb, hk, bs, d = key_cache.shape
    return key_cache.contiguous().view(nb, hk, d, bs), value_cache.contiguous(), 0, 0


def reshape_and_cache(
    key: Tensor,
    value: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    slot_mapping: Tensor,
    isa: str = "",
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_cache_dtype: str = "auto",
) -> None:
    """Writes ``key``/``value`` ``[T, HK, D]`` into the caches ``[NB, HK, BS, D]``
    at ``slot_mapping`` (vLLM's ``cpu_attn_reshape_and_cache``). The layout follows
    ``isa`` as vLLM's does: ``"amx"`` keeps K row-major (AMX reads it so), other
    ISAs store it column-major (vLLM's ``vec`` layout)."""
    if kv_cache_dtype not in _FP8_KINDS:
        raise NotImplementedError(f"kv_cache_dtype={kv_cache_dtype!r}")
    fp8 = _FP8_KINDS[kv_cache_dtype]
    if key.dim() != 3 or value.dim() != 3 or key_cache.dim() != 4 or value_cache.dim() != 4:
        raise ValueError("key/value must be [T, HK, D], caches [NB, HK, BS, D]")
    if fp8:
        if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
            raise ValueError("fp8 caches must be uint8")
        if not (k_scale > 0 and v_scale > 0):
            raise ValueError("k_scale and v_scale must be positive")
    elif key_cache.dtype != key.dtype or value_cache.dtype != value.dtype:
        raise ValueError("cache dtype must equal the key/value dtype for kv_cache_dtype='auto'")
    nb, hk, bs, d = key_cache.shape
    if key.shape[1:] != (hk, d) or value.shape != key.shape or value_cache.shape != key_cache.shape:
        raise ValueError("shapes of key, value and the caches don't match")
    slots = slot_mapping.to(torch.int64).contiguous()
    kq = (hl.constexpr(fp8), hl.constexpr(1.0 / float(k_scale) if fp8 else 1.0))
    vq = (hl.constexpr(fp8), hl.constexpr(1.0 / float(v_scale) if fp8 else 1.0))
    # Row windows of contiguous tensors are written in place (a strided view would be
    # copied in and out whole); other views go through a contiguous copy.
    k = _rows_view(key_cache)
    if not _k_cols(isa):
        if k is not None:
            _write_kernel()(key, k[0], slots, hl.constexpr(bs), hl.constexpr(k[1]), *kq)
        else:
            tmp = key_cache.contiguous()
            _write_kernel()(key, tmp, slots, hl.constexpr(bs), hl.constexpr(0), *kq)
            key_cache.copy_(tmp)
    else:
        kt = _transposed_view(*k, bs) if k is not None else None
        if kt is not None:
            _write_cols_kernel()(key, kt[0], slots, hl.constexpr(bs), hl.constexpr(kt[1]), *kq)
        else:
            tmp = key_cache.contiguous()
            _write_cols_kernel()(
                key, tmp.view(nb, hk, d, bs), slots, hl.constexpr(bs), hl.constexpr(0), *kq
            )
            key_cache.copy_(tmp)
    v = _rows_view(value_cache)
    if v is not None:
        _write_kernel()(value, v[0], slots, hl.constexpr(bs), hl.constexpr(v[1]), *vq)
    else:
        tmp = value_cache.contiguous()
        _write_kernel()(value, tmp, slots, hl.constexpr(bs), hl.constexpr(0), *vq)
        value_cache.copy_(tmp)


@dataclass
class AttentionPlan:
    """The scheduler metadata of one step (vLLM's ``get_scheduler_metadata``):
    the work items and each token's items; built once, used by every layer."""

    num_heads: int
    num_kv_heads: int
    head_dim: int
    num_tokens: int
    causal: bool
    window: int
    q_tile: int
    nsplit: int
    work: Tensor
    tok: Tensor
    isa: str = ""
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    buffers: dict = field(default_factory=dict, repr=False)


_THREADS = None


def _threads() -> int:
    return torch.get_num_threads()


def _q_tile(max_q: int, group: int) -> int:
    """Query tokens per work item: one for decode; else enough for ROWS_TARGET
    rows (tokens x heads of a group), a power of two."""
    if max_q <= 1:
        return 1
    tile = max(1, ROWS_TARGET // group)
    tile = 1 << (tile - 1).bit_length() if tile & (tile - 1) else tile
    return min(tile, 1 << (max_q - 1).bit_length())


def get_scheduler_metadata(
    num_reqs: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    seq_lens: Tensor,
    dtype: torch.dtype,
    query_start_loc: Tensor,
    causal: bool,
    sliding_window_size: int,
    isa: str = "",
    enable_kv_split: bool = True,
    dynamic_causal: Tensor | None = None,
    kv_cache_dtype: str = "auto",
    block_size: int | None = None,
) -> AttentionPlan:
    """Work items for :func:`attention_with_kv_cache`. ``block_size`` is the
    cache's (vLLM's metadata doesn't know it; without it the plan is made at the
    first call, once)."""
    if num_heads % num_kv_heads:
        raise ValueError("num_heads must be a multiple of num_kv_heads")
    qsl = [int(x) for x in query_start_loc[: num_reqs + 1].tolist()]
    kvl = [int(x) for x in seq_lens[:num_reqs].tolist()]
    flags = (
        [bool(x) for x in dynamic_causal[:num_reqs].tolist()]
        if dynamic_causal is not None
        else [causal] * num_reqs
    )
    plan = AttentionPlan(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_tokens=qsl[-1] if qsl else 0,
        causal=causal,
        window=sliding_window_size,
        q_tile=1,
        nsplit=1,
        work=torch.empty(0, _FIELDS, dtype=torch.int32),
        tok=torch.empty(0, 2, dtype=torch.int32),
        isa=isa,
    )
    plan.buffers["spec"] = (qsl, kvl, flags, enable_kv_split)
    if block_size is not None:
        _plan_items(plan, block_size)
    return plan


def _plan_items(plan: AttentionPlan, block_size: int) -> None:
    qsl, kvl, flags, split = plan.buffers["spec"]
    group = plan.num_heads // plan.num_kv_heads
    qlens = [b - a for a, b in zip(qsl, qsl[1:])]
    q_tile = _q_tile(max(qlens, default=0), group)
    window = plan.window
    tiles = []
    for r, (ql, kl, causal) in enumerate(zip(qlens, kvl, flags)):
        lo_off = -(window - 1) if window > 0 else -_FAR
        hi_off = 0 if causal else (window - 1 if window > 0 else _FAR)
        for b in range(0, ql, q_tile):
            qe = min(ql, b + q_tile)
            p_first, p_last = kl - ql + b, kl - ql + qe - 1
            lo = max(0, p_first + lo_off)
            hi = min(kl, p_last + hi_off + 1)
            kb0, kb1 = (lo // block_size, -(-hi // block_size)) if hi > lo else (0, 0)
            tiles.append((r, qsl[r] + b, qsl[r] + qe, kl, p_first, kb0, kb1, lo_off, hi_off))
    nsplit = 1
    if split and tiles:
        longest = max(t[_KB1] - t[_KB0] for t in tiles)
        if SPLIT_BALANCED:
            # Chunks of about (all blocks of all items) / threads, at least
            # SPLIT_MIN_BLOCKS: the longest item then takes about one share.
            total = sum(t[_KB1] - t[_KB0] for t in tiles) * plan.num_kv_heads
            chunk = max(SPLIT_MIN_BLOCKS, -(-total // _threads()))
            nsplit = max(1, min(-(-longest // chunk), SPLIT_MAX))
        else:
            # Enough items for two per thread, chunks of at least 4 blocks.
            items = len(tiles) * plan.num_kv_heads
            want = -(-2 * _threads() // items)
            nsplit = max(1, min(want, longest // 4, 16))
    work, tok = [], []
    for t in tiles:
        first = len(work)
        nblk = t[_KB1] - t[_KB0]
        per = -(-nblk // nsplit) if nblk else 0
        for s in range(nsplit):
            b0 = min(t[_KB1], t[_KB0] + s * per)
            b1 = min(t[_KB1], t[_KB0] + (s + 1) * per)
            work.append((*t[:_KB0], b0, b1, *t[_KB1 + 1 :]))
        for i in range(t[_QE] - t[_QB]):
            tok.append((first, i))
    plan.q_tile = q_tile
    plan.nsplit = nsplit
    plan.work = torch.tensor(work, dtype=torch.int32).reshape(-1, _FIELDS)
    plan.tok = torch.tensor(tok, dtype=torch.int32).reshape(-1, 2)
    plan.buffers["block_size"] = block_size


def _scratch(plan: AttentionPlan, dtype: torch.dtype) -> tuple[Tensor, Tensor, Tensor]:
    rows = plan.q_tile * (plan.num_heads // plan.num_kv_heads)
    w, hk, d = plan.work.shape[0], plan.num_kv_heads, plan.head_dim
    key = ("scratch",)
    if key not in plan.buffers:
        with torch.inference_mode(False):
            plan.buffers[key] = (
                torch.empty(w, hk, rows, d, dtype=torch.float32),
                torch.empty(w, hk, rows, dtype=torch.float32),
                torch.empty(w, hk, rows, dtype=torch.float32),
            )
    return plan.buffers[key]


_DUMMY: dict[torch.dtype, Tensor] = {}


def _dummy(dtype: torch.dtype) -> Tensor:
    if dtype not in _DUMMY:
        with torch.inference_mode(False):
            _DUMMY[dtype] = torch.zeros(1, dtype=dtype)
    return _DUMMY[dtype]


def attention_with_kv_cache(
    query: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    output: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    scale: float,
    causal: bool,
    alibi_slopes: Tensor | None,
    sliding_window: int,
    block_table: Tensor,
    softcap: float,
    scheduler_metadata: AttentionPlan,
    s_aux: Tensor | None,
    dynamic_causal: Tensor | None = None,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    kv_cache_dtype: str = "auto",
) -> None:
    """vLLM's ``cpu_attention_with_kv_cache``: writes ``output`` ``[T, H, D]``.
    ``query_start_loc``, ``seq_lens``, ``causal``, ``sliding_window`` and
    ``dynamic_causal`` must be those the plan was made from (they are its)."""
    plan = scheduler_metadata
    if not isinstance(plan, AttentionPlan):
        raise TypeError("scheduler_metadata must come from get_scheduler_metadata")
    if kv_cache_dtype not in _FP8_KINDS:
        raise NotImplementedError(f"kv_cache_dtype={kv_cache_dtype!r}")
    fp8 = _FP8_KINDS[kv_cache_dtype]
    t, h, d = query.shape
    nb, hk, bs, d2 = key_cache.shape
    if (h, hk, d, t) != (plan.num_heads, plan.num_kv_heads, plan.head_dim, plan.num_tokens):
        raise ValueError("query/cache shapes don't match the scheduler metadata")
    if d2 != d or value_cache.shape != key_cache.shape or output.shape != query.shape:
        raise ValueError("cache/output shapes don't match the query")
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"unsupported query dtype {query.dtype}")
    cache_dtype = torch.uint8 if fp8 else query.dtype
    if key_cache.dtype != cache_dtype or value_cache.dtype != cache_dtype or output.dtype != query.dtype:
        raise TypeError("cache dtypes must be the query's (uint8 for fp8) and the output's the query's")
    if fp8 and not (k_scale > 0 and v_scale > 0):
        raise ValueError("k_scale and v_scale must be positive")
    if query.stride(2) != 1:
        raise ValueError("query's last dim must be contiguous")
    if t == 0:
        return
    with plan.lock:
        if plan.buffers.get("block_size") != bs:
            _plan_items(plan, bs)
        obuf, mbuf, lbuf = _scratch(plan, query.dtype)
        k_cols = _k_cols(plan.isa)
        kc, vc, k_row0, v_row0 = _cache_base(key_cache, value_cache, k_cols)
        q2 = query.reshape(t * h, d)
        # AMX (bf16, VNNI) dots for the amx ISA, for items of 2 rows or more: one row
        # lowers to slow code (5x the time of 4 rows; f32 vector dots are faster).
        rows = plan.q_tile * (h // hk)
        vnni = (
            plan.isa == "amx" and query.dtype == torch.bfloat16 and d % 2 == 0 and bs % 2 == 0
            and rows >= AMX_MIN_ROWS
        )
        use_alibi = alibi_slopes is not None
        use_sink = s_aux is not None
        slopes = alibi_slopes.to(torch.float32).contiguous() if use_alibi else _dummy(torch.float32)
        # f32 sinks: [H], converted per call (a 0-dim cast in the kernel fails).
        sinks = s_aux.to(torch.float32).contiguous() if use_sink else _dummy(torch.float32)
        out = output if output.is_contiguous() else torch.empty_like(output)
        _attention_kernel()(
            q2,
            kc,
            vc,
            block_table.to(torch.int32),
            plan.work,
            plan.tok,
            slopes,
            sinks,
            out,
            obuf,
            mbuf,
            lbuf,
            hl.constexpr(float(scale)),
            hl.constexpr(float(softcap) if softcap else 0.0),
            hl.constexpr(h // hk),
            hl.constexpr(plan.q_tile),
            hl.constexpr(plan.nsplit),
            hl.constexpr(bs),
            hl.constexpr(k_row0),
            hl.constexpr(v_row0),
            hl.constexpr(vnni),
            hl.constexpr(use_alibi),
            hl.constexpr(use_sink),
            hl.constexpr(fp8),
            hl.constexpr(float(k_scale) if fp8 else 1.0),
            hl.constexpr(float(v_scale) if fp8 else 1.0),
            hl.constexpr(k_cols),
            hl.constexpr(T_DOT and not vnni and not k_cols),
        )
        if out is not output:
            output.copy_(out)

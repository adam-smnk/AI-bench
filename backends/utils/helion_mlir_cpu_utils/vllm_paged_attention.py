"""Paged attention over a block-table KV cache, with the interface of vLLM's CPU
attention ops (``vllm._cpu_ops``): ``cpu_attn_reshape_and_cache``,
``cpu_attn_get_scheduler_metadata`` and ``cpu_attention_with_kv_cache``.

The cache layout follows vLLM's per ISA: in the ``[num_blocks, num_kv_heads,
block_size, head_dim]`` caches, a bf16 block of the ``amx`` ISA holds K and V in
AMX's VNNI layouts (``[head_dim/2, block_size, 2]`` and ``[block_size/2,
head_dim, 2]``), which the dots read as stored; other blocks hold V row-major
(``[block_size, head_dim]``) and K row-major for ``amx``, column-major
(``[head_dim, block_size]``) for the other ISAs. They are written by
:func:`reshape_and_cache` and read by :func:`attention_with_kv_cache`. Like
vLLM's, K and V may be two views of one tensor (``[..., 2 * block_size, D]``
split in two): the kernels then read the one tensor through contiguous views at
row offsets, so no strided view is copied. Large blocks are walked in
sub-blocks.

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
import functools
import threading
from typing import Callable

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import numpy as np
import torch
from torch import Tensor

from .kernels import omp_threads
from .linear import drop_held_inputs
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import IndexRangeError
from .vllm_prepared import Prepared
from .vllm_prepared import constant

# Bounds of a row's KV window relative to its position: "unbounded".
_FAR = 1 << 30
# Work item fields (int32): request, query tokens [begin, end), KV length, KV
# position of the first query token, KV blocks [begin, end), window offsets,
# 1 where a decode item stores its token's output itself (no KV splits).
_REQ, _QB, _QE, _KVL, _P0, _KB0, _KB1, _LO, _HI, _DIRECT = range(10)
_FIELDS = 10


def _dot_nt(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b.T`` of ``[M, K]`` and ``[N, K]``; bf16 operands in AMX's VNNI
    layouts, ``[M, K/2, 2]`` and ``[K/2, N, 2]``. Plain dots as ``torch.matmul``:
    Helion's Triton code generation of a 2-D einsum fails below 16 rows."""
    if not vnni:
        return torch.matmul(a, b.permute(1, 0))
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0), b.size(1) // 2, 2).permute(1, 0, 2)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _dot_nn(a: Tensor, b: Tensor, vnni: bool) -> Tensor:
    """``a @ b`` of ``[M, K]`` and ``[K, N]``, VNNI layouts as in ``_dot_nt``."""
    if not vnni:
        return torch.matmul(a, b)
    a3 = a.reshape(a.size(0), a.size(1) // 2, 2)
    b3 = b.reshape(b.size(0) // 2, 2, b.size(1)).permute(0, 2, 1)
    return torch.einsum("mcv,cnv->mn", a3, b3)


def _exp_bf16(x: Tensor) -> Tensor:
    """``exp(x)`` of f32 ``x <= 0`` at bf16's accuracy (the weights are rounded
    to bf16 for the AMX dot anyway): a cubic in ``x / 64``, squared six times;
    relative error below 8e-4 for ``x >= -8``. Exactly 0
    below -73, so masked scores weigh nothing, and no product on the way is
    ever denormal: x86 takes a slow microcode assist for each vector with one
    (a causal mask has them in most of a prompt's blocks)."""
    y = torch.clamp(x, min=-73.0) * 0.015625
    p = 1.0 + y * (1.0 + y * (0.5 + y * (1.0 / 6.0)))
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    p = p * p
    return torch.where(x < -73.0, 0.0, p * p)


def _masked_scores(
    s: Tensor, kpos: Tensor, qpos: Tensor, lo: Tensor, hi: Tensor, kvl: Tensor
) -> Tensor:
    """Scores outside a row's window ``[qpos + lo, qpos + hi]`` or past the KV
    length at f32's lowest."""
    ok = (
        (kpos[None, :] >= (qpos + lo)[:, None])
        & (kpos[None, :] <= (qpos + hi)[:, None])
        & (kpos[None, :] < kvl)
    )
    return torch.where(ok, s, -3.4028234663852886e38)


def _rescaled(
    top: Tensor, maxima: Tensor, total: Tensor, acc: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """The rows' maxima with a block's ``maxima`` added, and their running sums of
    weights and of weighted values relative to the new ones."""
    new_top = torch.maximum(top, maxima)
    alpha = torch.exp(top - new_top)
    return new_top, total * alpha, acc * alpha.unsqueeze(1)


# Hand-picked configs (CPU, picked on a 2-socket EMR node):
# Rows (query tokens x heads of a group) per prefill work item. Fewer rows spend
# the per-block K/V loads and AMX packing on fewer rows; more leave threads idle
# on short prompts. 64 balances the two over the prefill and mixed batches; a
# step with fewer than ROWS_SMALL_ITEMS items per thread at 64 rows takes
# ROWS_SMALL rows (more items for the threads: prompts up to ~1K tokens).
ROWS_TARGET = 64
ROWS_SMALL = 32
ROWS_SMALL_ITEMS = 2
# KV split (if allowed): each query tile's blocks go in splits of about
# (all blocks x KV heads) / (threads x SPLIT_PER_THREAD), so long requests get
# more splits and the balanced order (_grid_order) has a few items of about
# equal size per thread. At least SPLIT_MIN_BLOCKS per split, so a split's
# fixed cost (loading its queries, writing a partial result) is spread over
# more than one block, but one where the threads are enough for every block; at
# most SPLIT_MAX splits. Combining them is a phase of its own. In a decode step
# it takes about as long as the scores and values of SPLIT_COST KV tokens
# (measured with 128-token blocks), so such a step splits only where that takes
# more than these off the busiest thread.
SPLIT_MIN_BLOCKS = 2
SPLIT_PER_THREAD = 3
SPLIT_MAX = 32
SPLIT_COST = 128
# Fewest rows per item for AMX (bf16 VNNI) dots: a one-row item lowers to slow
# AMX code (decode with one query head per KV head), so such items use f32 vector dots.
AMX_MIN_ROWS = 2
# Cache blocks larger than this are walked in sub-blocks (the largest divisor of
# the block size up to SUB_BLOCK, a multiple of 16): a block's scores are one
# [rows, block] tile, and the lowering's time grows with the tile.
SUB_BLOCK_MAX = 512
SUB_BLOCK = 128
_FP8_KINDS = {"auto": 0, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 2}
# Block layouts of the caches (see _write): rows; transposed (vLLM's vec layout
# of K); AMX's VNNI layouts of K and V.
_ROWS, _COLS, _VNNI_K, _VNNI_V = 0, 1, 2, 3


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
    order: Tensor,
    slopes: Tensor,
    sinks: Tensor,
    out: Tensor,
    obuf: Tensor,
    mbuf: Tensor,
    lbuf: Tensor,
    qsl: Tensor,
    seqs: Tensor,
    scale: hl.constexpr,
    softcap: hl.constexpr,
    group: hl.constexpr,
    q_tile: hl.constexpr,
    block: hl.constexpr,
    nsub: hl.constexpr,
    k_row0: hl.constexpr,
    v_row0: hl.constexpr,
    vnni: hl.constexpr,
    use_alibi: hl.constexpr,
    use_sink: hl.constexpr,
    fp8: hl.constexpr,
    k_scale: hl.constexpr,
    v_scale: hl.constexpr,
    k_cols: hl.constexpr,
    vnni_cache: hl.constexpr,
    kv_heads: hl.constexpr,
    row_stride: hl.constexpr,
) -> None:
    """``q`` is the query viewed ``[T * H, D]``. ``kc`` holds a block's K: with
    ``k_cols`` transposed (``[NB, HK, RK, BS]``, rows ``k_row0...+D``), else row-major
    (``[NB, HK, RK, D]``, rows ``k_row0...+BS``); ``vc`` ``[NB, HK, RV, D]`` its V in
    rows ``v_row0...+BS``. With ``nsub > 1`` a cache block is walked as ``nsub``
    sub-blocks of ``block`` rows: the views then split the block dim
    (``kc`` ``[NB, HK, RK, nsub, block]`` with ``k_cols``, else ``[NB, HK, RK / block,
    block, D]``; ``vc`` ``[NB, HK, RV / block, block, D]``), ``k_row0``/``v_row0``
    count sub-blocks in the row-major views, and the work items' block ranges
    count sub-blocks. Phase 1 runs over ``order``'s rows (work item, KV head), an order
    that balances OpenMP's static chunks (see :func:`_grid_order`). Rows of a work item: token ``i``, head ``g`` of the item's KV head at ``i * group + g``;
    its partial result goes to ``obuf``'s rows ``(w * HK + hk) * rows...`` (normalized), ``mbuf``/``lbuf``
    (the softmax's maximum and sum). ``tok[t]`` = (first item, row, items) of token t: its items are
    consecutive (KV splits), their count a value, so it needs no compile of its own. ``out`` is the
    output viewed ``[T * H, D]`` (written in place, not returned: the native
    call then takes the caller's ``[T, H, D]`` output as is). Items whose ``work`` column ``_DIRECT`` is set (no KV splits, a
    whole query tile) store into ``out`` directly, and ``tok`` lists the other tokens only (one
    dummy row whose item count is 0 if none: phase 2's programs then do nothing).
    With ``vnni_cache`` the blocks are stored in AMX's VNNI layouts: ``kc``
    ``[NB, HK, RK, 2 BS]`` holds a block's K (``[D/2, BS, 2]``) in rows
    ``k_row0...+D/2``, ``vc`` ``[NB, HK, RV, 2 D]`` its V (``[BS/2, D, 2]``) in
    rows ``v_row0...+BS/2``. The caches are passed flat over (block, KV head), and the
    partial results over (item, KV head, row): ``kc[b * HK + h]`` is block ``b``'s K of KV
    head ``h`` (one index, as Helion's Triton code generation needs with ``h`` read
    from ``order``)."""
    _, D = q.shape
    G = group
    HK = kv_heads
    H = HK * G
    NG = order.size(0)
    hl.specialize(D)
    hl.specialize(out.size(1))
    # Runtime sizes: the token count (out, tok; q has T * H rows, read by
    # index), the work items (work and the partial results, tied) and the
    # block table's two dims. The caches and the rest are fixed.
    hl.specialize(kc.size(0))
    hl.specialize(kc.size(1))
    hl.specialize(kc.size(2))
    hl.specialize(kc.size(-1))  # the sub-block views' fourth dim
    hl.specialize(vc.size(0))
    hl.specialize(vc.size(1))
    hl.specialize(vc.size(2))
    hl.specialize(vc.size(-1))
    hl.specialize(work.size(1))
    hl.specialize(tok.size(1))
    hl.specialize(order.size(1))
    hl.specialize(slopes.size(0))
    hl.specialize(sinks.size(0))
    hl.specialize(obuf.size(1))
    BS = block
    rows = q_tile * group
    # The partial results' row stride per (item, KV head), _row_stride(rows): a
    # power of two, as Helion's Triton code pads an arange to one (its padded
    # rows then stay in the item's own rows).
    stride = row_stride
    for g in hl.grid(NG):
        w = order[g, 0]
        hk = order[g, 1]
        # (No size ties of the partial results to W * HK: a size computed from
        # others keeps the call off the native path.)
        req = work[w, 0]
        qb = work[w, 1]
        qe = work[w, 2]
        # The KV length and the first query's position from the step's tensors
        # (not the work row): a plan stays valid while its block ranges do.
        kvl = seqs[req]
        p0 = kvl - qsl[req + 1] + qb
        kb0 = work[w, 5]
        kb1 = work[w, 6]
        lo = work[w, 7]
        hi = work[w, 8]
        # Row i: token i // group of the item, head i % group of its KV head.
        ri = hl.arange(rows)
        ti = ri // group
        gi = ri % group
        # Rows past the item's tokens read its last token: finite, never stored.
        tokens = torch.minimum(qb + ti, qe - 1)
        idx = tokens * H + hk * group + gi
        if vnni:
            qt = q[idx, :]
        else:
            qt = q[idx, :].to(torch.float32)
        qpos = p0 + ti
        if use_alibi:
            slope = slopes[hk * group + gi]
        top = hl.full([rows], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([rows], dtype=torch.float32)
        acc = hl.zeros([rows, D], dtype=torch.float32)
        for j in hl.grid(kb0, kb1):
            # j counts walked blocks of BS rows: cache blocks, or nsub sub-blocks of one.
            if vnni_cache:
                blk = bt[req, j]
                # Rows of the blocks as 2-D tiles, then their VNNI shapes.
                kp = kc[blk * HK + hk, k_row0 : k_row0 + D // 2, :].reshape(
                    D // 2, BS, 2
                )
                vp = vc[blk * HK + hk, v_row0 : v_row0 + BS // 2, :].reshape(
                    BS // 2, D, 2
                )
                s = hl.zeros([rows, BS], dtype=torch.float32)
                if vnni:
                    s = s + torch.einsum("mcv,cnv->mn", qt.reshape(rows, D // 2, 2), kp)
                else:
                    # One row: products summed over the outer dim first, so the
                    # sums run along the stored rows ([BS, 2] each).
                    q2 = qt.reshape(D // 2, 2)
                    s2 = (kp.to(torch.float32) * q2[:, None, :]).sum(0)
                    s = s + s2.sum(-1)[None, :]
            elif nsub > 1:
                blk = bt[req, j // nsub]
                sb = j % nsub
                if k_cols:
                    kraw = kc[blk * HK + hk, k_row0 : k_row0 + D, sb, :]
                else:
                    kraw = kc[blk * HK + hk, k_row0 + sb, :, :]
                vraw = vc[blk * HK + hk, v_row0 + sb, :, :]
            else:
                blk = bt[req, j]
                if k_cols:
                    kraw = kc[blk * HK + hk, k_row0 : k_row0 + D, :]
                else:
                    kraw = kc[blk * HK + hk, k_row0 : k_row0 + BS, :]
                vraw = vc[blk * HK + hk, v_row0 : v_row0 + BS, :]
            if vnni_cache:
                pass
            elif fp8 > 0:
                # fp8 bytes to f32 (times the scales), then the dots' type. Column-major
                # K is decoded as [BS, D] (a transposed read): the backend unrolls the
                # decode of a [D, BS] tile element by element (compile time grows with D).
                if k_cols:
                    kf = _fp8_decode(kraw.permute(1, 0).to(torch.int32), fp8) * k_scale
                else:
                    kf = _fp8_decode(kraw.to(torch.int32), fp8) * k_scale
                vf = _fp8_decode(vraw.to(torch.int32), fp8) * v_scale
                if vnni:
                    kt = kf.to(q.dtype)
                    v = vf.to(q.dtype)
                else:
                    kt = kf
                    v = vf
            elif vnni:
                kt = kraw
                v = vraw
            else:
                kt = kraw.to(torch.float32)
                v = vraw.to(torch.float32)
            if not vnni_cache:
                s = hl.zeros([rows, BS], dtype=torch.float32)
                if k_cols and fp8 == 0:  # K blocks [D, BS]
                    s = s + _dot_nn(qt, kt, vnni)
                else:  # K blocks [BS, D] (fp8 decoded as such)
                    s = s + _dot_nt(qt, kt, vnni)
            s = s * scale
            if softcap > 0.0:
                s = softcap * torch.tanh(s * (1.0 / softcap))
            kpos = j * BS + hl.arange(BS)
            if use_alibi:
                s = s + slope[:, None] * (kpos[None, :] - qpos[:, None]).to(
                    torch.float32
                )
            s = _masked_scores(s, kpos, qpos, lo, hi, kvl)
            maxima = torch.amax(s, dim=-1)
            # At every new maximum, so a row's largest weight is exp(0) = 1, which
            # bf16 holds exactly: against an older maximum it would be rounded, and
            # the result's error grow with the blocks of an item.
            # Not "> 0": a NaN row must open this too.
            if torch.logical_not(torch.amax(maxima - top) <= 0.0):
                # (Not unpacked: Helion takes that for no assignment in an ``if``.)
                scaled = _rescaled(top, maxima, total, acc)
                top = scaled[0]
                total = scaled[1]
                acc = scaled[2]
            x = s - top[:, None]
            if vnni_cache and vnni:
                p = _exp_bf16(x)
                p3 = p.to(q.dtype).reshape(rows, BS // 2, 2)
                acc = acc + torch.einsum("mcv,cnv->mn", p3, vp)
            elif vnni_cache:  # one row, as the scores above
                p = torch.exp(x)
                p2 = p.reshape(BS // 2, 2)
                o2 = (vp.to(torch.float32) * p2[:, None, :]).sum(0)
                acc = acc + o2.sum(-1)[None, :]
            elif vnni:
                p = _exp_bf16(x)
                acc = acc + _dot_nn(p.to(q.dtype), v, vnni)
            else:
                p = torch.exp(x)
                acc = acc + _dot_nn(p, v, vnni)
            total = total + p.sum(-1)
        pr = (w * HK + hk) * stride + ri  # the item's rows of the partial results
        if not use_sink:
            # (_DIRECT as a literal: a module number is a run-time scalar argument,
            # which keeps the call off the native path.)
            if work[w, 9] == 1:
                # A whole tile without KV splits: its rows stored as they are (rows
                # idx of the output, as of the query; phase 2 skips its tokens).
                # Only for a power-of-two row count (the plan's): Helion's Triton
                # code pads an arange to one, and padded rows would land on real
                # rows of the output.
                out[idx, :] = (acc / (total[:, None] + 1.0e-37)).to(out.dtype)
            else:
                obuf[pr, :] = acc / (total[:, None] + 1.0e-37)
                mbuf[pr] = top
                lbuf[pr] = total
        else:
            obuf[pr, :] = acc / (total[:, None] + 1.0e-37)
            mbuf[pr] = top
            lbuf[pr] = total
    hl.barrier()
    for t, kh, g in hl.grid([tok.size(0), HK, G]):
        h = kh * group + g
        w0 = tok[t, 0]
        r = tok[t, 1] * group + g
        row = (work[w0, 1] + tok[t, 1]) * H + h  # the token's output row (_QB + row)
        ns = tok[t, 2]  # the token's items (KV splits), a value: no compile per count
        # (ns 0: a dummy row, of direct stores or of the compile's priming call)
        if use_sink and ns > 0:
            mx = mbuf[(w0 * HK + kh) * stride + r]
            for s in hl.grid(1, ns):
                mx = torch.maximum(mx, mbuf[((w0 + s) * HK + kh) * stride + r])
            sink = sinks[h]
            mx = torch.maximum(mx, sink)
            num = hl.zeros([D], dtype=torch.float32)
            den = hl.zeros([], dtype=torch.float32)
            for s2 in hl.grid(ns):
                wgt = lbuf[((w0 + s2) * HK + kh) * stride + r] * torch.exp(
                    mbuf[((w0 + s2) * HK + kh) * stride + r] - mx
                )
                num = num + obuf[((w0 + s2) * HK + kh) * stride + r, :] * wgt
                den = den + wgt
            den = den + torch.exp(sink - mx)
            out[row, :] = (num / (den + 1.0e-37)).to(out.dtype)
        elif use_sink:
            pass
        elif ns == 1:
            out[row, :] = obuf[(w0 * HK + kh) * stride + r, :].to(out.dtype)
        elif ns > 1:
            mx = mbuf[(w0 * HK + kh) * stride + r]
            for s in hl.grid(1, ns):
                mx = torch.maximum(mx, mbuf[((w0 + s) * HK + kh) * stride + r])
            num = hl.zeros([D], dtype=torch.float32)
            den = hl.zeros([], dtype=torch.float32)
            for s2 in hl.grid(ns):
                wgt = lbuf[((w0 + s2) * HK + kh) * stride + r] * torch.exp(
                    mbuf[((w0 + s2) * HK + kh) * stride + r] - mx
                )
                num = num + obuf[((w0 + s2) * HK + kh) * stride + r, :] * wgt
                den = den + wgt
            out[row, :] = (num / (den + 1.0e-37)).to(out.dtype)


def _write(
    x: Tensor,
    cache: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    kind: hl.constexpr,
    fp8: hl.constexpr,
    inv_scale: hl.constexpr,
) -> Tensor:
    """Each token ``t`` with slot ``s = slots[t] >= 0`` (negative slots are skipped,
    as in vLLM) into row ``s % block`` of block ``s // block`` of one cache, by
    ``kind``: ``_ROWS``: ``cache`` ``[NB, HK, R, D]``, rows at ``row0``; ``_COLS``:
    transposed, ``[NB, HK, R, BS]``, rows ``row0...+D``; ``_VNNI_K``: ``[D/2, 2]``
    columns of rows of ``2 BS`` (``[NB, HK, R * 2 BS]``) from row ``row0``;
    ``_VNNI_V``: every other element of a row pair (``[NB, HK, R, 2 D]``) at
    ``row0``. fp8 caches take ``x * inv_scale`` as fp8
    bytes. (K and V are written by two calls: they may share one tensor.)"""
    T, HK, D = x.shape
    hl.specialize(D)
    hl.specialize(HK)
    hl.specialize(cache.size(0))
    hl.specialize(cache.size(1))
    hl.specialize(cache.size(2))
    hl.specialize(cache.size(-1))  # (VNNI K's view has three dims)
    for h, t in hl.grid([HK, T]):
        torch._check(slots.size(0) == T)
        s = slots[t]
        # (Slots past the cache skipped too: repeated calls skip the host check.)
        if (s >= 0) & (s < cache.size(0) * block):
            b = s // block
            r = s % block
            # kind as literals (module constants would be run-time arguments):
            # 1 _COLS, 2 _VNNI_K, 3 _VNNI_V, else _ROWS.
            if kind == 2:
                # Pairs of elements down rows of 2 BS ([NB, HK, R * 2 BS] view).
                d = hl.arange(D)
                at = (row0 + d // 2) * (2 * block) + 2 * r + d % 2
                cache[b, h, at] = x[t, h, :].to(cache.dtype)
            elif kind == 3:
                # Every other element of a row pair ([NB, HK, R, 2 D] view).
                lanes = 2 * hl.arange(D) + r % 2
                cache[b, h, row0 + r // 2, lanes] = x[t, h, :].to(cache.dtype)
            elif kind == 1:
                # Element by element: Helion's Triton code generation takes no
                # store of a vector between two scalar indices.
                for d in hl.grid(D):
                    if fp8 > 0:
                        v = x[t, h, d].to(torch.float32) * inv_scale
                        cache[b, h, row0 + d, r] = _fp8_encode(v, fp8).to(cache.dtype)
                    else:
                        cache[b, h, row0 + d, r] = x[t, h, d].to(cache.dtype)
            elif fp8 > 0:
                q8 = _fp8_encode(x[t, h, :].to(torch.float32) * inv_scale, fp8)
                cache[b, h, row0 + r, :] = q8.to(cache.dtype)
            else:
                cache[b, h, row0 + r, :] = x[t, h, :].to(cache.dtype)
    return cache


def _write_serial(
    x: Tensor,
    cache: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    kind: hl.constexpr,
    fp8: hl.constexpr,
    inv_scale: hl.constexpr,
) -> Tensor:
    """:func:`_write` for a few rows (a decode step's): one serial program, so no
    parallel region starts. (No size tie of ``slots`` to ``x`` here: inside
    the program's loop it makes the size a scalar argument, which keeps the
    call off the native path; the caller passes equal lengths.)"""
    T, HK, D = x.shape
    hl.specialize(D)
    hl.specialize(HK)
    hl.specialize(cache.size(0))
    hl.specialize(cache.size(1))
    hl.specialize(cache.size(2))
    hl.specialize(cache.size(-1))  # (VNNI K's view has three dims)
    for _ in hl.grid(1):
        for h, t in hl.grid([HK, T]):
            s = slots[t]
            if (s >= 0) & (s < cache.size(0) * block):
                b = s // block
                r = s % block
                # kind as literals (module constants would be run-time arguments):
                # 1 _COLS, 2 _VNNI_K, 3 _VNNI_V, else _ROWS.
                if kind == 2:
                    # Pairs of elements down rows of 2 BS ([NB, HK, R * 2 BS] view).
                    d = hl.arange(D)
                    at = (row0 + d // 2) * (2 * block) + 2 * r + d % 2
                    cache[b, h, at] = x[t, h, :].to(cache.dtype)
                elif kind == 3:
                    # Every other element of a row pair ([NB, HK, R, 2 D] view).
                    lanes = 2 * hl.arange(D) + r % 2
                    cache[b, h, row0 + r // 2, lanes] = x[t, h, :].to(cache.dtype)
                elif kind == 1:
                    # Element by element: Helion's Triton code generation takes no
                    # store of a vector between two scalar indices.
                    for d in hl.grid(D):
                        if fp8 > 0:
                            v = x[t, h, d].to(torch.float32) * inv_scale
                            cache[b, h, row0 + d, r] = _fp8_encode(v, fp8).to(
                                cache.dtype
                            )
                        else:
                            cache[b, h, row0 + d, r] = x[t, h, d].to(cache.dtype)
                elif fp8 > 0:
                    q8 = _fp8_encode(x[t, h, :].to(torch.float32) * inv_scale, fp8)
                    cache[b, h, row0 + r, :] = q8.to(cache.dtype)
                else:
                    cache[b, h, row0 + r, :] = x[t, h, :].to(cache.dtype)
    return cache


def _write_kv(
    xk: Tensor,
    xv: Tensor,
    base: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    k_row0: hl.constexpr,
    v_row0: hl.constexpr,
) -> Tensor:
    """:func:`_write` of K and V into VNNI caches that are row windows
    of one tensor, in one launch: ``base`` is that tensor flat per KV head
    (``[NB, HK, R * D]``); a block's K (``[D/2, BS, 2]``) starts at row
    ``k_row0`` of rows of ``2 BS``, its V (``[BS/2, D, 2]``) at row ``v_row0``
    of rows of ``2 D``. (Two windows of one tensor can't be two kernel
    arguments: the backend refuses tensors sharing memory.)"""
    T, HK, D = xk.shape
    hl.specialize(D)
    hl.specialize(HK)
    hl.specialize(xv.size(1))
    hl.specialize(xv.size(2))
    hl.specialize(base.size(0))
    hl.specialize(base.size(1))
    hl.specialize(base.size(2))
    for h, t in hl.grid([HK, T]):
        s = slots[t]
        if (s >= 0) & (s < base.size(0) * block):
            b = s // block
            r = s % block
            d = hl.arange(D)
            at = (k_row0 + d // 2) * (2 * block) + 2 * r + d % 2
            base[b, h, at] = xk[t, h, :].to(base.dtype)
            lanes = (v_row0 + r // 2) * (2 * D) + 2 * d + r % 2
            base[b, h, lanes] = xv[t, h, :].to(base.dtype)
    return base


def _write_kv_serial(
    xk: Tensor,
    xv: Tensor,
    base: Tensor,
    slots: Tensor,
    block: hl.constexpr,
    k_row0: hl.constexpr,
    v_row0: hl.constexpr,
) -> Tensor:
    """:func:`_write_serial` of K and V into VNNI caches that are row windows
    of one tensor, in one launch: ``base`` is that tensor flat per KV head
    (``[NB, HK, R * D]``); a block's K (``[D/2, BS, 2]``) starts at row
    ``k_row0`` of rows of ``2 BS``, its V (``[BS/2, D, 2]``) at row ``v_row0``
    of rows of ``2 D``. (Two windows of one tensor can't be two kernel
    arguments: the backend refuses tensors sharing memory.)"""
    T, HK, D = xk.shape
    hl.specialize(D)
    hl.specialize(HK)
    hl.specialize(xv.size(1))
    hl.specialize(xv.size(2))
    hl.specialize(base.size(0))
    hl.specialize(base.size(1))
    hl.specialize(base.size(2))
    for _ in hl.grid(1):
        for h, t in hl.grid([HK, T]):
            s = slots[t]
            if (s >= 0) & (s < base.size(0) * block):
                b = s // block
                r = s % block
                d = hl.arange(D)
                at = (k_row0 + d // 2) * (2 * block) + 2 * r + d % 2
                base[b, h, at] = xk[t, h, :].to(base.dtype)
                lanes = (v_row0 + r // 2) * (2 * D) + 2 * d + r % 2
                base[b, h, lanes] = xv[t, h, :].to(base.dtype)
    return base


def _write_groups(
    x: Tensor,
    cache: Tensor,
    slots: Tensor,
    bad: Tensor,
    block: hl.constexpr,
    row0: hl.constexpr,
    kind: hl.constexpr,
) -> Tensor:
    """:func:`_write` of VNNI caches by groups of ``G`` tokens: ``x`` is the
    tokens ``[n G, HK, D]`` (rows at any stride), ``slots`` their slots ``[n, G]``. A group
    whose slots are consecutive from a multiple of ``G`` (a prefill's) is
    stored whole: ``_VNNI_K``: ``cache`` ``[NB, HK, R, BS/G, 2 G]`` takes its K
    (``[D/2, G, 2]``) as ``[D/2, 2 G]`` (whole cache lines for G 16);
    ``_VNNI_V``: ``cache`` ``[NB, HK, R, G D]`` takes its ``G/2`` V row pairs
    (``[G/2, D, 2]``) as one contiguous row. Other groups are skipped and
    flagged in ``bad`` (``[n, HK]``, 1 for a skipped group) for
    :func:`_write`."""
    N, G = slots.shape
    _, HK, D = x.shape
    hl.specialize(G)
    hl.specialize(D)
    hl.specialize(HK)
    hl.specialize(cache.size(0))
    hl.specialize(cache.size(1))
    hl.specialize(cache.size(2))
    hl.specialize(cache.size(-1))  # (K's view has five dims: 2 G; V's G D)
    hl.specialize(bad.size(1))
    for h, i in hl.grid([HK, N]):
        torch._check(bad.size(0) == N)
        sl = slots[i, :]
        s0 = slots[i, 0]
        gap = torch.amax(torch.abs(sl - s0 - hl.arange(G)))
        whole = (s0 >= 0) & (s0 < cache.size(0) * block) & (s0 % G == 0) & (gap == 0)
        bad[i, h] = torch.where(whole, 0, 1).to(bad.dtype)
        if whole:
            b = s0 // block
            r = s0 % block
            xs = x[i * G + hl.arange(G), h, :]
            if kind == 2:  # _VNNI_K (else _VNNI_V)
                k = xs.reshape(G, D // 2, 2).permute(1, 0, 2).reshape(D // 2, 2 * G)
                cache[b, h, row0 : row0 + D // 2, r // G, :] = k.to(cache.dtype)
            else:
                v = xs.reshape(G // 2, 2, D).permute(0, 2, 1).reshape(G * D)
                cache[b, h, row0 + r // G, :] = v.to(cache.dtype)
    return cache


def _attention_kernel() -> helion.Kernel:
    return _rows_kernel(_paged_attention)


@functools.cache
def _rows_kernel(fn) -> helion.Kernel:
    """A kernel whose token count is a runtime size (one compile for every
    token count; the other sizes fixed in the body)."""
    return helion.kernel(
        fn, backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[])
    )


def _write_kernel(rows: int = 1 << 30) -> helion.Kernel:
    """_write, or _write_serial for at most SERIAL_ROWS (tokens x KV heads)."""
    return _rows_kernel(_write_serial if rows <= SERIAL_ROWS else _write)


def _write_kv_kernel(rows: int = 1 << 30) -> helion.Kernel:
    """_write_kv, or _write_kv_serial for at most SERIAL_ROWS."""
    return _rows_kernel(_write_kv_serial if rows <= SERIAL_ROWS else _write_kv)


def _write_groups_kernel() -> helion.Kernel:
    return _rows_kernel(_write_groups)


# Most (tokens x KV heads) written by one serial program (_write_serial,
# _write_kv_serial): a parallel region's start costs more than a few rows, but
# K's scattered stores of more rows miss the cache serially (64 rows were
# slower than a parallel write in a decode loop over several layers' caches).
SERIAL_ROWS = 16

# Tokens per group of the VNNI cache writes (_write_groups): 16 tokens fill a
# 64-byte line of a K block's rows.
WRITE_GROUP = 16


def _grouped(slots: Tensor, g: int) -> bool:
    """Whether reshape_and_cache writes VNNI caches by groups of ``g`` tokens
    (:func:`_write_groups`): where the first group's slots are consecutive from
    a multiple of ``g`` (a prefill's); a few scalar reads. Groups that aren't
    are written by :func:`_write` after it."""
    if slots.numel() < g:
        return False
    v = slots.numpy()
    return bool(v[0] >= 0 and v[0] % g == 0 and v[g - 1] - v[0] == g - 1)


def _write_bad_groups(
    bad: Tensor, x: Tensor, cache: Tensor, slots: Tensor, bound: tuple
) -> None:
    """The tokens of the groups :func:`_write_groups` flagged in ``bad`` by
    :func:`_write` (``x``, ``slots``: the grouped tokens; the others' slots
    masked out)."""
    flags = bad.numpy()[:, 0]
    if not flags.any():
        return
    g = slots.numel() // flags.size
    v = slots.numpy()
    # (in numpy: index work on the host, no torch op in the step)
    masked = torch.from_numpy(
        np.where(flags.repeat(g).astype(bool), v, v.dtype.type(-1))
    )
    _write_run(_write_kernel(), (x, cache, masked), bound)


# Prepared native calls of the kernels per form (see :func:`prepared_run` and
# :func:`_rows_entry`); the least recently used beyond these are dropped.
_PREPARED = Prepared(max_entries=64)
# reshape_and_cache's and attention_with_kv_cache's calls by their tensors'
# layouts (see there).
_WRITE_FAST: dict = {}
_ATTN_FAST: dict = {}
# attention_with_kv_cache's and reshape_and_cache's layers: their caches'
# entries (see there).
_ATTN_LAYERS: dict = {}
_WRITE_LAYERS: dict = {}
# Entries kept per dict above (and _DECODE_PLANS): the oldest beyond this is
# dropped when one is added.
FAST_ENTRIES = 256


def _evict(d: dict) -> None:
    """Drops ``d``'s oldest entries, leaving room for one."""
    while len(d) >= FAST_ENTRIES:
        del d[next(iter(d))]


def clear_fast_paths() -> None:
    """Forgets the calls kept for later ones (and the caches their views keep
    alive) and frees the memory kept between calls (:data:`ON_CLEAR`): for an
    engine's teardown. The compiled forms stay."""
    global _CLEARS
    for d in (_WRITE_FAST, _ATTN_FAST, _ATTN_LAYERS, _WRITE_LAYERS, _DECODE_PLANS):
        d.clear()
    for free in ON_CLEAR:
        free()
    _CLEARS += 1


def clears() -> int:
    """How often the memory kept between calls was freed: part of the keys of
    the forms that bind it, so a form made before a teardown isn't taken for
    one made after it."""
    return _CLEARS


_CLEARS = 0


# What frees the memory that kernels of other modules keep between calls.
ON_CLEAR: list[Callable[[], None]] = [drop_held_inputs]


# Phase 2's tokens when phase 1 stores the output (one dummy row: a zero-size
# tensor keeps a call off the native path).
_ONE_TOKEN = torch.zeros(1, 3, dtype=torch.int32)


def _phase2_tokens(plan: "AttentionPlan", use_sink: bool) -> Tensor:
    """Phase 2's tokens: those of items that don't store the output in phase
    1 (all of them with sinks), else one dummy row."""
    return plan.tok if use_sink else plan.buffers["tok2"]


def prepared_run(
    prepared: Prepared, kernel: helion.Kernel, args: tuple, bound: tuple
) -> object:
    """``kernel(*args, *bound)`` through the prepared native call of its form
    (the constexprs, the tensors' shapes and dtypes), recorded at the form's
    first call: the native call checks the tensors (strides included) and
    anything it refuses runs the kernel. The per-call host work of a plain
    kernel call is then skipped for the layers of a step after the first."""
    key = (
        kernel,
        *bound,
        *((a.shape, a.dtype) if isinstance(a, Tensor) else a for a in args),
    )
    entry = prepared.get(key)
    if entry is not None:
        return entry.run(*args)
    return prepared.run(key, kernel, args, bound)


def _rows_entry(
    prepared: Prepared,
    kernel: helion.Kernel,
    args: tuple,
    bound: tuple,
    runtime: dict[int, int],
    prime: Callable[[], tuple],
    views: list | None = None,
    strides: bool = False,
):
    """The prepared entry of ``kernel(*args, *bound)``'s form, for a kernel
    with runtime sizes: the first ``runtime[i]`` dims of argument ``i`` are
    runtime sizes, left out of the form's key; the form's first call primes
    the entry with ``prime()`` (arguments whose runtime sizes are at least 2,
    so the compile fixes none of them). ``views`` go to the native call (the
    shapes its callers pass, see ``Prepared.prepare``). With ``strides`` the
    tensors' strides are part of the form (``prime()`` gives them the same)."""
    key = (
        kernel,
        *bound,
        *(
            (a.shape[runtime.get(i, 0) :], a.dtype, a.stride() if strides else None)
            if isinstance(a, Tensor)
            else a
            for i, a in enumerate(args)
        ),
    )
    entry = prepared.get(key)
    if entry is None:
        entry = prepared.prepare(key, kernel, prime(), bound, views=views)
    return entry


def _write_run(kernel: helion.Kernel, args: tuple, bound: tuple, cache: int = 1):
    """A KV write kernel's call (``x``, ``cache``, ``slots`` and for
    :func:`_write_groups` ``bad``; for :func:`_write_kv_serial` ``xk``, ``xv``,
    ``base``, ``slots``; the cache argument at ``cache``, the others' token or
    group count leading, a runtime size) through its prepared entry, which it
    returns. The form's first call primes it with PRIME_ROWS tokens or groups
    of negative slots (nothing is written)."""
    runtime = {i: 1 for i, a in enumerate(args) if i != cache}

    def rows(a: Tensor) -> Tensor:
        # PRIME_ROWS rows with a's strides (a row-strided view stays one).
        shape = (PRIME_ROWS, *a.shape[1:])
        span = 1 + sum((n - 1) * st for n, st in zip(shape, a.stride()))
        fill = -1 if a.dtype == torch.int64 else 0
        return torch.full((span,), fill, dtype=a.dtype).as_strided(shape, a.stride())

    def prime():
        return tuple(a if i == cache else rows(a) for i, a in enumerate(args))

    entry = _rows_entry(_PREPARED, kernel, args, bound, runtime, prime, strides=True)
    entry.run(*args)
    return entry


def _token_rows(x: Tensor) -> Tensor:
    """Keys or values ``[T, HK, D]`` as the writes take them: rows of dense
    heads at any row stride (vLLM passes views of its fused qkv projection,
    rows strided by all heads), else a dense copy. The row stride is part of
    the writes' forms (one native plan per stride)."""
    if x.dim() == 3 and x.stride(2) == 1 and x.stride(1) == x.size(2):
        return x
    return x.contiguous()


def _write_layout(key: Tensor, value: Tensor, slots: Tensor) -> tuple:
    """The layouts of a write's tensors as passed (a layer's entry per
    layout: the token count picks the serial or parallel kernel, the strides
    the native plan)."""
    return (
        key.shape,
        key.stride(),
        value.shape,
        value.stride(),
        slots.shape,
        slots.stride(),
        slots.dtype,
    )


def check_slots(name: str, slots: Tensor, rows: int, op: str) -> None:
    """Slots below ``rows`` (negative ones are skipped by the writes):
    IndexRangeError otherwise, as a slot past the cache would be written
    outside it. One reduction."""
    values = slots.numpy()
    if values.size and int(values.max()) >= rows:
        raise IndexRangeError(
            f"{op}: {name} out of range [0, {rows}): max {int(values.max())}"
        )


def _rows_view(cache: Tensor) -> tuple[Tensor, int] | None:
    """``cache`` ``[NB, HK, BS, D]`` as a row window of a contiguous ``[NB, HK, R, D]``
    tensor (itself if contiguous): that tensor and the window's first row."""
    nb, hk, bs, d = cache.shape
    if cache.is_contiguous():
        return cache, 0
    if (
        cache.stride(3) == 1
        and cache.stride(2) == d
        and cache.stride(1) % d == 0
        and cache.stride(0) == hk * cache.stride(1)
    ):
        rows = cache.stride(1) // d
        row0 = (cache.storage_offset() % cache.stride(1)) // d
        if (cache.storage_offset() % cache.stride(1)) % d == 0 and row0 + bs <= rows:
            first = cache.storage_offset() - row0 * d
            return cache.as_strided(
                (nb, hk, rows, d), (hk * rows * d, rows * d, d, 1), first
            ), row0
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


def _vnni_cache(isa: str, cache: Tensor) -> bool:
    """Whether the cache keeps its blocks in AMX's VNNI layouts (K ``[D/2, BS,
    2]``, V ``[BS/2, D, 2]``, as vLLM's AMX cache does): bf16 caches of the
    ``amx`` ISA with blocks walked whole. The dots then read the blocks as
    stored; other blocks are packed in the kernel for each dot."""
    _, _, bs, d = cache.shape
    return (
        isa == "amx"
        and cache.dtype == torch.bfloat16
        and bs % 2 == 0
        and d % 2 == 0
        and bs <= SUB_BLOCK_MAX
    )


def _vnni_views(
    key_cache: Tensor, value_cache: Tensor
) -> tuple[Tensor, Tensor, int, int] | None:
    """Views of the VNNI caches' storage as ``[NB, HK, RK, BS, 2]`` (K) and
    ``[NB, HK, RV, D, 2]`` (V), and where a block's K and V start in them; None if
    the caches aren't row windows of contiguous tensors at such offsets."""
    _, _, bs, d = key_cache.shape
    k = _rows_view(key_cache)
    v = _rows_view(value_cache)
    if k is None or v is None:
        return None
    (kb, k0), (vb, v0) = k, v
    nb, hk, rk, _ = kb.shape
    rv = vb.size(2)
    if (rk * d) % (2 * bs) or (k0 * d) % (2 * bs) or rv % 2 or v0 % 2:
        return None
    return (
        kb.view(nb, hk, rk * d // (2 * bs), bs, 2),
        vb.view(nb, hk, rv // 2, d, 2),
        k0 * d // (2 * bs),
        v0 // 2,
    )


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


def _sub_block_views(
    key_cache: Tensor, value_cache: Tensor, k_cols: bool, walk: int
) -> tuple[Tensor, Tensor, int, int]:
    """:func:`_cache_base` for blocks walked in sub-blocks of ``walk`` rows: the
    views with the block dim split (``[.., RK, nsub, walk]`` for transposed K,
    ``[.., R / walk, walk, D]`` for row-major K and V) and where a block's K and V
    start (sub-blocks in the row-major views)."""
    bs = key_cache.size(2)
    nsub = bs // walk
    kc, vc, k0, v0 = _cache_base(key_cache, value_cache, k_cols)
    if (
        vc.size(2) % walk
        or v0 % walk
        or (not k_cols and (kc.size(2) % walk or k0 % walk))
    ):
        nb, hk, _, d = key_cache.shape
        kc, vc = key_cache.contiguous(), value_cache.contiguous()
        k0 = v0 = 0
        if k_cols:
            kc = kc.view(nb, hk, d, bs)
    nb, hk = kc.shape[:2]
    if k_cols:
        kc = kc.view(nb, hk, kc.size(2), nsub, walk)
    else:
        kc, k0 = kc.view(nb, hk, kc.size(2) // walk, walk, kc.size(3)), k0 // walk
    vc, v0 = vc.view(nb, hk, vc.size(2) // walk, walk, vc.size(3)), v0 // walk
    return kc, vc, k0, v0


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
    ``isa`` as vLLM's does: ``"amx"`` keeps bf16 blocks in AMX's VNNI layouts (see
    :func:`_vnni_cache`) and other blocks row-major, other ISAs store K
    column-major (vLLM's ``vec`` layout). Negative slots are skipped. A slot
    past the cache raises IndexRangeError on the first call with these caches
    and layouts; later calls don't check the slots on the host, and the
    kernels skip such slots as they skip negative ones (nothing is written
    outside the cache)."""
    # A layer's writes with K and V in one launch (a decode step's) after its
    # first: the layer's entry by its cache object (kept alive by the entry)
    # and the exact layouts of the tensors as passed, no other host work. The
    # native call checks the tensors; slots past the cache are skipped by the
    # kernel.
    layer = _WRITE_LAYERS.get(id(key_cache))
    if (
        layer is not None
        and layer[0] is key_cache
        and layer[1] is value_cache
        and layer[2] == (isa, kv_cache_dtype, k_scale, v_scale)
    ):
        hit = layer[3].get(_write_layout(key, value, slot_mapping))
        if hit is not None:
            hit[0](key, value, hit[1], slot_mapping)
            return
    passed = (key, value)
    key, value = _token_rows(key), _token_rows(value)
    # Every call after a layer's first: the cache views and kernel forms of an
    # earlier call with the same caches (keyed by their storage, which the
    # kept views keep alive, and shape; the token count only for writes by
    # groups, else whether a serial program writes them). The native calls
    # check the tensors' shapes, strides and dtypes (anything else runs the
    # kernel); the slots are not checked again (see below).
    fast_key = (
        key_cache.data_ptr(),
        value_cache.data_ptr(),
        key_cache.shape,
        key.dtype,
        isa,
        kv_cache_dtype,
        k_scale,
        v_scale,
    )
    slots = slot_mapping
    if slots.dtype != torch.int64 or not slots.is_contiguous():
        slots = slots.to(torch.int64).contiguous()
    if slots.dim() != 1 or slots.size(0) != key.size(0):
        raise ArgumentError("slot_mapping must have one slot per token")
    t = key.size(0)
    # (Only VNNI caches are written by groups, which make a form per T.)
    mode = (
        t >= WRITE_GROUP
        and key_cache.dim() == 4
        and kv_cache_dtype == "auto"
        and _vnni_cache(isa, key_cache)
        and _grouped(slots, WRITE_GROUP)
    )
    form = (
        fast_key,
        mode,
        t if mode else t * key.size(1) <= SERIAL_ROWS,
        key.stride(0),
        value.stride(0),
    )
    hit = _WRITE_FAST.get(form)
    if hit is not None:
        # No host check of the slots here (a numpy reduction per layer): the
        # kernels skip slots past the cache, as negative ones; the form's first
        # call raises for them.
        ng, bad, token_views, rows = hit[0]
        group_slots = slots[:ng].view(-1, WRITE_GROUP) if ng else None
        for run, is_key, x_shape, cache in hit[1:]:
            x = key if is_key else value
            if x_shape == "kv":
                run(key, value, cache, slots)
            elif x_shape is None:
                run(x[ng:] if ng else x, cache, slots[ng:] if ng else slots)
            else:
                run(x[:ng], cache, group_slots, bad)
        if ng and bad.numpy().any():
            for is_key, (view, bound) in zip((True, False), token_views):
                cache = (key_cache if is_key else value_cache).as_strided(*view)
                x = key if is_key else value
                _write_bad_groups(bad, x[:ng], cache, slots[:ng], bound)
        return
    if kv_cache_dtype not in _FP8_KINDS:
        raise NotImplementedError(f"kv_cache_dtype={kv_cache_dtype!r}")
    fp8 = _FP8_KINDS[kv_cache_dtype]
    if (
        key.dim() != 3
        or value.dim() != 3
        or key_cache.dim() != 4
        or value_cache.dim() != 4
    ):
        raise ArgumentError("key/value must be [T, HK, D], caches [NB, HK, BS, D]")
    if fp8:
        if key_cache.dtype != torch.uint8 or value_cache.dtype != torch.uint8:
            raise ArgumentError("fp8 caches must be uint8")
        if not (k_scale > 0 and v_scale > 0):
            raise ArgumentError("k_scale and v_scale must be positive")
    elif key_cache.dtype != key.dtype or value_cache.dtype != value.dtype:
        raise ArgumentError(
            "cache dtype must equal the key/value dtype for kv_cache_dtype='auto'"
        )
    nb, hk, bs, d = key_cache.shape
    if (
        key.shape[1:] != (hk, d)
        or value.shape != key.shape
        or value_cache.shape != key_cache.shape
    ):
        raise ArgumentError("shapes of key, value and the caches don't match")
    slots = slot_mapping.to(torch.int64).contiguous()
    check_slots("slot_mapping", slots, nb * bs, "reshape_and_cache")
    # Row windows of contiguous tensors are written in place (a strided view would be
    # copied in and out whole); other views go through a contiguous copy.
    copies = False
    if not fp8 and _vnni_cache(isa, key_cache):
        k_kind, v_kind = _VNNI_K, _VNNI_V
        views = _vnni_views(key_cache, value_cache)
        if views is None:
            copies = True
            tk, tv = key_cache.contiguous(), value_cache.contiguous()
            views = (
                tk.view(nb, hk, d // 2, bs, 2),
                tv.view(nb, hk, bs // 2, d, 2),
                0,
                0,
            )
        kc, vc, k0, v0 = views
        vc = vc.flatten(3)
    else:
        k_kind, v_kind = (_COLS if _k_cols(isa) else _ROWS), _ROWS
        k, v = _rows_view(key_cache), _rows_view(value_cache)
        if k_kind == _COLS and k is not None:
            k = _transposed_view(*k, bs)
        if k is None or v is None:
            copies = True
            tk, tv = key_cache.contiguous(), value_cache.contiguous()
            k = (tk.view(nb, hk, d, bs) if k_kind == _COLS else tk, 0)
            v = (tv, 0)
        (kc, k0), (vc, v0) = k, v
    # _write's view of VNNI K blocks: rows of 2 BS, flat per KV head.
    kc_tokens = kc.flatten(2) if k_kind == _VNNI_K else kc
    # A prefill's tokens by groups of WRITE_GROUP (_write_groups), the tokens
    # past the last whole group (and all of a decode's) by _write: one launch
    # each per cache.
    t = key.size(0)
    g = WRITE_GROUP
    n = t // g if k_kind == _VNNI_K and mode else 0
    if n and (bs % g or vc.size(2) % (g // 2) or v0 % (g // 2)):
        n = 0
    ng = n * g
    bad = torch.zeros(max(n, 1), hk, dtype=torch.int32)
    launches = []  # (kernel, bound, is K, groups' x shape or None, cache view)
    if n:
        rk, rv = kc.size(2), vc.size(2)
        for is_key, cache, row0, kind in (
            (True, kc.view(nb, hk, rk, bs // g, 2 * g), k0, _VNNI_K),
            (False, vc.view(nb, hk, rv // (g // 2), g * d), v0 // (g // 2), _VNNI_V),
        ):
            bound = (hl.constexpr(bs), hl.constexpr(row0), hl.constexpr(kind))
            launches.append(
                (_write_groups_kernel(), bound, is_key, (n, g, hk, d), cache)
            )
    kv_base = None
    if ng == 0 and k_kind == _VNNI_K and not copies:
        kw, vw = _rows_view(key_cache), _rows_view(value_cache)
        if (
            kw is not None
            and vw is not None
            and kw[0].data_ptr() == vw[0].data_ptr()
            and kw[0].shape == vw[0].shape
            and kw[0].stride() == vw[0].stride()
        ):
            kv_base = kw[0].flatten(2)
            bound = (hl.constexpr(bs), hl.constexpr(k0), hl.constexpr(v0))
    if kv_base is not None:
        launches.append((_write_kv_kernel(hk * t), bound, True, "kv", kv_base))
    elif ng < t:
        for is_key, cache, row0, kind, scl in (
            (True, kc_tokens, k0, k_kind, k_scale),
            (False, vc, v0, v_kind, v_scale),
        ):
            bound = (
                hl.constexpr(bs),
                hl.constexpr(row0),
                hl.constexpr(kind),
                hl.constexpr(fp8),
                hl.constexpr(1.0 / float(scl) if fp8 else 1.0),
            )
            launches.append((_write_kernel(hk * (t - ng)), bound, is_key, None, cache))
    fast = []
    for kernel, bound, is_key, x_shape, cache in launches:
        x = key if is_key else value
        if x_shape == "kv":
            args = (key, value, cache, slots)
        elif x_shape is None:
            args = (x[ng:], cache, slots[ng:])
        else:
            args = (x[:ng], cache, slots[:ng].view(n, g), bad)
        entry = _write_run(kernel, args, bound, 2 if x_shape == "kv" else 1)
        # (The cache views keep the caches alive while the entry is kept.)
        fast.append((entry.run if entry is not None else None, is_key, x_shape, cache))
    token_views = []
    for is_key, cache, row0, kind, scl in (
        (True, kc_tokens, k0, k_kind, k_scale),
        (False, vc, v0, v_kind, v_scale),
    ):
        bound = (
            hl.constexpr(bs),
            hl.constexpr(row0),
            hl.constexpr(kind),
            hl.constexpr(fp8),
            hl.constexpr(1.0 / float(scl) if fp8 else 1.0),
        )
        token_views.append(
            ((cache.shape, cache.stride(), cache.storage_offset()), bound)
        )
        if n:
            x = key if is_key else value
            _write_bad_groups(bad, x[:ng], cache, slots[:ng], bound)
    if copies:
        key_cache.copy_(tk)
        value_cache.copy_(tv)
        return
    if all(f[0] is not None and f[0].__self__.native for f in fast):
        _evict(_WRITE_FAST)
        _WRITE_FAST[form] = ((ng, bad, token_views, nb * bs), *fast)
        if (
            len(fast) == 1
            and fast[0][2] == "kv"
            and slots is slot_mapping
            and passed[0] is key
            and passed[1] is value
        ):
            layer = _WRITE_LAYERS.get(id(key_cache))
            if (
                layer is None
                or layer[0] is not key_cache
                or layer[1] is not value_cache
            ):
                _WRITE_LAYERS.pop(id(key_cache), None)
                _evict(_WRITE_LAYERS)
                layer = _WRITE_LAYERS[id(key_cache)] = (
                    key_cache,
                    value_cache,
                    (isa, kv_cache_dtype, k_scale, v_scale),
                    {},
                )
            if layer[2] == (isa, kv_cache_dtype, k_scale, v_scale):
                if len(layer[3]) >= 64:
                    layer[3].clear()
                layer[3][_write_layout(key, value, slots)] = (fast[0][0], fast[0][3])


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
    # The query's shape [T, H, D].
    qshape: tuple = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.qshape = (self.num_tokens, self.num_heads, self.head_dim)


def _q_tile(qlens: list[int], group: int, kv_heads: int) -> int:
    """Query tokens per work item: one for decode; else enough for ROWS_TARGET
    rows (tokens x heads of a group), a power of two; ROWS_SMALL for steps
    with few items (one more form, not one per token count)."""
    if max(qlens, default=0) <= 1:
        return 1

    def tile(rows: int) -> int:
        t = max(1, rows // group)
        return 1 << (t - 1).bit_length() if t & (t - 1) else t

    big = tile(ROWS_TARGET)
    items = sum(-(-q // big) for q in qlens) * kv_heads
    return tile(ROWS_SMALL) if items < ROWS_SMALL_ITEMS * omp_threads() else big


# A new plan's work items and tokens until _plan_items makes them (never
# written in place).
_NO_WORK = torch.empty(0, _FIELDS, dtype=torch.int32)
_NO_TOKENS = torch.empty(0, 3, dtype=torch.int32)


def _ints(x: Tensor, n: int) -> list[int]:
    """``x``'s first ``n`` values as Python ints (one ``tolist`` for an
    integer tensor of ``n`` values: a step's metadata)."""
    if x.dtype in (torch.int32, torch.int64) and x.dim() == 1 and x.size(0) == n:
        return x.tolist()
    return [int(v) for v in x[:n].tolist()]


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
        raise ArgumentError("num_heads must be a multiple of num_kv_heads")
    qsl = _ints(query_start_loc, num_reqs + 1)
    kvl = _ints(seq_lens, num_reqs)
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
        work=_NO_WORK,
        tok=_NO_TOKENS,
        isa=isa,
    )
    plan.buffers["spec"] = (qsl, kvl, flags, enable_kv_split)
    if block_size is not None:
        _plan_items(plan, block_size)
    return plan


def _walk_block(block_size: int) -> int:
    """Rows of the blocks the kernel walks: the cache block, or a sub-block of it
    (see SUB_BLOCK_MAX)."""
    if block_size <= SUB_BLOCK_MAX:
        return block_size
    for sub in range(SUB_BLOCK - SUB_BLOCK % 16, 15, -16):
        if block_size % sub == 0:
            return sub
    return block_size


def _split_chunk(blocks: np.ndarray, block: int, kv_heads: int, q_tile: int) -> int:
    """About how many blocks a KV split of query tiles of ``blocks`` blocks of
    ``block`` tokens takes (see SPLIT_PER_THREAD), 0 for no splits: where they
    don't take more tokens off the busiest thread than they cost (nothing for
    prompts: their blocks have many rows, and few tokens are split)."""
    price = SPLIT_COST if q_tile == 1 else 0
    threads = omp_threads()
    total = int(blocks.sum()) * kv_heads
    least = max(1, -(-total // threads))

    def busiest(chunk: int) -> int:
        """The blocks of the thread with most in :func:`_grid_order`'s snake."""
        n = np.clip(-(-blocks // chunk), 1, SPLIT_MAX)
        per = -(-blocks // n)
        rest = np.maximum(blocks - per * (n - 1), 0)
        cost = np.concatenate([np.repeat(per, n - 1), rest])
        cost = np.repeat(-np.sort(-cost), kv_heads)
        if cost.size <= threads:
            return int(cost[0])
        rounds = np.append(cost, np.zeros(-cost.size % threads, cost.dtype))
        rounds = rounds.reshape(-1, threads)
        rounds[1::2] = rounds[1::2, ::-1].copy()
        return int(rounds.sum(0).max())

    whole = busiest(max(1, int(blocks.max())))
    if whole * block <= least * block + price:
        return 0
    chunk = 1
    if total > threads:
        chunk = max(SPLIT_MIN_BLOCKS, -(-total // (threads * SPLIT_PER_THREAD)))
    return chunk if busiest(chunk) * block < whole * block - price else 0


# Most requests, and most tokens, of a plan made item by item in Python
# (numpy's fixed cost per call is higher below; the loop's grows with the
# tokens; see _plan_items).
PLAN_LOOP_MAX = 16
PLAN_LOOP_TOKENS = 64


def _plan_items_loop(plan: AttentionPlan, cache_block: int) -> None:
    """:func:`_plan_items` item by item (fewer numpy calls: for a few items)."""
    block_size = _walk_block(cache_block)
    qsl, kvl, flags, split = plan.buffers["spec"]
    group = plan.num_heads // plan.num_kv_heads
    qlens = [b - a for a, b in zip(qsl, qsl[1:])]
    q_tile = _q_tile(qlens, group, plan.num_kv_heads)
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
            tiles.append(
                (r, qsl[r] + b, qsl[r] + qe, kl, p_first, kb0, kb1, lo_off, hi_off, 0)
            )
    chunk = 0
    if split and tiles:
        # KV splits of about chunk blocks (see SPLIT_PER_THREAD).
        blocks = np.array([t[_KB1] - t[_KB0] for t in tiles])
        chunk = _split_chunk(blocks, block_size, plan.num_kv_heads, q_tile)
    rows = q_tile * group
    pow2 = rows & (rows - 1) == 0  # (see _paged_attention's direct stores)
    work, tok, rest = [], [], []
    most = 1
    for t in tiles:
        first = len(work)
        nblk = t[_KB1] - t[_KB0]
        nsplit = max(1, min(-(-nblk // chunk), SPLIT_MAX)) if chunk else 1
        most = max(most, nsplit)
        per = -(-nblk // nsplit) if nblk else 0
        for s in range(nsplit):
            b0 = min(t[_KB1], t[_KB0] + s * per)
            b1 = min(t[_KB1], t[_KB0] + (s + 1) * per)
            direct = int(nsplit == 1 and t[_QE] - t[_QB] == q_tile and pow2)
            work.append((*t[:_KB0], b0, b1, *t[_KB1 + 1 : _DIRECT], direct))
        for i in range(t[_QE] - t[_QB]):
            tok.append((first, i, nsplit))
            if not direct:
                rest.append((first, i, nsplit))
    plan.q_tile = q_tile
    plan.nsplit = most
    plan.work = torch.tensor(work, dtype=torch.int32).reshape(-1, _FIELDS)
    plan.tok = torch.tensor(tok, dtype=torch.int32).reshape(-1, 3)
    plan.buffers["tok2"] = torch.tensor(rest, dtype=torch.int32) if rest else _ONE_TOKEN
    _grid_order(plan)
    plan.buffers["block_size"] = cache_block


# Plans of decode steps by their shape (see _plan_items).
_DECODE_PLANS: dict = {}


def _plan_items(plan: AttentionPlan, cache_block: int) -> None:
    """Work items over the blocks the kernel walks (:func:`_walk_block`). A
    decode step without a window (one token per request) reuses an earlier
    step's items while every request's block count, the causal flags and the
    split choice are the same: the kernel reads the KV lengths and positions
    from the step's tensors, so its items change only with the block ranges."""
    qsl, kvl, flags, split = plan.buffers["spec"]
    key = None
    # (One token per request: the starts count up by one; a list compare.)
    if plan.window <= 0 and (not qsl or qsl == list(range(qsl[0], qsl[0] + len(qsl)))):
        bsz = _walk_block(cache_block)
        key = (
            plan.num_heads,
            plan.num_kv_heads,
            cache_block,
            split,
            omp_threads(),
            tuple(flags),
            tuple(-(-k // bsz) for k in kvl),
        )
        hit = _DECODE_PLANS.get(key)
        if hit is not None:
            plan.q_tile, plan.nsplit, plan.work, plan.tok, tok2, order = hit
            plan.buffers["tok2"], plan.buffers["order"] = tok2, order
            plan.buffers["block_size"] = cache_block
            return
    _plan_items_built(plan, cache_block)
    if key is not None:
        _evict(_DECODE_PLANS)
        _DECODE_PLANS[key] = (
            plan.q_tile,
            plan.nsplit,
            plan.work,
            plan.tok,
            plan.buffers["tok2"],
            plan.buffers["order"],
        )


def _plan_items_built(plan: AttentionPlan, cache_block: int) -> None:
    """Work items over the blocks the kernel walks (:func:`_walk_block`), in
    numpy (one pass per field, not per item: a step's plan is made per step)."""
    qsl, kvl, flags, split = plan.buffers["spec"]
    if len(qsl) <= PLAN_LOOP_MAX + 1 and (
        not qsl or qsl[-1] - qsl[0] <= PLAN_LOOP_TOKENS
    ):
        _plan_items_loop(plan, cache_block)
        return
    bsz = _walk_block(cache_block)
    group = plan.num_heads // plan.num_kv_heads
    qs = np.asarray(qsl, dtype=np.int64)
    ql = np.diff(qs)
    kl = np.asarray(kvl, dtype=np.int64)
    q_tile = _q_tile(ql.tolist(), group, plan.num_kv_heads)
    window = plan.window
    # Tiles: q_tile tokens of a request each (the last one partial).
    nt = -(-ql // q_tile)
    r = np.repeat(np.arange(ql.size), nt)
    starts = np.cumsum(nt) - nt
    b = (np.arange(r.size) - np.repeat(starts, nt)) * q_tile
    qlr, klr = ql[r], kl[r]
    qe = np.minimum(qlr, b + q_tile)
    p_first = klr - qlr + b
    lo_off = -(window - 1) if window > 0 else -_FAR
    hi_open = window - 1 if window > 0 else _FAR
    hi_off = np.where(np.asarray(flags, dtype=bool), 0, hi_open)[r]
    lo = np.maximum(0, p_first + lo_off)
    hi = np.minimum(klr, klr - qlr + qe - 1 + hi_off + 1)
    has = hi > lo
    kb0 = np.where(has, lo // bsz, 0)
    kb1 = np.where(has, -(-hi // bsz), 0)
    nblk = kb1 - kb0
    ns = np.ones(r.size, dtype=np.int64)
    if split and r.size:
        # KV splits of about chunk blocks (see SPLIT_PER_THREAD).
        chunk = _split_chunk(nblk, bsz, plan.num_kv_heads, q_tile)
        if chunk:
            ns = np.clip(-(-nblk // chunk), 1, SPLIT_MAX)
    per = -(-nblk // ns)
    it = np.repeat(np.arange(r.size), ns)  # each item's tile
    first = np.cumsum(ns) - ns
    s = np.arange(it.size) - first[it]
    work = np.empty((it.size, _FIELDS), dtype=np.int32)
    work[:, _REQ] = r[it]
    work[:, _QB] = (qs[r] + b)[it]
    work[:, _QE] = (qs[r] + qe)[it]
    work[:, _KVL] = klr[it]
    work[:, _P0] = p_first[it]
    work[:, _KB0] = np.minimum(kb1[it], kb0[it] + s * per[it])
    work[:, _KB1] = np.minimum(kb1[it], kb0[it] + (s + 1) * per[it])
    work[:, _LO] = lo_off
    work[:, _HI] = hi_off[it]
    cnt = qe - b
    rows = q_tile * group
    pow2 = rows & (rows - 1) == 0  # (see _paged_attention's direct stores)
    whole = (cnt == q_tile) & (ns == 1) & pow2
    work[:, _DIRECT] = whole[it]
    # Each token: its tile's first item, its row in the tile, the items.
    tile = np.repeat(np.arange(r.size), cnt)
    tok = np.empty((tile.size, 3), dtype=np.int32)
    tok[:, 0] = first[tile]
    tok[:, 1] = np.arange(tile.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    tok[:, 2] = ns[tile]
    plan.q_tile = q_tile
    plan.nsplit = int(ns.max()) if ns.size else 1
    plan.work = torch.from_numpy(work)
    plan.tok = torch.from_numpy(tok)
    rest = tok[~np.repeat(whole, cnt)]
    plan.buffers["tok2"] = torch.from_numpy(rest) if rest.size else _ONE_TOKEN
    _grid_order(plan)
    plan.buffers["block_size"] = cache_block


# _grid_order's orders of few pairs, by (pairs, KV heads).
_PAIRS: dict = {}


def _grid_order(plan: AttentionPlan) -> None:
    """Phase 1's grid order (``plan.buffers["order"]``, rows (item, KV head)):
    OpenMP's static schedule gives each thread a contiguous chunk of the grid,
    so the (item, head) pairs go to the threads longest first, in a snake over
    the threads (by their blocks), each thread's pairs one chunk; with more
    pairs than threads, chunks are padded to equal size with a dummy item (no
    blocks, its results never read), appended to ``plan.work``."""
    hk = plan.num_kv_heads
    n = plan.work.size(0) * hk
    threads = omp_threads()
    if n <= threads:  # a pair per thread: any order
        key = (n, hk)
        order = _PAIRS.get(key)
        if order is None:
            pairs = torch.arange(n, dtype=torch.int32)
            order = _PAIRS[key] = torch.stack([pairs // hk, pairs % hk], 1)
        plan.buffers["order"] = order
        return
    work = plan.work.numpy()
    cost = np.repeat(work[:, _KB1] - work[:, _KB0], hk)
    pairs = np.argsort(-cost, kind="stable")
    rounds = -(-n // threads)
    k = np.arange(n)
    rnd, pos = k // threads, k % threads
    thread = np.where(rnd % 2 == 0, pos, threads - 1 - pos)
    dummy = work.shape[0]
    order = np.zeros((threads * rounds, 2), dtype=np.int64)
    order[:, 0] = dummy
    order[thread * rounds + rnd, 0] = pairs // hk
    order[thread * rounds + rnd, 1] = pairs % hk
    if (order[:, 0] == dummy).any():
        pad = np.zeros((1, _FIELDS), dtype=np.int32)
        pad[0, _QE] = 1
        plan.work = torch.from_numpy(np.concatenate([work, pad]))
    plan.buffers["order"] = torch.from_numpy(order.astype(np.int32))


def _row_stride(rows: int) -> int:
    """Rows per (item, KV head) in the partial results (see _paged_attention)."""
    return 1 << (rows - 1).bit_length()


def _scratch(plan: AttentionPlan) -> tuple[Tensor, Tensor, Tensor]:
    rows = plan.q_tile * (plan.num_heads // plan.num_kv_heads)
    w, hk, d = plan.work.shape[0], plan.num_kv_heads, plan.head_dim
    # Keyed by the shape: a plan made again (another block size) may have other items.
    key = ("scratch", w, rows)
    if key not in plan.buffers:
        with torch.inference_mode(False):
            plan.buffers[key] = (
                torch.empty(w * hk * _row_stride(rows), d, dtype=torch.float32),
                torch.empty(w * hk * _row_stride(rows), dtype=torch.float32),
                torch.empty(w * hk * _row_stride(rows), dtype=torch.float32),
            )
    return plan.buffers[key]


def _dummy(dtype: torch.dtype, name: str) -> Tensor:
    """A stand-in for a missing optional tensor (not read); one per argument,
    as a native plan takes no tensor twice."""
    return constant(
        ("attention_dummy", dtype, name), lambda: torch.zeros(1, dtype=dtype)
    )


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
    # A layer's calls after the step's first: the layer's entry (by its cache
    # object, kept alive by the entry) and the step's arguments, with no other
    # host work.
    # The native call takes the query and the output as passed ([T, H, D],
    # dense; its views [T H, D]) and checks every tensor; a call it refuses
    # takes the regular path below.
    layer = _ATTN_LAYERS.get(id(key_cache))
    if (
        layer is not None
        and layer[0] is key_cache
        and layer[1] is value_cache
        and alibi_slopes is None
        and s_aux is None
        and type(plan) is AttentionPlan
        and output.shape == query.shape == plan.qshape
    ):
        step = plan.buffers.get(layer[2])
        if step is not None and layer[3] == (
            scale,
            softcap,
            k_scale,
            v_scale,
            kv_cache_dtype,
        ):
            work, tok2, order, obuf, mbuf, lbuf = step
            entry, kc, vc, slopes, sinks = layer[4]
            with plan.lock:
                done = entry.call(
                    query,
                    kc,
                    vc,
                    block_table,
                    work,
                    tok2,
                    order,
                    slopes,
                    sinks,
                    output,
                    obuf,
                    mbuf,
                    lbuf,
                    query_start_loc,
                    seq_lens,
                )
            if done is not REFUSED:
                return
    if not isinstance(plan, AttentionPlan):
        raise TypeError("scheduler_metadata must come from get_scheduler_metadata")
    # Every call after a layer's first: the checks, cache views and kernel form
    # of an earlier call with the same caches (keyed by their storage, which
    # the kept views keep alive, and shape; the native call checks the tensors'
    # shapes, strides and dtypes, anything else runs the kernel), whatever the
    # step: the step's plan arrays and scratch are arguments.
    fast_key = None
    if (
        alibi_slopes is None
        and s_aux is None
        and output.is_contiguous()
        and output.shape == query.shape == plan.qshape
        and value_cache.shape == key_cache.shape
        and key_cache.dim() == 4
        and key_cache.size(1) == plan.num_kv_heads
    ):
        t = query.size(0)
        if t:
            bs = key_cache.size(2)
            if plan.buffers.get("block_size") != bs:
                with plan.lock:
                    if plan.buffers.get("block_size") != bs:
                        _plan_items(plan, bs)
            fast_key = (
                key_cache.data_ptr(),
                value_cache.data_ptr(),
                key_cache.shape,
                query.dtype,
                plan.isa,
                plan.q_tile,
                plan.num_heads,
                scale,
                softcap,
                kv_cache_dtype,
                k_scale,
                v_scale,
            )
            hit = _ATTN_FAST.get(fast_key)
            if hit is not None and output.is_contiguous() and query.is_contiguous():
                entry, kc, vc, slopes, sinks = hit
                # (A step key of the form: the plan's arguments for it.)
                skey = ("step", query.dtype, bs, plan.q_tile, plan.num_heads)
                _ATTN_LAYERS.pop(id(key_cache), None)
                _evict(_ATTN_LAYERS)
                _ATTN_LAYERS[id(key_cache)] = (
                    key_cache,
                    value_cache,
                    skey,
                    (scale, softcap, k_scale, v_scale, kv_cache_dtype),
                    hit,
                )
                with plan.lock:
                    step = plan.buffers.get(skey)
                    if step is None:
                        step = plan.buffers[skey] = (
                            plan.work,
                            _phase2_tokens(plan, False),
                            plan.buffers["order"],
                            *_scratch(plan),
                        )
                    work, tok2, order, obuf, mbuf, lbuf = step
                    done = entry.call(
                        query,
                        kc,
                        vc,
                        block_table,
                        work,
                        tok2,
                        order,
                        slopes,
                        sinks,
                        output,
                        obuf,
                        mbuf,
                        lbuf,
                        query_start_loc,
                        seq_lens,
                    )
                if done is not REFUSED:
                    return
    if kv_cache_dtype not in _FP8_KINDS:
        raise NotImplementedError(f"kv_cache_dtype={kv_cache_dtype!r}")
    fp8 = _FP8_KINDS[kv_cache_dtype]
    t, h, d = query.shape
    nb, hk, bs, d2 = key_cache.shape
    if (h, hk, d, t) != (
        plan.num_heads,
        plan.num_kv_heads,
        plan.head_dim,
        plan.num_tokens,
    ):
        raise ArgumentError("query/cache shapes don't match the scheduler metadata")
    if d2 != d or value_cache.shape != key_cache.shape or output.shape != query.shape:
        raise ArgumentError("cache/output shapes don't match the query")
    if query.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError(f"unsupported query dtype {query.dtype}")
    cache_dtype = torch.uint8 if fp8 else query.dtype
    if (
        key_cache.dtype != cache_dtype
        or value_cache.dtype != cache_dtype
        or output.dtype != query.dtype
    ):
        raise TypeError(
            "cache dtypes must be the query's (uint8 for fp8) and the output's the query's"
        )
    if fp8 and not (k_scale > 0 and v_scale > 0):
        raise ArgumentError("k_scale and v_scale must be positive")
    if query.stride(2) != 1:
        raise ArgumentError("query's last dim must be contiguous")
    if t == 0:
        return
    with plan.lock:
        if plan.buffers.get("block_size") != bs:
            _plan_items(plan, bs)
        obuf, mbuf, lbuf = _scratch(plan)
        k_cols = _k_cols(plan.isa)
        walk = _walk_block(bs)
        vnni_cache = not fp8 and _vnni_cache(plan.isa, key_cache)
        if vnni_cache:
            views = _vnni_views(key_cache, value_cache)
            if views is None:
                kc = key_cache.contiguous().view(nb, hk, d // 2, bs, 2)
                vc = value_cache.contiguous().view(nb, hk, bs // 2, d, 2)
                k_row0 = v_row0 = 0
            else:
                kc, vc, k_row0, v_row0 = views
            kc, vc = kc.flatten(3), vc.flatten(3)
        elif walk < bs:
            kc, vc, k_row0, v_row0 = _sub_block_views(
                key_cache, value_cache, k_cols, walk
            )
        else:
            kc, vc, k_row0, v_row0 = _cache_base(key_cache, value_cache, k_cols)
        # Flat over (block, KV head) (see _paged_attention).
        kc, vc = kc.flatten(0, 1), vc.flatten(0, 1)
        q2 = query.reshape(t * h, d)
        # AMX (bf16, VNNI) dots for the amx ISA, for items of AMX_MIN_ROWS rows or more
        # (see there); f32 vector dots otherwise. VNNI caches take vector dots
        # for one row only (the kernel reads its queries as [D/2, 2]).
        rows = plan.q_tile * (h // hk)
        vnni = (
            plan.isa == "amx"
            and query.dtype == torch.bfloat16
            and d % 2 == 0
            and walk % 2 == 0
            and (rows >= AMX_MIN_ROWS or (vnni_cache and rows > 1))
        )
        use_alibi = alibi_slopes is not None
        use_sink = s_aux is not None
        slopes = (
            alibi_slopes.to(torch.float32).contiguous()
            if use_alibi
            else _dummy(torch.float32, "slopes")
        )
        # f32 sinks: [H], converted per call (a 0-dim cast in the kernel fails).
        sinks = (
            s_aux.to(torch.float32).contiguous()
            if use_sink
            else _dummy(torch.float32, "sinks")
        )
        # (A dense new tensor: empty_like would keep a permuted layout.)
        out = (
            output
            if output.is_contiguous()
            else torch.empty(output.shape, dtype=output.dtype)
        )
        qsl_t = query_start_loc.to(torch.int32).contiguous()
        seqs_t = seq_lens.to(torch.int32).contiguous()
        args = (
            q2,
            kc,
            vc,
            block_table.to(torch.int32),
            plan.work,
            _phase2_tokens(plan, use_sink),
            plan.buffers["order"],
            slopes,
            sinks,
            out.view(t * h, d),
            obuf,
            mbuf,
            lbuf,
            qsl_t,
            seqs_t,
        )
        nsplit = plan.nsplit

        def prime():
            # Two tokens with nsplit items each over no blocks (nothing is read
            # from the caches), no direct stores, and phase 2 dummy rows (item
            # count 0: nothing done); every runtime size at least 2.
            w = 2 * nsplit
            work = torch.zeros(w, _FIELDS, dtype=torch.int32)
            work[:, _QB] = torch.arange(w, dtype=torch.int32) // nsplit
            work[:, _QE] = work[:, _QB] + 1
            return (
                torch.zeros(2 * h, d, dtype=query.dtype),
                kc,
                vc,
                torch.zeros(2, 2, dtype=torch.int32),
                work,
                torch.zeros(2, 3, dtype=torch.int32),
                torch.stack(
                    [
                        torch.arange(2, dtype=torch.int32),
                        torch.zeros(2, dtype=torch.int32),
                    ],
                    1,
                ),
                slopes,
                sinks,
                torch.empty(2 * h, d, dtype=query.dtype),
                torch.empty(w * hk * _row_stride(rows), d, dtype=torch.float32),
                torch.empty(w * hk * _row_stride(rows), dtype=torch.float32),
                torch.empty(w * hk * _row_stride(rows), dtype=torch.float32),
                torch.zeros(3, dtype=torch.int32),
                torch.zeros(2, dtype=torch.int32),
            )

        bound = (
            hl.constexpr(float(scale)),
            hl.constexpr(float(softcap) if softcap else 0.0),
            hl.constexpr(h // hk),
            hl.constexpr(plan.q_tile),
            hl.constexpr(walk),
            hl.constexpr(bs // walk),
            hl.constexpr(k_row0),
            hl.constexpr(v_row0),
            hl.constexpr(vnni),
            hl.constexpr(use_alibi),
            hl.constexpr(use_sink),
            hl.constexpr(fp8),
            hl.constexpr(float(k_scale) if fp8 else 1.0),
            hl.constexpr(float(v_scale) if fp8 else 1.0),
            hl.constexpr(k_cols),
            hl.constexpr(vnni_cache),
            hl.constexpr(hk),
            hl.constexpr(_row_stride(rows)),
        )
        # Leading runtime dims: q, the block table (both), work, tok, the grid
        # order, out, the partial results, the query starts and KV lengths.
        runtime = {
            0: 1,
            3: 2,
            4: 1,
            5: 1,
            6: 1,
            9: 1,
            10: 1,
            11: 1,
            12: 1,
            13: 1,
            14: 1,
        }
        # The native call takes the query and the output as [T, H, D] (dense).
        views = [None] * len(args)
        views[0] = views[9] = (-1, h, d)
        entry = _rows_entry(
            _PREPARED, _attention_kernel(), args, bound, runtime, prime, views
        )
        caller = (query, *args[1:9], out, *args[10:])
        if entry.call(*caller) is REFUSED:
            _attention_kernel()(*args, *bound)
        if out is not output:
            output.copy_(out)
        elif (
            fast_key is not None
            and block_table.dtype == torch.int32
            and qsl_t is query_start_loc
            and seqs_t is seq_lens
            # Views of the caches themselves, not of copies made for this call.
            and kc.untyped_storage().data_ptr()
            == key_cache.untyped_storage().data_ptr()
            and vc.untyped_storage().data_ptr()
            == value_cache.untyped_storage().data_ptr()
        ):
            if entry.native:
                _evict(_ATTN_FAST)
                # (The cache views keep the caches alive while the entry is kept.)
                _ATTN_FAST[fast_key] = (entry, kc, vc, slopes, sinks)

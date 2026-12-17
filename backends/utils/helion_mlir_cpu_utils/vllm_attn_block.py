"""Llama's attention block as one kernel: the query/key/value projection, the
rotary embedding of q and k, the write of k and v into vLLM's paged KV cache, paged
attention and the output projection (:class:`FusedAttention`).

The projection's columns are permuted at packing into *blocks* of 32: 16
elements ``i`` of a head's first half, then their rotary partners ``i +
head_dim / 2``. Any run of blocks is closed under the rotation, so a thread may
have any multiple of 32 columns (for Llama-3.1-8B's 6144 on 64 threads, one panel
of 96), whatever the head size. Keys and values are spread over the panels, so the
threads share the cache's scattered stores.

With a per-head RMSNorm of q and k (Qwen3), a head's blocks lie on several threads:
the projection also stores each block's sum of squares, and past the barrier the
rotation adds those of its head.

The rows run in tiles of a few fixed heights, so a few compiles serve every row
count. A thread has whole panels with all their rows, except in long prompts, where
two threads may share the rows of two panels (:data:`_SPLIT`).
"""

from __future__ import annotations

import functools
import threading
from typing import TYPE_CHECKING
from typing import NamedTuple

import helion
import helion.language as hl
from helion_mlir_backend import output_pool
import torch

from .kernels import omp_threads
from .matmul import _OUT_CHECK_WARNINGS
from .matmul import BLOCK_K
from .matmul import BLOCK_M
from .matmul import BLOCK_N
from .matmul import pack_b_vnni_t
from .matmul import shared_rows_from
from .vllm_paged_attention import _FIELDS
from .vllm_paged_attention import _QE
from .vllm_paged_attention import ON_CLEAR
from .vllm_paged_attention import WRITE_GROUP
from .vllm_paged_attention import AttentionPlan
from .vllm_paged_attention import _exp_bf16
from .vllm_paged_attention import _masked_scores
from .vllm_paged_attention import _phase2_tokens
from .vllm_paged_attention import _plan_items
from .vllm_paged_attention import _rescaled
from .vllm_paged_attention import _row_stride
from .vllm_paged_attention import _scratch
from .vllm_paged_attention import _vnni_cache
from .vllm_paged_attention import _vnni_views
from .vllm_paged_attention import check_slots
from .vllm_paged_attention import clears
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import Entry
from .vllm_prepared import Form
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import require
from .vllm_rope import head_sum
from .vllm_rope import inverse_rms
from .vllm_rope import norm_pieces
from .vllm_rope import piece_sums

if TYPE_CHECKING:
    from torch import Tensor

# Elements of a half head per column block: one 64-byte vector of f32.
_HALF = BLOCK_N // 2
# What a column block holds.
_Q, _K, _V = 0, 1, 2


def _attention_block(
    x3: Tensor,
    stage: Tensor,
    weight: Tensor,
    dest: Tensor,
    positions: Tensor,
    cos_sin: Tensor,
    slots: Tensor,
    cache: Tensor,
    q: Tensor,
    bt: Tensor,
    work: Tensor,
    tok: Tensor,
    order: Tensor,
    obuf: Tensor,
    mbuf: Tensor,
    lbuf: Tensor,
    qsl: Tensor,
    seqs: Tensor,
    out: Tensor,
    o_weight: Tensor,
    sums: Tensor | None,
    place: Tensor | None,
    norm: Tensor | None,
    block: hl.constexpr,
    half: hl.constexpr,
    heads: hl.constexpr,
    kv_heads: hl.constexpr,
    group: hl.constexpr,
    k_row: hl.constexpr,
    v_row: hl.constexpr,
    slots_end: hl.constexpr,
    q_tile: hl.constexpr,
    stride: hl.constexpr,
    scale: hl.constexpr,
    eps: hl.constexpr,
    norm_v: hl.constexpr,
    stores_kv: hl.constexpr,
) -> Tensor:
    """The phases, a barrier after each:

    1. the projection of ``x3`` ``[M, K/2, 2]`` with ``weight`` ``[N/P, K/2, P, 2]``
       (columns in blocks, see the module docstring), rounded to bf16 into
       ``stage`` ``[M, N/P, P]``;
    2. on the same thread, per block its rotation and store: queries into ``q``
       ``[M * HQ, D]``, keys and values into the KV cache. ``dest`` ``[N/32, 3]`` has
       a block's kind (0 q, 1 k, 2 v), head and 16 elements of the half head;
       ``cos_sin`` is ``[L, 2, half/16, 8, 2]``, read at ``positions``. ``cache``
       ``[NB * HK, rows, 2 * block]`` (:func:`cache_rows`) holds a cache block's K
       (``[D/2, block, 2]``) from row ``k_row`` and its V (``[block/2, D, 2]``) from
       row ``v_row`` of rows of ``2 * D``. ``slots`` ``[M]``: negative
       or past ``slots_end``: not stored. 16 tokens on consecutive slots from a
       multiple of 16 (a prompt's) go as whole lines, others one by one;
    3. the attention's work items, as
       :func:`~.vllm_paged_attention._paged_attention` runs them (``bt``, ``work``,
       ``tok``, ``order``, ``obuf``, ``mbuf``, ``lbuf``, ``qsl`` and ``seqs`` are its
       arguments), into ``out`` ``[M, HK, HQ/HK * D]``;
    4. the tokens whose KV blocks were split over items, or of a partial tile;
    5. ``out`` projected with ``o_weight`` ``[N_o/P_o, HQ * D / 2, P_o, 2]``: the
       result ``[M, N_o/P_o, P_o]``.

    With a q/k norm (None without one) phase 1 also stores each block's sum of
    squares in ``sums`` ``[HQ + 2 HK, half/16, M]``, at ``place`` ``[N/32]``: its
    head in qkv times the parts, plus its part (the rows innermost: a block's sums
    of a tile are lines of their own, not shared with the threads of the row's
    other blocks). Phase 2 scales q and k before the rotation by ``1 / sqrt(mean
    of squares + eps)`` of their head and by ``norm`` ``[2, half/16, 2, 8, 2]``
    (f32; q's weight, then k's); with ``norm_v`` v by the former alone.

    Without ``stores_kv`` the projection has q's columns only, ``slots`` isn't read
    and the cache holds the step's keys and values already."""
    m, k_pairs, _ = x3.shape
    k_pairs = hl.specialize(k_pairs)
    hl.specialize(x3.size(2))
    panels = hl.specialize(weight.size(0))
    hl.specialize(weight.size(1))
    panel = hl.specialize(weight.size(2))
    hl.specialize(weight.size(3))
    hl.specialize(stage.size(1))
    hl.specialize(stage.size(2))
    hl.specialize(dest.size(0))
    hl.specialize(dest.size(1))
    hl.specialize(cos_sin.size(0))
    hl.specialize(cos_sin.size(1))
    hl.specialize(cos_sin.size(2))
    hl.specialize(cos_sin.size(3))
    hl.specialize(cos_sin.size(4))
    hl.specialize(cache.size(0))
    hl.specialize(cache.size(1))
    hl.specialize(cache.size(2))
    hl.specialize(q.size(1))
    hl.specialize(work.size(1))
    hl.specialize(tok.size(1))
    hl.specialize(order.size(1))
    hl.specialize(obuf.size(1))
    hl.specialize(out.size(1))
    hl.specialize(out.size(2))
    o_panels = hl.specialize(o_weight.size(0))
    o_pairs = hl.specialize(o_weight.size(1))
    o_panel = hl.specialize(o_weight.size(2))
    hl.specialize(o_weight.size(3))
    # These views are of buffers the kernel writes: read them only in a phase after
    # the writing one, past a barrier. Without one between, the kernel is refused.
    # The stage as blocks of pairs of elements (written as whole panels: a product
    # stored through a reshape of a partial tile loses AMX).
    parts = stage.view(stage.size(0), stage.size(1), stage.size(2) // 32, 2, 8, 2)
    if sums is not None:
        # (No view of ``sums`` here: in an ``if`` it takes the calls off the native
        # path.)
        hl.specialize(sums.size(0))
        hl.specialize(sums.size(1))
        hl.specialize(place.size(0))
        hl.specialize(norm.size(0))
        hl.specialize(norm.size(1))
        hl.specialize(norm.size(2))
        hl.specialize(norm.size(3))
        hl.specialize(norm.size(4))
    # The cache as rows of V (``cache`` has K's: reading either through rows of
    # another length would take its product off AMX).
    values = cache.view(
        cache.size(0),
        cache.size(1) * cache.size(2) // (2 * q.size(1)),
        2 * q.size(1),
    )
    # The attention's output as the last projection's K pairs.
    out3 = out.view(out.size(0), out.size(1) * out.size(2) // 2, 2)
    result = output_pool.empty((m, o_panels, o_panel), dtype=x3.dtype, device=x3.device)
    # (Host names for the loops' bounds: an expression keeps calls off the native path.)
    staged, attended = stage.size(0), out.size(0)
    for tg, tm in hl.tile([panels, m]):
        for tp in hl.tile(tg.begin, tg.end, block_size=1):
            acc = hl.zeros([tm, tp, panel], dtype=torch.float32)
            for tk in hl.tile(k_pairs):
                acc = acc + torch.einsum(
                    "mcv,bcnv->mbn", x3[tm, tk, :], weight[tp, tk, :, :]
                )
            stage[tm, tp, :] = acc.to(stage.dtype)
            if sums is not None:
                # (From the stage, the parameter and not its view: summed from
                # ``acc``, the product is computed again in each of the sums' tiles.
                # The tile's rows at once, with ``tm`` and ``tp`` as in the store: the
                # phase runs in parallel only if every access of the stage has the
                # grid's own indices in the same form.)
                for piece in hl.grid(panel // 32):
                    y = stage[tm, tp, piece * 32 + hl.arange(32)]
                    y = y.to(torch.float32)
                    at = place[tp.begin * (panel // 32) + piece]
                    e = head_sum(piece_sums(y * y)).sum(-1).sum(-1)  # [rows]
                    sums[at // (half // 16), at % (half // 16), tm] = e
    # The same tiles again: a thread finds its part of the stage in its cache.
    hl.barrier()
    for th, tr in hl.tile([panels, staged]):
        for pp in hl.grid(th.begin, th.end):
            for j in hl.grid(panel // 32):
                what = dest[pp * (panel // 32) + j, 0]
                head = dest[pp * (panel // 32) + j, 1]
                part = dest[pp * (panel // 32) + j, 2]
                if what == 0:
                    for t in hl.grid(tr.begin, tr.end):
                        p = positions[t]
                        p = torch.where((p >= 0) & (p < cos_sin.size(0)), p, 0)
                        cos = cos_sin[p, 0, part, :, :].to(torch.float32).reshape(16)
                        sin = cos_sin[p, 1, part, :, :].to(torch.float32).reshape(16)
                        q1 = parts[t, pp, j, 0, :, :].to(torch.float32).reshape(16)
                        q2 = parts[t, pp, j, 1, :, :].to(torch.float32).reshape(16)
                        if sums is not None:
                            qe = sums[head, :, t]
                            qms = head_sum(qe.reshape(1, 1, half // 16)).reshape(())
                            qr = inverse_rms(qms * (0.5 / half) + eps)
                            q1 = q1 * qr * norm[0, part, 0, :, :].reshape(16)
                            q2 = q2 * qr * norm[0, part, 1, :, :].reshape(16)
                        q[t * heads + head, part * 16 + hl.arange(16)] = (
                            q1 * cos - q2 * sin
                        ).to(q.dtype)
                        q[t * heads + head, half + part * 16 + hl.arange(16)] = (
                            q2 * cos + q1 * sin
                        ).to(q.dtype)
                elif stores_kv:
                    for ts in hl.tile(tr.begin, tr.end, block_size=16):
                        # (Rows past the last repeat it: not consecutive.)
                        rows = torch.clamp(ts.begin + hl.arange(16), max=ts.end - 1)
                        sl = slots[rows]
                        s0 = slots[ts.begin]
                        gap = torch.amax(torch.abs(sl - s0 - hl.arange(16)))
                        if (s0 >= 0) & (s0 < slots_end) & (s0 % 16 == 0) & (gap == 0):
                            b = s0 // block
                            r = s0 % block
                            rs = ts.begin + hl.arange(16)
                            if what == 1:
                                ps = positions[rs]
                                ps = torch.where(
                                    (ps >= 0) & (ps < cos_sin.size(0)), ps, 0
                                )
                                kat = k_row + part * 8
                                klanes = 2 * r + hl.arange(32)
                                if sums is not None:
                                    ke = sums[heads + head, :, rs].permute(1, 0)
                                    kms = head_sum(ke.reshape(1, 16, half // 16))
                                    kr16 = inverse_rms(kms * (0.5 / half) + eps)
                                    kr16 = kr16.reshape(16, 1)
                                # A row of the block per pair of elements.
                                for c in hl.grid(8):
                                    cs = cos_sin[ps, 0, part, c, :].to(torch.float32)
                                    sn = cos_sin[ps, 1, part, c, :].to(torch.float32)
                                    f1 = parts[rs, pp, j, 0, c, :].to(torch.float32)
                                    f2 = parts[rs, pp, j, 1, c, :].to(torch.float32)
                                    if sums is not None:
                                        f1 = f1 * kr16 * norm[1, part, 0, c, :]
                                        f2 = f2 * kr16 * norm[1, part, 1, c, :]
                                    k1 = (f1 * cs - f2 * sn).to(cache.dtype)
                                    k2 = (f2 * cs + f1 * sn).to(cache.dtype)
                                    kr = kat + c
                                    cache[b * kv_heads + head, kr, klanes] = k1.reshape(
                                        32
                                    )
                                    kr2 = kr + half // 2
                                    cache[b * kv_heads + head, kr2, klanes] = (
                                        k2.reshape(32)
                                    )
                            else:
                                # A row of the block per pair of tokens.
                                vat = (v_row + r // 2) * 4 * half + 32 * part
                                for e in hl.grid(8):
                                    two = ts.begin + e * 2 + hl.arange(2)
                                    v1 = parts[two, pp, j, 0, :, :].reshape(2, 16)
                                    v2 = parts[two, pp, j, 1, :, :].reshape(2, 16)
                                    if norm_v:
                                        ve = sums[heads + kv_heads + head, :, two]
                                        ve = ve.permute(1, 0)
                                        vms = head_sum(ve.reshape(1, 2, half // 16))
                                        vr = inverse_rms(vms * (0.5 / half) + eps)
                                        vr = vr.reshape(2, 1)
                                        v1 = (v1.to(torch.float32) * vr).to(cache.dtype)
                                        v2 = (v2.to(torch.float32) * vr).to(cache.dtype)
                                    lo = vat + e * 4 * half
                                    hi = lo + 2 * half
                                    run = hl.arange(32)
                                    cache[
                                        b * kv_heads + head,
                                        lo // (2 * block),
                                        lo % (2 * block) + run,
                                    ] = v1.permute(1, 0).reshape(32)
                                    cache[
                                        b * kv_heads + head,
                                        hi // (2 * block),
                                        hi % (2 * block) + run,
                                    ] = v2.permute(1, 0).reshape(32)
                        else:
                            for tt in hl.grid(ts.begin, ts.end):
                                si = slots[tt]
                                if (si >= 0) & (si < slots_end):
                                    bk = si // block
                                    rt = si % block
                                    if what == 1:
                                        pt = positions[tt]
                                        pt = torch.where(
                                            (pt >= 0) & (pt < cos_sin.size(0)), pt, 0
                                        )
                                        if sums is not None:
                                            te = sums[heads + head, :, tt]
                                            tms = head_sum(
                                                te.reshape(1, 1, half // 16)
                                            ).reshape(())
                                            tr1 = inverse_rms(tms * (0.5 / half) + eps)
                                        # K's pairs of elements lie a block's row apart.
                                        for u in hl.grid(8):
                                            ct = cos_sin[pt, 0, part, u, :].to(
                                                torch.float32
                                            )
                                            st = cos_sin[pt, 1, part, u, :].to(
                                                torch.float32
                                            )
                                            g1 = parts[tt, pp, j, 0, u, :].to(
                                                torch.float32
                                            )
                                            g2 = parts[tt, pp, j, 1, u, :].to(
                                                torch.float32
                                            )
                                            if sums is not None:
                                                g1 = g1 * tr1 * norm[1, part, 0, u, :]
                                                g2 = g2 * tr1 * norm[1, part, 1, u, :]
                                            line = k_row + part * 8 + u
                                            lane = 2 * rt + hl.arange(2)
                                            cache[bk * kv_heads + head, line, lane] = (
                                                g1 * ct - g2 * st
                                            ).to(cache.dtype)
                                            cache[
                                                bk * kv_heads + head,
                                                line + half // 2,
                                                lane,
                                            ] = (g2 * ct + g1 * st).to(cache.dtype)
                                    else:
                                        w1 = (
                                            (v_row + rt // 2) * 4 * half
                                            + 32 * part
                                            + rt % 2
                                        )
                                        w2 = w1 + 2 * half
                                        every = 2 * hl.arange(16)
                                        own = bk * kv_heads + head
                                        z1 = parts[tt, pp, j, 0, :, :].reshape(16)
                                        if norm_v:
                                            ze = sums[heads + kv_heads + head, :, tt]
                                            zms = head_sum(
                                                ze.reshape(1, 1, half // 16)
                                            ).reshape(())
                                            zr = inverse_rms(zms * (0.5 / half) + eps)
                                            z1 = (z1.to(torch.float32) * zr).to(
                                                cache.dtype
                                            )
                                        cache[
                                            own,
                                            w1 // (2 * block),
                                            w1 % (2 * block) + every,
                                        ] = z1
                                        z2 = parts[tt, pp, j, 1, :, :].reshape(16)
                                        if norm_v:
                                            z2 = (z2.to(torch.float32) * zr).to(
                                                cache.dtype
                                            )
                                        cache[
                                            own,
                                            w2 // (2 * block),
                                            w2 % (2 * block) + every,
                                        ] = z2
    hl.barrier()
    for g in hl.grid(order.size(0)):
        w = order[g, 0]
        hk = order[g, 1]
        req = work[w, 0]
        qb = work[w, 1]
        qe = work[w, 2]
        kvl = seqs[req]
        p0 = kvl - qsl[req + 1] + qb
        kb0 = work[w, 5]
        kb1 = work[w, 6]
        lo = work[w, 7]
        hi = work[w, 8]
        # (Rows past the item's tokens repeat its last: finite, never stored.)
        tokens = torch.minimum(qb + hl.arange(q_tile), qe - 1)
        ri = hl.arange(q_tile * group)
        each = torch.minimum(qb + ri // group, qe - 1)
        qt = q[each * heads + hk * group + ri % group, :]
        qpos = p0 + ri // group
        top = hl.full([q_tile * group], -3.4028234663852886e38, dtype=torch.float32)
        total = hl.zeros([q_tile * group], dtype=torch.float32)
        acc = hl.zeros([q_tile * group, 2 * half], dtype=torch.float32)
        for j in hl.grid(kb0, kb1):
            blk = bt[req, j] * kv_heads + hk
            kp = cache[blk, k_row : k_row + half, :].reshape(half, block, 2)
            vp = values[blk, v_row : v_row + block // 2, :].reshape(
                block // 2, 2 * half, 2
            )
            s = hl.zeros([q_tile * group, block], dtype=torch.float32)
            s = s + torch.einsum("mcv,cnv->mn", qt.reshape(qt.size(0), half, 2), kp)
            kpos = j * block + hl.arange(block)
            s = _masked_scores(s * scale, kpos, qpos, lo, hi, kvl)
            maxima = torch.amax(s, dim=-1)
            # At every new maximum, as in _paged_attention. (Not "> 0": a NaN row
            # must open this too.)
            if torch.logical_not(torch.amax(maxima - top) <= 0.0):
                scaled = _rescaled(top, maxima, total, acc)
                top = scaled[0]
                total = scaled[1]
                acc = scaled[2]
            p = _exp_bf16(s - top[:, None])
            p3 = p.to(q.dtype).reshape(q_tile * group, block // 2, 2)
            acc = acc + torch.einsum("mcv,cnv->mn", p3, vp)
            total = total + p.sum(-1)
        mean = acc / (total[:, None] + 1.0e-37)
        if work[w, 9] == 1:
            out[tokens, hk, :] = mean.reshape(q_tile, 2 * group * half).to(out.dtype)
        else:
            pr = (w * kv_heads + hk) * stride + ri
            obuf[pr, :] = mean
            mbuf[pr] = top
            lbuf[pr] = total
    hl.barrier()
    # Tokens whose blocks were split over items, or of a part of a query tile.
    # (One grid dim: the one dummy row of a step without such tokens starts no threads.)
    for e in hl.grid(tok.size(0)):
        kh = tok[e, 3]
        w0 = tok[e, 0]
        ns = tok[e, 2]
        token = work[w0, 1] + tok[e, 1]
        r0 = tok[e, 1] * group + hl.arange(group)
        if ns == 1:
            one = obuf[(w0 * kv_heads + kh) * stride + r0, :]
            out[token, kh, :] = one.reshape(2 * group * half).to(out.dtype)
        elif ns > 1:
            mx = mbuf[(w0 * kv_heads + kh) * stride + r0]
            for s1 in hl.grid(1, ns):
                mx = torch.maximum(mx, mbuf[((w0 + s1) * kv_heads + kh) * stride + r0])
            num = hl.zeros([group, 2 * half], dtype=torch.float32)
            den = hl.zeros([group], dtype=torch.float32)
            for s2 in hl.grid(ns):
                at = ((w0 + s2) * kv_heads + kh) * stride + r0
                wgt = lbuf[at] * torch.exp(mbuf[at] - mx)
                num = num + obuf[at, :] * wgt[:, None]
                den = den + wgt
            both = num / (den[:, None] + 1.0e-37)
            out[token, kh, :] = both.reshape(2 * group * half).to(out.dtype)
    hl.barrier()
    for tw, tn in hl.tile([o_panels, attended]):
        for tq in hl.tile(tw.begin, tw.end, block_size=1):
            oacc = hl.zeros([tn, tq, o_panel], dtype=torch.float32)
            for tc in hl.tile(o_pairs):
                oacc = oacc + torch.einsum(
                    "mcv,bcnv->mbn", out3[tn, tc, :], o_weight[tq, tc, :, :]
                )
            result[tn, tq, :] = oacc.to(result.dtype)
    return result


class GemmTiles(NamedTuple):
    """Columns per panel, panels and rows per tile, and K pairs per chunk."""

    panel: int
    panels: int
    tile_m: int
    k_chunk: int


class RowTiles(NamedTuple):
    """What a call's row count changes in its compile: rows per tile, and over how
    many threads a panel's rows are split (each then has as many panels)."""

    tile_m: int
    split: int


# Up to 16 and 32 rows one tile of all rows (a tile register of rows or two, the
# rest padded), then tiles of a fixed height. From a product's
# :func:`~.matmul.shared_rows_from` rows two threads share the rows of two of its
# panels: each reads half the activation, which other threads have just written, for
# a second reading of the panels.
_FEW = (RowTiles(BLOCK_M // 2, 1), RowTiles(BLOCK_M, 1))
_MANY = RowTiles(128, 1)
_SPLIT = RowTiles(64, 2)


def row_tiles(rows: int, shared_from: int) -> RowTiles:
    for few in _FEW:
        if rows <= few.tile_m:
            return few
    return _MANY if rows < shared_from else _SPLIT


def panel_columns(n: int) -> int:
    """Columns of the packed panels of a projection to ``n`` columns: the widest
    with which the threads finish soonest."""
    threads = omp_threads()
    panels = [p for p in range(BLOCK_N, 512 + 1, BLOCK_N) if n % p == 0]
    finish = {p: -(-(n // p) // threads) * p for p in panels}
    return max(p for p in panels if finish[p] == min(finish.values()))


def gemm_tiles(rows: RowTiles, k: int, n: int, panel: int) -> GemmTiles:
    """The tiles of a projection to ``n`` columns packed in panels of ``panel``, the
    same for every row count. Few rows take short chunks of K."""
    # (An odd number of panels can't be shared in pairs.)
    split = rows.split if n // panel % rows.split == 0 else 1
    chunk = _k_chunk(k // 2, 64 if rows in _FEW else 2048)
    return GemmTiles(panel, split, rows.tile_m, chunk)


def _k_chunk(pairs: int, most: int) -> int:
    """The largest divisor of ``pairs`` up to ``most`` that is a multiple of an AMX
    step."""
    step = BLOCK_K // 2
    return next(
        c for c in range(min(most, pairs) // step * step, 0, -step) if pairs % c == 0
    )


@functools.cache
def _block_kernel(qkv: GemmTiles, o: GemmTiles) -> helion.Kernel:
    # The rotation's rows go one by one or in groups of 16, so the projection's tiles
    # give a thread its part of the stage.
    stage = (qkv.panels, qkv.tile_m)
    sizes = [*stage, qkv.k_chunk, *stage, o.panels, o.tile_m, o.k_chunk]
    return helion.kernel(
        _attention_block,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=sizes),
        ignore_warnings=_OUT_CHECK_WARNINGS,
    )


def column_blocks(
    q_heads: int, kv_heads: int, head_dim: int
) -> list[tuple[int, int, int]]:
    """``(what, head, part)`` of each block of 32 columns, in packing order:
    the k and v blocks (none for 0 ``kv_heads``) spread evenly between the q blocks."""
    parts = head_dim // BLOCK_N
    q = [(_Q, h, c) for h in range(q_heads) for c in range(parts)]
    kv = [(w, h, c) for w in (_K, _V) for h in range(kv_heads) for c in range(parts)]
    keyed = [((i + 1) / len(q), 0, b) for i, b in enumerate(q)]
    keyed += [((i + 1) / len(kv), 1, b) for i, b in enumerate(kv)]
    return [b for _, _, b in sorted(keyed)]


def column_places(
    blocks: list[tuple[int, int, int]], q_heads: int, kv_heads: int
) -> list[int]:
    """Per column block where it is in qkv: its head (q's, k's, then v's) and part."""
    first = {_Q: 0, _K: q_heads, _V: q_heads + kv_heads}
    parts = max(part for _, _, part in blocks) + 1
    return [(first[what] + head) * parts + part for what, head, part in blocks]


class _Buffer:
    """A buffer reused by every layer's call (under the block's lock)."""

    def __init__(self, dtype: torch.dtype = torch.bfloat16) -> None:
        self._dtype = dtype
        self._flat: Tensor | None = None
        self._views: dict[tuple[int, int], Tensor] = {}

    def get(self, rows: int, cols: int) -> Tensor:
        view = self._views.get((rows, cols))
        if view is None:
            size = rows * cols
            if self._flat is None or self._flat.numel() < size:
                with torch.inference_mode(False):  # written in and out of it
                    self._flat = torch.zeros(
                        1 << (size - 1).bit_length(), dtype=self._dtype
                    )
                self._views.clear()
            if len(self._views) >= 256:
                self._views.clear()
            view = self._views[rows, cols] = self._flat[:size].view(rows, cols)
        return view

    def clear(self) -> None:
        self._flat = None
        self._views.clear()


def cache_rows(
    key_cache: Tensor, value_cache: Tensor
) -> tuple[Tensor, int, int] | None:
    """The one tensor whose row windows the VNNI caches ``[NB, HK, BS, D]`` are, as
    rows of ``2 BS`` elements per (block, KV head); the row where a block's K starts,
    and the row of ``2 D`` elements where its V does. None for other caches, those
    whose blocks are walked in sub-blocks (``SUB_BLOCK_MAX``) included."""
    nb, hk, bs, d = key_cache.shape
    if (
        value_cache.shape != key_cache.shape
        or value_cache.dtype != key_cache.dtype
        or not _vnni_cache("amx", key_cache)
        or bs % WRITE_GROUP
        or d % BLOCK_N
    ):
        return None
    views = _vnni_views(key_cache, value_cache)
    if views is None:
        return None
    keys, values, k_row, v_row = views
    if keys.data_ptr() != values.data_ptr() or keys.numel() != values.numel():
        return None
    return keys.view(nb * hk, -1, 2 * bs), k_row, v_row


def _merged(plan: AttentionPlan) -> Tensor:
    """``_phase2_tokens``' rows once per KV head, the head last."""
    tok, heads = _phase2_tokens(plan, False), plan.num_kv_heads
    if tok.size(0) == 1 and tok[0, 2] == 0:
        return torch.nn.functional.pad(tok, (0, 1))
    head = torch.arange(heads, dtype=torch.int32).repeat(tok.size(0))
    return torch.cat([tok.repeat_interleave(heads, 0), head[:, None]], 1)


def _step_arrays(plan: AttentionPlan, block: int) -> tuple[Tensor, ...]:
    """``work``, ``tok``, ``order``, ``obuf``, ``mbuf`` and ``lbuf`` of ``plan``'s
    step (:func:`_attention_block`), made at its first layer."""
    arrays = plan.buffers.get(("block_step", block))
    if arrays is None:
        with plan.lock:
            if plan.buffers.get("block_size") != block:
                _plan_items(plan, block)
            arrays = plan.buffers["block_step", block] = (
                plan.work,
                _merged(plan),
                plan.buffers["order"],
                *_scratch(plan),
            )
    return arrays


# The phases' buffers, shared by the layers' blocks: one call at a time.
_LOCK = threading.Lock()
_STAGE = _Buffer()
_QUERIES = _Buffer()
_OUTPUTS = _Buffer()


class _ColumnsFirst(_Buffer):
    """A :class:`_Buffer` whose ``get(rows, cols)`` is laid out ``[cols, rows]``."""

    def get(self, rows: int, cols: int) -> Tensor:
        return super().get(cols, rows)


# The q/k norm's sums, the rows innermost (see ``_attention_block``).
_SUMS = _ColumnsFirst(torch.float32)


def _free_buffers() -> None:
    with _LOCK:
        for buffer in (_STAGE, _QUERIES, _OUTPUTS, _SUMS):
            buffer.clear()


ON_CLEAR.append(_free_buffers)
# By tiles, sizes, the cache's layout and the query tile.
_PREPARED = Prepared()


def _unread_slots() -> Tensor:
    """The slots of a block that stores no keys and values. The kernel never reads
    them, so its native call takes them at their priming size only."""
    return constant(
        ("unread_slots",), lambda: torch.full((PRIME_ROWS,), -1, dtype=torch.int64)
    )


class FusedAttention:
    """Llama's attention block: ``qkv`` ``[(HQ + 2 HK) D, K]`` and ``o`` ``[N, HQ
    D]`` (bf16, no bias) packed for :func:`_attention_block`. ``q_norm`` and ``k_norm``
    ``[D]`` (both or neither): the weights of an RMSNorm of each head of q and k before
    the rotation (Qwen3); ``norm_v``: v gets one too, without a weight.

    Without ``stores_kv`` the block reads the keys and values another layer stored in
    this step: ``qkv`` is q's projection ``[HQ D, K]``, and there's no ``k_norm``.
    Weights it can't take raise here (ValueError), not at a call.

    All blocks share the buffers between the phases, which grow with the rows of the
    longest step (a power of two) and stay until
    :func:`~.vllm_paged_attention.clear_fast_paths`. A lock lets one call run at a
    time. A step's plan also has buffers, which
    :func:`~.vllm_paged_attention.attention_with_kv_cache` guards by another lock:
    don't run the two at once with the same plan."""

    _norm: tuple[Tensor, Tensor] | None = None
    _eps = 0.0
    _norm_v, _stores_kv = False, True

    def __init__(
        self,
        qkv: Tensor,
        o: Tensor,
        q_heads: int,
        kv_heads: int,
        head_dim: int,
        q_norm: Tensor | None = None,
        k_norm: Tensor | None = None,
        norm_eps: float = 1e-6,
        norm_v: bool = False,
        stores_kv: bool = True,
    ) -> None:
        stored = kv_heads if stores_kv else 0  # heads of k and of v in qkv
        require(
            qkv.dtype == o.dtype == torch.bfloat16
            and qkv.dim() == o.dim() == 2
            and qkv.shape[0] == (q_heads + 2 * stored) * head_dim
            and o.shape[1] == q_heads * head_dim
            and q_heads > kv_heads
            and q_heads % kv_heads == 0
            and not (
                head_dim % BLOCK_N or qkv.shape[1] % BLOCK_K or o.shape[0] % BLOCK_N
            ),
            "FusedAttention",
            f"takes bf16 qkv [(HQ + 2 HK) D, K] and o [N, HQ D], D, K and N multiples "
            f"of 32, HQ > HK; got {tuple(qkv.shape)} of {qkv.dtype}, {tuple(o.shape)} "
            f"of {o.dtype}, {q_heads} and {kv_heads} heads of {head_dim}"
            f"{'' if stores_kv else ', without k and v (qkv [HQ D, K])'}",
        )
        norms = [w for w in (q_norm, k_norm) if w is not None]
        both = len(norms) == 2 if stores_kv else k_norm is None
        require(
            (not norms or both) and all(w.shape == (head_dim,) for w in norms),
            "FusedAttention",
            f"takes q_norm and k_norm [{head_dim}], both or neither (without k and v "
            f"no k_norm), got "
            f"{[None if w is None else tuple(w.shape) for w in (q_norm, k_norm)]}",
        )
        require(
            not norm_v or (stores_kv and norms),
            "FusedAttention",
            "norm_v needs a layer with v, q_norm and k_norm",
        )
        require(
            not norms or norm_pieces(head_dim) > 0,
            "FusedAttention",
            f"a q/k norm needs heads of 32 times a power of 2, got {head_dim}",
        )
        self.n, self.k = map(int, qkv.shape)
        self.n_out, self.k_out = map(int, o.shape)
        self.q_heads, self.kv_heads, self.head_dim = q_heads, kv_heads, head_dim
        self._norm_v, self._stores_kv = norm_v, stores_kv
        blocks = column_blocks(q_heads, stored, head_dim)
        first = {_Q: 0, _K: q_heads, _V: q_heads + kv_heads}
        columns = [
            (first[what] + head) * head_dim + part * _HALF + i + partner
            for what, head, part in blocks
            for partner in (0, head_dim // 2)
            for i in range(_HALF)
        ]
        with torch.inference_mode(False):
            self._dest = torch.tensor(blocks, dtype=torch.int32)
            if norms:
                halves = torch.stack([w.detach().float() for w in norms])
                halves = halves.view(-1, 2, head_dim // BLOCK_N, _HALF // 2, 2)
                place = column_places(blocks, q_heads, kv_heads)
                self._norm = (
                    torch.tensor(place, dtype=torch.int32),
                    as_dense(halves.transpose(1, 2)),
                )
                self._eps = float(norm_eps)
            panel = panel_columns(self.n)
            self._weight = pack_b_vnni_t(qkv.detach()[torch.tensor(columns)], panel)
            self._o_weight = pack_b_vnni_t(o.detach(), panel_columns(self.n_out))
        # The rows from which each product's threads share two panels' rows.
        threads = omp_threads()
        self._shared_from = (
            shared_rows_from(self.n, self.k, self._weight.shape[2], threads),
            shared_rows_from(self.n_out, self.k_out, self._o_weight.shape[2], threads),
        )
        self._entries: dict[tuple, Entry] = {}

    def row_tiles(self, rows: int) -> tuple[RowTiles, RowTiles]:
        """The row tiles of the qkv and the o product for ``rows`` rows."""
        return row_tiles(rows, self._shared_from[0]), row_tiles(
            rows, self._shared_from[1]
        )

    def kernel_form(self, key: tuple, cos_sin: Tensor, cache: Tensor) -> tuple:
        """What a call's ``key`` compiles: the tiles, the kernel, arguments of
        ``PRIME_ROWS`` rows that store nothing, the constants, the views of the
        caller's tensors and the shapes past their rows."""
        rows, _, _, block, k_row, v_row, q_tile, scale = key
        heads, kv_heads, half = self.q_heads, self.kv_heads, self.head_dim // 2
        group = heads // kv_heads
        # (The panels the weights have: the threads may be others than at packing.)
        qkv = gemm_tiles(rows[0], self.k, self.n, self._weight.shape[2])
        o = gemm_tiles(rows[1], self.k_out, self.n_out, self._o_weight.shape[2])
        x3 = (self.k // 2, 2)
        stage = (self.n // qkv.panel, qkv.panel)
        out = (kv_heads, self.k_out // kv_heads)
        stride = _row_stride(q_tile * group)
        partial = 2 * kv_heads * stride
        i32 = {"dtype": torch.int32}
        work = torch.zeros(2, _FIELDS, **i32)
        work[:, _QE] = 1
        prime = (
            torch.zeros(PRIME_ROWS, *x3, dtype=torch.bfloat16),
            torch.zeros(PRIME_ROWS, *stage, dtype=torch.bfloat16),
            self._weight,
            self._dest,
            torch.zeros(PRIME_ROWS, dtype=torch.int64),
            cos_sin.view(-1, 2, half // _HALF, _HALF // 2, 2),
            torch.full((PRIME_ROWS,), -1, dtype=torch.int64),
            cache,
            torch.zeros(PRIME_ROWS * heads, 2 * half, dtype=torch.bfloat16),
            torch.zeros(2, 2, **i32),
            work,
            torch.zeros(2, 4, **i32),
            torch.tensor([[0, 0], [1, 0]], **i32),  # KV head 0: there may be one
            torch.zeros(partial, 2 * half, dtype=torch.float32),
            torch.zeros(partial, dtype=torch.float32),
            torch.zeros(partial, dtype=torch.float32),
            torch.zeros(3, **i32),
            torch.zeros(2, **i32),
            torch.zeros(PRIME_ROWS, *out, dtype=torch.bfloat16),
            self._o_weight,
        )
        consts = (
            *(block, half, heads, kv_heads, group, k_row, v_row),
            cache.shape[0] // kv_heads * block,
            *(q_tile, stride, scale),
        )
        views: list = [None] * len(prime)
        views[0], views[1] = (-1, self.k), (-1, self.n)
        views[5] = tuple(cos_sin.shape)
        views[18] = (-1, self.k_out)
        # (None in place of the norm's tensors: the same kernel as without them.)
        options = (self._eps, self._norm_v, self._stores_kv)
        bound = tuple(hl.constexpr(c) for c in (*consts, *options))
        if self._norm is None:
            bound = (None, None, None, *bound)
        else:
            sums = (self.n // self.head_dim, self.head_dim // BLOCK_N)
            prime += (torch.zeros(*sums, PRIME_ROWS, dtype=torch.float32), *self._norm)
            views += [(self.n // BLOCK_N, -1), None, None]
        kernel = _block_kernel(qkv, o)
        return (qkv, o), kernel, prime, bound, views, (x3, stage, out)

    def _check_types(self, *tensors: Tensor) -> None:
        kinds = [t.dtype for t in tensors]
        require(
            all(kind == torch.bfloat16 for kind in kinds),
            "FusedAttention",
            f"takes bf16 x, cos_sin and cache, got {kinds}",
        )

    def _check_step(
        self, plan: AttentionPlan, positions: Tensor, slots: Tensor, rows: int, end: int
    ) -> None:
        """Refuses positions from ``rows`` and slots from ``end`` on (the kernel
        doesn't look: it reads position 0 and stores nothing for these)."""
        check_index_range("positions", positions, rows, "FusedAttention")
        if self._stores_kv:
            check_slots("slots", slots, end, "FusedAttention")
        plan.buffers["block_checked"] = (positions, slots, rows, end)

    def _entry(self, key: tuple, cos_sin: Tensor, cache: Tensor) -> Entry:
        with torch.inference_mode(False):
            tiles, kernel, prime, bound, views, shapes = self.kernel_form(
                key, cos_sin, cache
            )
            # The weights vary: every block of these sizes shares the entry.
            entry = self._entries[key] = _PREPARED.prepare(
                (
                    *(tiles, self.k, self.n_out, self.q_heads, self.kv_heads),
                    *(None if self._norm is None else self._eps, *key[1:]),
                    *(self._norm_v, self._stores_kv),
                ),
                kernel,
                prime,
                bound,
                views=views,
                result_shape=(-1, self.n_out),
                consts=shapes,
            )
        return entry

    def __call__(
        self,
        x: Tensor,
        positions: Tensor,
        cos_sin: Tensor,
        slots: Tensor | None,
        cache: Tensor,
        block: int,
        k_row: int,
        v_row: int,
        block_table: Tensor,
        query_start_loc: Tensor,
        seq_lens: Tensor,
        plan: AttentionPlan,
        scale: float,
    ) -> Tensor:
        """The block of ``x`` ``[M, K]`` (bf16), a new ``[M, N]``; its keys and values
        go to ``cache`` at ``slots`` ``[M]`` (int64; negative: not stored).
        ``cache``, ``k_row``, ``v_row``: :func:`cache_rows`, of blocks of ``block``
        tokens. ``cos_sin`` ``[L, D]`` (bf16) is read at ``positions`` ``[M]`` (int64).
        Without ``stores_kv``, ``slots`` is None and ``cache`` is the other layer's.
        ``plan`` is the step's scheduler metadata, made from ``query_start_loc`` and
        ``seq_lens``; ``block_table`` (int32) has each request's blocks. Positions and
        slots are checked at a step's first layer, and again where a layer has other
        tensors, or a ``cos_sin`` or cache of another size."""
        require(
            (slots is not None) == self._stores_kv,
            "FusedAttention",
            "takes slots exactly if it stores keys and values",
        )
        (m, k), table, stored = x.shape, cos_sin.shape, cache.shape
        if not (
            k == self.k
            and positions.shape == (m,)
            and (slots is None or slots.shape == (m,))
            and plan.qshape == (m, self.q_heads, self.head_dim)
            and plan.num_kv_heads == self.kv_heads
            and table[1] == self.head_dim
        ):
            require(
                False,
                "FusedAttention",
                f"shapes of x {tuple(x.shape)}, positions {tuple(positions.shape)}, "
                f"slots {None if slots is None else tuple(slots.shape)}, cos_sin {tuple(cos_sin.shape)} and a plan "
                f"of [tokens, heads, head dim] {plan.qshape} and {plan.num_kv_heads} KV "
                f"heads don't match a block of {self.q_heads} and {self.kv_heads} heads "
                f"of {self.head_dim}",
            )
        if m == 0:
            return torch.empty(0, self.n_out, dtype=torch.bfloat16)
        if slots is None:
            slots = _unread_slots()
        rows, slots_end = table[0], stored[0] // self.kv_heads * block
        checked = plan.buffers.get("block_checked")
        if (
            checked is None
            or checked[0] is not positions
            or checked[1] is not slots
            or checked[2] != rows
            or checked[3] != slots_end
        ):
            self._check_step(plan, positions, slots, rows, slots_end)
        arrays = plan.buffers.get(("block_step", block)) or _step_arrays(plan, block)
        key = (
            *(self.row_tiles(m), stored, table, block, k_row, v_row),
            *(plan.q_tile, scale),
        )
        entry = self._entries.get(key)
        if entry is None:
            self._check_types(x, cos_sin, cache)
            entry = self._entry(key, cos_sin, cache)
        x = as_dense(x)
        with _LOCK:
            args = [
                x,
                _STAGE.get(m, self.n),
                self._weight,
                self._dest,
                positions,
                cos_sin,
                slots,
                cache,
                _QUERIES.get(m * self.q_heads, self.head_dim),
                block_table,
                *arrays,
                query_start_loc,
                seq_lens,
                _OUTPUTS.get(m, self.k_out),
                self._o_weight,
            ]
            if self._norm is not None:
                args += [_SUMS.get(m, self.n // BLOCK_N), *self._norm]
            result = entry.call(*args)
            if result is REFUSED:  # (of other dtypes too)
                result = self._general(entry, args)
        return result

    def _general(self, entry: Entry, args: list) -> Tensor:
        """The call of ``args`` (a native call's) through the checked path."""
        x, cos_sin, cache = args[0], args[5], args[7]
        self._check_types(x, cos_sin, cache)
        m = x.shape[0]
        x3, stage, out = entry.consts
        args[0] = x.view(m, *x3)
        args[1] = args[1].view(m, *stage)
        args[5] = cos_sin.view(-1, 2, self.head_dim // BLOCK_N, _HALF // 2, 2)
        args[18] = args[18].view(m, *out)
        if self._norm is not None:
            args[20] = args[20].view(self.n // self.head_dim, -1, m)
        return entry.kernel(*args, *entry.bound).view(m, self.n_out)

    def form(
        self,
        rows: int,
        cos_sin: Tensor,
        cache: Tensor,
        block: int,
        k_row: int,
        v_row: int,
        q_tile: int,
        scale: float,
    ) -> Form | None:
        """The :class:`~.vllm_prepared.Form` of calls of ``rows`` rows with this
        ``cos_sin`` and ``cache`` (their sizes), as ``__call__`` takes them, and the
        plan's ``q_tile``; None before such a call compiled it. It returns a new
        ``[rows, N]``. Its args name the step's tensors: "x" (dense), "positions",
        "cos_sin", "slots" (only where the block stores keys and values), "cache",
        "block_table", "step 0" to "step 5" (``_step_arrays(plan, block)``),
        "query_start_loc" and "seq_lens".

        The call checks the tensors' types, sizes and strides. The caller checks,
        once per step and before the first call: the plan's ``qshape`` is ``(rows,
        heads, head dim)`` and its KV heads and ``q_tile`` are the block's and the
        form's; positions lie in ``cos_sin``'s rows and slots below the cache's
        end, as ``_check_step`` does. The form holds buffers that all blocks'
        calls share: run one call at a time."""
        key = (self.row_tiles(rows), cache.shape, cos_sin.shape, block, k_row, v_row)
        entry = self._entries.get((*key, q_tile, scale))
        if entry is None or not entry.native:
            return None
        with _LOCK:
            args = (
                *("x", _STAGE.get(rows, self.n), self._weight, self._dest),
                *("positions", "cos_sin"),
                "slots" if self._stores_kv else _unread_slots(),
                *("cache", _QUERIES.get(rows * self.q_heads, self.head_dim)),
                "block_table",
                *(f"step {i}" for i in range(6)),
                *("query_start_loc", "seq_lens"),
                *(_OUTPUTS.get(rows, self.k_out), self._o_weight),
            )
            if self._norm is not None:
                args += (_SUMS.get(rows, self.n // BLOCK_N), *self._norm)

        def fallback(*args: object) -> Tensor:
            args = [as_dense(args[0]), *args[1:]]
            with _LOCK:
                return self._general(entry, args)

        key = ("attention", rows, id(entry), clears())
        return Form(key, entry.call, args, (), fallback)


def step_slots(
    plan,
    positions: Tensor,
    slots: Tensor | None,
    block_table: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    block: int,
    cache: Tensor,
    cos_sin: Tensor,
    heads: tuple[int, int, int],
) -> dict[str, object]:
    """The tensors of one step of one KV group for the attention blocks'
    :class:`~.vllm_prepared.Form` slots: ``positions``, ``cos_sin``, ``slots``,
    ``cache``, ``block_table``, ``step 0`` ... (the step's arrays of the plan),
    ``query_start_loc``, ``seq_lens``. ``cache`` is the rows view
    (:func:`cache_rows`) of the cache the blocks read;
    ``slots`` None: blocks that store no keys and values (they get the
    kernel's stand-in). ``heads`` are the blocks' (query heads, KV heads,
    head size). Checks once per step, RoPE table and cache what the kernels
    don't look at: positions within the table's rows, slots within the
    cache, the plan's shape against the blocks'. Make it once per step and
    group; a layer binds its Form's arguments from it."""
    m = int(positions.shape[0])
    q_heads, kv_heads, head_dim = heads
    require(
        positions.dtype == torch.int64
        and positions.shape == (m,)
        and (slots is None or (slots.dtype == torch.int64 and slots.shape == (m,)))
        and plan.qshape == (m, q_heads, head_dim)
        and plan.num_kv_heads == kv_heads
        and cos_sin.dim() == 2
        and cos_sin.shape[1] == head_dim,
        "step_slots",
        f"a step of {m} tokens with positions {tuple(positions.shape)}, a plan of "
        f"{plan.qshape} and {plan.num_kv_heads} KV heads, and a RoPE table "
        f"{tuple(cos_sin.shape)} for blocks of {heads}",
    )
    # By the bound each is checked against, and the tensor it was checked for
    # (held here, so its identity stays its own).
    checked = plan.buffers.setdefault("step_slots_checked", {})
    rows, slots_end = int(cos_sin.shape[0]), int(cache.shape[0]) // kv_heads * block
    if checked.get(("positions", rows)) is not positions:
        check_index_range("positions", positions, rows, "step_slots")
        checked["positions", rows] = positions
    if slots is not None and checked.get(("slots", slots_end)) is not slots:
        check_slots("slots", slots, slots_end, "step_slots")
        checked["slots", slots_end] = slots
    arrays = _step_arrays(plan, block)
    return {
        "positions": positions,
        "cos_sin": cos_sin,
        "slots": _unread_slots() if slots is None else slots,
        "cache": cache,
        "block_table": block_table,
        **{f"step {k}": t for k, t in enumerate(arrays)},
        "query_start_loc": query_start_loc,
        "seq_lens": seq_lens,
    }

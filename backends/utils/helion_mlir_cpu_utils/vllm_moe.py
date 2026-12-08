"""Fused MoE experts in bf16 (vLLM's ``cpu_fused_moe``) and the MoE router.

The experts run as four kernels, each a prepared native call
(:mod:`.vllm_prepared`) over buffers of the token count:

1. :func:`_moe_sort`, a counting sort of the flat top-k ids, one expert per
   grid iteration and no atomics: ``lst[e, :cnt[e]]`` holds the expert's
   entries (``t * k + j``) in order, ``rank[e, f]`` the place of entry ``f``
   in its expert's list, ``ntile[e]`` the expert's row tiles (few entries:
   :func:`_moe_sort_one`, all experts in one iteration);
2. :func:`_moe_up`, per expert and gate/up panel, the expert's row tiles of
   ``x``, gathered through ``lst``, times the gate and up weights (AMX, VNNI
   panels packed at load), the activation, rounded to bf16 into ``hs``
   (``[E, cap, I]``, ``cap`` = the token count rounded up to whole row tiles:
   an expert has at most one entry per token; ``hs`` and ``ys`` are views of
   storage the token counts share);
   for fewer entries than experts, :func:`_moe_up_grouped`, a grid over
   panels and expert groups;
3. :func:`_moe_down`, the same with the down weight, f32 into ``ys``;
4. :func:`_moe_combine`, per token: the top-k weighted sum of its rows of
   ``ys``, read at ``rank[tid[t, j], t * k + j]``.

Grouping tokens per expert needs no atomics: each expert's iteration of the
sort scans all T * k ids, a small part of a call even at 512 experts and
2048 tokens.

Every buffer a kernel writes has a dim indexed by each grid index (the
expert, the panel, the token), so the grids run in parallel. The loops over
an expert's row tiles have the bounds the sort wrote: experts without tokens
do nothing and only the last tile of an expert has rows beyond its count,
whose results nobody reads.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import torch

from .kernels import omp_threads
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import require

if TYPE_CHECKING:
    from torch import Tensor

ACTIVATIONS = ("silu", "swigluoai", "gelu", "gelu_tanh")


def _moe_sort(
    tid: Tensor,
    lst: Tensor,
    rank: Tensor,
    cnt: Tensor,
    ntile: Tensor,
    tm: hl.constexpr,
    nt: hl.constexpr,
) -> None:
    n = tid.size(0)
    for e in hl.grid(cnt.size(0)):
        c = hl.zeros([], dtype=torch.int32)
        for f in hl.grid(n):
            if tid[f] == e:
                lst[e, c] = f
                rank[e, f] = c
                c = c + 1
        cnt[e] = c
        ntile[e] = torch.clamp((c + (tm - 1)) // tm, max=nt)


def _moe_sort_one(
    tid: Tensor,
    lst: Tensor,
    rank: Tensor,
    cnt: Tensor,
    ntile: Tensor,
    tm: hl.constexpr,
    nt: hl.constexpr,
) -> None:
    """:func:`_moe_sort` in one iteration of one thread, for few entries: a
    parallel region costs more than their work."""
    n = tid.size(0)
    for _ in hl.grid(1):
        for e in hl.grid(cnt.size(0)):
            c = hl.zeros([], dtype=torch.int32)
            for f in hl.grid(n):
                if tid[f] == e:
                    lst[e, c] = f
                    rank[e, f] = c
                    c = c + 1
            cnt[e] = c
            ntile[e] = torch.clamp((c + (tm - 1)) // tm, max=nt)


# Experts times entries (E * T * k) up to which one thread sorts, and
# tokens times H up to which the weighted sum takes whole rows.
_SMALL_SORT = 1 << 12
_SMALL_PREP = 1 << 15


def _act(g: Tensor, u: Tensor, act: str) -> Tensor:
    """vLLM's activations of gate ``g`` and up ``u`` in f32 (swigluoai's
    interleaved columns are split at load)."""
    if act == "silu":
        return g * torch.sigmoid(g) * u
    if act == "gelu":
        return 0.5 * g * (1.0 + torch.erf(g * 0.7071067811865476)) * u
    if act == "gelu_tanh":
        inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
        return 0.5 * g * (1.0 + torch.tanh(inner)) * u
    g = torch.clamp(g, max=7.0)
    u = torch.clamp(u, min=-7.0, max=7.0)
    return (u + 1.0) * (g * torch.sigmoid(g * 1.702))


def _moe_up(
    x3: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    ntile: Tensor,
    hs: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
) -> None:
    """``x3`` ``[T, H/2, 2]``; ``lst3`` ``[E, NT', TM]`` (the sort's lists,
    NT' >= NT; rows past an expert's count hold earlier entries, valid rows
    whose results nobody reads); ``wg``/``wu`` ``[E, I/P, H/2, P, 2]``; ``bg``/``bu`` f32
    ``[E, I/P, P]``; ``hs`` ``[E, NT, TM, I/P, P]``. The rows are read from
    ``x`` in place: no gather kernel before this one writes rows that other
    cores then read."""
    n_exp, _, tm = lst3.shape
    _, pairs, _ = x3.shape
    _, panels, _, panel, _ = wg.shape
    for te, tp in hl.tile([n_exp, panels], block_size=[1, 1]):
        e = te.begin
        for i in hl.grid(ntile[e]):
            rows = lst3[e, i, :] // k
            ag = hl.zeros([tm, tp, panel], dtype=torch.float32)
            au = hl.zeros([tm, tp, panel], dtype=torch.float32)
            for tk in hl.tile(pairs):
                a = x3[rows, tk, :]
                ag = ag + torch.einsum("mcv,bcnv->mbn", a, wg[e, tp, tk, :, :])
                au = au + torch.einsum("mcv,bcnv->mbn", a, wu[e, tp, tk, :, :])
            # The bias's broadcast dim is spelled out: with tm equal to the
            # panel, Helion's Triton code otherwise adds it along the rows.
            if bg is not None:
                ag = ag + bg[e, tp, :][None, :, :]
            if bu is not None:
                au = au + bu[e, tp, :][None, :, :]
            hs[e, i, :, tp, :] = _act(ag, au, act).to(hs.dtype)


def _moe_down(
    hs5: Tensor, w2: Tensor, b2: Tensor | None, ntile: Tensor, ys: Tensor
) -> None:
    """``hs5`` ``[E, NT, TM, I/2, 2]``; ``w2`` ``[E, H/P, I/2, P, 2]``; ``b2``
    f32 ``[E, H/P, P]``; ``ys`` f32 ``[E, NT, TM, H/P, P]``."""
    n_exp, _, tm, pairs, _ = hs5.shape
    _, panels, _, panel, _ = w2.shape
    for te, tp in hl.tile([n_exp, panels], block_size=[1, 1]):
        e = te.begin
        for i in hl.grid(ntile[e]):
            acc = hl.zeros([tm, tp, panel], dtype=torch.float32)
            for tk in hl.tile(pairs):
                acc = acc + torch.einsum(
                    "mcv,bcnv->mbn", hs5[e, i, :, tk, :], w2[e, tp, tk, :, :]
                )
            if b2 is not None:
                acc = acc + b2[e, tp, :][None, :, :]
            ys[e, i, :, tp, :] = acc


def _moe_up_grouped(
    x3: Tensor,
    lst3: Tensor,
    wg: Tensor,
    wu: Tensor,
    bg: Tensor | None,
    bu: Tensor | None,
    ntile: Tensor,
    hs6: Tensor,
    k: hl.constexpr,
    act: hl.constexpr,
) -> None:
    """:func:`_moe_up` with a grid over (panel, expert group ``g``), the
    experts ``j * G + g`` in sequence in each iteration: for fewer entries
    than experts, where most experts have none and the (expert, panel)
    grid's blocks of cells leave threads idle. ``hs6`` is ``hs`` viewed as
    ``[E/G, G, NT, TM, I/P, P]``, so the group indexes it."""
    n_exp, _, tm = lst3.shape
    _, pairs, _ = x3.shape
    _, panels, _, panel, _ = wg.shape
    n_j, n_g = hs6.size(0), hs6.size(1)
    for tp, tg in hl.tile([panels, n_g], block_size=[1, 1]):
        g = tg.begin
        for j in hl.grid(n_j):
            e = j * n_g + g
            for i in hl.grid(ntile[e]):
                rows = lst3[e, i, :] // k
                ag = hl.zeros([tm, tp, panel], dtype=torch.float32)
                au = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    a = x3[rows, tk, :]
                    ag = ag + torch.einsum("mcv,bcnv->mbn", a, wg[e, tp, tk, :, :])
                    au = au + torch.einsum("mcv,bcnv->mbn", a, wu[e, tp, tk, :, :])
                if bg is not None:
                    ag = ag + bg[e, tp, :][None, :, :]
                if bu is not None:
                    au = au + bu[e, tp, :][None, :, :]
                hs6[j, g, i, :, tp, :] = _act(ag, au, act).to(hs6.dtype)


def _moe_down_grouped(
    hs5: Tensor, w2: Tensor, b2: Tensor | None, ntile: Tensor, ys6: Tensor
) -> None:
    """:func:`_moe_down` with the grid of :func:`_moe_up_grouped`; ``ys6``
    is ``ys`` viewed as ``[E/G, G, NT, TM, H/P, P]``."""
    n_exp, _, tm, pairs, _ = hs5.shape
    _, panels, _, panel, _ = w2.shape
    n_j, n_g = ys6.size(0), ys6.size(1)
    for tp, tg in hl.tile([panels, n_g], block_size=[1, 1]):
        g = tg.begin
        for j in hl.grid(n_j):
            e = j * n_g + g
            for i in hl.grid(ntile[e]):
                acc = hl.zeros([tm, tp, panel], dtype=torch.float32)
                for tk in hl.tile(pairs):
                    acc = acc + torch.einsum(
                        "mcv,bcnv->mbn", hs5[e, i, :, tk, :], w2[e, tp, tk, :, :]
                    )
                if b2 is not None:
                    acc = acc + b2[e, tp, :][None, :, :]
                ys6[j, g, i, :, tp, :] = acc


def _moe_combine(
    tid: Tensor,
    tw: Tensor,
    out: Tensor,
    ys: Tensor,
    rank: Tensor,
    cap: hl.constexpr,
    bh: hl.constexpr,
) -> None:
    """``out[t] = sum_j tw[t, j] * ys[e * cap + rank[e, t * k + j]]``, ``e =
    tid[t, j]``, in f32, in vLLM's order (j = 0 first); ``ys`` ``[E * cap,
    H]`` (one row index: Helion's Triton code takes one tensor-valued index
    per load)."""
    n_tok, k = tid.shape
    n_exp = rank.size(0)
    for tt, th in hl.tile([n_tok, out.size(1)], block_size=[1, bh]):
        t = tt.begin
        acc = hl.zeros([th], dtype=torch.float32)
        for j in hl.grid(k):
            e = torch.clamp(tid[t, j], min=0, max=n_exp - 1)
            r = torch.clamp(rank[e, t * k + j], max=cap - 1)
            acc = acc + tw[t, j] * ys[e * cap + r, th]
        out[t, th] = acc.to(out.dtype)


def _kernel(fn: object, *block_sizes: int, static_shapes: bool = True) -> helion.Kernel:
    return constant(
        ("vllm_moe", fn, block_sizes, static_shapes),
        lambda: helion.kernel(
            fn,
            backend="mlir",
            static_shapes=static_shapes,
            config=helion.Config(block_sizes=list(block_sizes)),
        ),
    )


def _divisor(n: int, choices: tuple[int, ...]) -> int:
    return next((c for c in choices if n % c == 0), choices[-1])


def _row_tile(tokens: int, topk: int, experts: int) -> int:
    """Rows per tile of an expert: 16 (one AMX row block) while experts
    average at most 32 rows, less padding in their last tiles; else 32 (two
    blocks, each weight chunk serves twice the rows)."""
    return 16 if tokens * topk <= 32 * experts else 32


# Gate/up columns per grid cell: 32 (two AMX column blocks per accumulator;
# two accumulators, gate and up, keep the AMX tiles within the eight
# registers).
_PANEL_UP = 32


def _panel_down(n: int) -> int:
    """Down columns per grid cell: 64 (four AMX column blocks) where they
    divide N, else 32."""
    return 64 if n % 64 == 0 else 32


# L1 data cache per core of SPR/EMR.
_L1D_BYTES = 48 << 10
# K pairs of one AMX step (32 bf16 of K).
_STEP_PAIRS = 16


def _pairs_chunk(
    pairs: int, panel: int, weights: int, tm: int, reused: bool = True
) -> int:
    """K pairs per chunk of a GEMM cell (``weights`` VNNI panels of ``panel``
    columns, ``tm`` rows): the largest multiple of an AMX step dividing
    ``pairs`` (a ragged chunk would be masked) whose chunks of the weights
    and of the rows (4 bytes per pair and column or row) fit the L1D
    together, so each AMX step's operands come from L1; longer chunks pay
    the accumulators' loop overhead less often. Without ``reused`` (fewer
    entries than threads: a cell's tile holds one or few entries, and each
    weight chunk serves those rows once) there is no reuse to keep in L1:
    chunks of two AMX steps."""
    most = max(_L1D_BYTES // (4 * (weights * panel + tm)), _STEP_PAIRS)
    if not reused:
        most = 2 * _STEP_PAIRS
    return next(
        c
        for c in range(most // _STEP_PAIRS * _STEP_PAIRS, 0, -_STEP_PAIRS)
        if pairs % c == 0
    )


# Cells per thread the grouped grid aims at: experts with entries are few and
# their tiles uneven, so several cells per thread let the static schedule
# even them out.
_CELLS_PER_THREAD = 3


def _pack_vnni(w: Tensor, panel: int) -> Tensor:
    """``[E, N, K]`` -> AMX VNNI panels ``[E, N/P, K/2, P, 2]``."""
    e, n, k = w.shape
    return (
        w.reshape(e, n // panel, panel, k // 2, 2).permute(0, 1, 3, 2, 4).contiguous()
    )


def _pad_rows(w: Tensor, rows: int) -> Tensor:
    if w.shape[1] == rows:
        return w
    pad = w.new_zeros((w.shape[0], rows - w.shape[1], *w.shape[2:]))
    return torch.cat([w, pad], dim=1)


class _Form:
    """What the calls of one ``(T, k)`` share: the sort's buffers, views of the
    handle's expert storage (``hs``, ``ys``) and the four kernels' prepared
    calls, made by the first call (under the handle's lock, as every call)."""

    def __init__(self, moe: PrepackedMoE, tokens: int, topk: int) -> None:
        e, h, i = moe.experts, moe.hidden, moe.inter
        self.experts = e
        self.tm = tm = _row_tile(tokens, topk, e)
        self.nt = nt = -(-tokens // tm)
        self.cap = cap = nt * tm
        self.k = topk
        self.entries = tokens * topk
        z = torch.zeros
        # An expert's count is at most the token count, so its list fits cap.
        # Wide enough for every entry even if a row repeats an id (not
        # allowed, but then nothing is written outside the buffers), in whole
        # row tiles: ``lst3`` stays a contiguous view, which the backend
        # passes without a copy (the up kernel reads at most nt tiles). Zeros:
        # rows past an expert's count are read (results nobody reads) and
        # must be entries of this token count.
        wide = -(-max(cap, tokens * topk) // tm) * tm
        self.lst = z(e, wide, dtype=torch.int32)
        self.lst3 = self.lst.view(e, wide // tm, tm)
        self.rank = z(e, tokens * topk, dtype=torch.int32)
        self.cnt = z(e, dtype=torch.int32)
        self.ntile = z(e, dtype=torch.int32)
        self.bytes = 4 * (self.lst.numel() + self.rank.numel())
        hs, ys = moe._storage(e * cap * i, e * cap * h)
        self.hs = hs.view(e, cap, i)
        self.ys = ys.view(e, cap, h)
        self.ys2 = self.ys.view(e * cap, h)
        self.hs_up = self.hs.view(e, nt, tm, i // _PANEL_UP, _PANEL_UP)
        self.hs5 = self.hs.view(e, nt, tm, i // 2, 2)
        self.ys_down = self.ys.view(e, nt, tm, h // moe.p_down, moe.p_down)
        self.bh = _divisor(h, (256, 192, 128, 64, 32))
        # The weighted sum of few tokens takes a whole row per iteration:
        # one token is one iteration, with no parallel region.
        self.bh_out = h if tokens * h <= _SMALL_PREP else self.bh
        # Few entries: one thread scans E * T * k entries, no parallel region.
        self.sort_one = e * tokens * topk <= _SMALL_SORT
        self.calls = Prepared()

    def _groups(self, panel: int, n: int) -> int:
        """Expert groups of the (panel, group) grid for fewer entries than
        experts, else 0 (the (expert, panel) grid): the power of two dividing E
        that brings panels x groups nearest to ``_CELLS_PER_THREAD`` cells per
        thread."""
        e = self.experts
        if self.entries > e:
            return 0
        panels, aim = n // panel, _CELLS_PER_THREAD * omp_threads()
        best = 0
        for g in (1, 2, 4, 8, 16, 32, 64):
            if e % g == 0 and (
                best == 0 or abs(panels * g - aim) < abs(panels * best - aim)
            ):
                best = g
        return best

    def kernels(self, moe: PrepackedMoE) -> tuple[tuple, ...]:
        """``(kernel, bound arguments)`` of the four kernels, in call order;
        their varying arguments come first: the flat ids, x's pairs, none, and
        (ids, weights, out)."""
        e, h, i = self.experts, moe.hidden, moe.inter
        sort = _kernel(_moe_sort_one if self.sort_one else _moe_sort)
        out = []
        out.append(
            (sort, (self.lst, self.rank, self.cnt, self.ntile, self.tm, self.nt))
        )
        for plain, grouped, panel, n, pairs, weights, args, at in (
            (
                _moe_up,
                _moe_up_grouped,
                _PANEL_UP,
                i,
                h // 2,
                2,
                [
                    self.lst3,
                    moe.wg,
                    moe.wu,
                    moe.bg,
                    moe.bu,
                    self.ntile,
                    self.hs_up,
                    self.k,
                    moe.act,
                ],
                6,
            ),
            (
                _moe_down,
                _moe_down_grouped,
                moe.p_down,
                h,
                i // 2,
                1,
                [self.hs5, moe.w2, moe.b2, self.ntile, self.ys_down],
                4,
            ),
        ):
            chunk = _pairs_chunk(
                pairs, panel, weights, self.tm, self.entries >= omp_threads()
            )
            g = self._groups(panel, n)
            if g:
                # The grouped kernel indexes the output by groups.
                args[at] = args[at].view(e // g, g, *args[at].shape[1:])
            out.append((_kernel(grouped if g else plain, chunk), tuple(args)))
        out.append(
            (_kernel(_moe_combine), (self.ys2, self.rank, self.cap, self.bh_out))
        )
        return tuple(out)


# Bytes of the sort buffers that forms of past token counts keep; beyond it
# the least recently used forms are dropped (and made again when their token
# count comes back).
_FORM_BYTES = 256 << 20


class PrepackedMoE:
    """bf16 fused MoE experts, the form of vLLM's ``cpu_prepack_moe_weight``
    plus ``cpu_fused_moe``: ``moe(out, x, topk_weights, topk_ids)`` writes
    ``sum_j topk_weights[t, j] * expert_{topk_ids[t, j]}(x[t])`` into ``out``
    and returns it, where ``expert_e(v) = act(v @ w13[e].T + b13[e]) @
    w2[e].T + b2[e]``, the activation's output rounded to bf16 (as vLLM's
    kernel and its test's reference do).

    ``w13`` ``[E, 2I, H]`` (gate rows, then up rows; interleaved for
    ``swigluoai``), ``w2`` ``[E, H, I]``, biases ``[E, 2I]`` and ``[E, H]``
    or ``None``. They are copied and packed at construction: later changes
    of the caller's tensors are not seen. H must be a multiple of 32 (as
    vLLM requires); I is padded with zeros to one.

    ``x`` ``[T, H]`` bf16, ``topk_weights`` ``[T, k]`` f32, ``topk_ids``
    ``[T, k]`` int32 with ids in ``[0, E)`` (checked), distinct per row (not
    checked: vLLM's op doesn't either; repeated ids stay inside the
    buffers), ``out`` ``[T, H]`` bf16. Calls on one handle are serialized:
    they share its buffers. Memory: the expert buffers ``hs`` ``[E, cap, I]``
    bf16 and ``ys`` ``[E, cap, H]`` f32 (``cap`` about T) of the largest T
    seen, shared by every T (not zeroed: only the tiles of experts with
    entries are touched), plus per ``(T, k)`` the sort's buffers (about
    ``8 E T k`` bytes), kept up to ``_FORM_BYTES`` for recent ``(T, k)``.
    """

    def __init__(
        self,
        w13: Tensor,
        w2: Tensor,
        w13_bias: Tensor | None = None,
        w2_bias: Tensor | None = None,
        act: str = "silu",
    ) -> None:
        op = "PrepackedMoE"
        require(
            act in ACTIVATIONS, op, f"act must be one of {ACTIVATIONS}, got {act!r}"
        )
        require(
            w13.dim() == 3 and w2.dim() == 3 and w13.shape[0] == w2.shape[0],
            op,
            "w13 must be [E, 2I, H] and w2 [E, H, I]",
        )
        e, two_i, h = map(int, w13.shape)
        i = two_i // 2
        require(
            two_i % 2 == 0 and tuple(w2.shape) == (e, h, i),
            op,
            f"w2 must be [{e}, {h}, {i}] for w13 {tuple(w13.shape)}, got {tuple(w2.shape)}",
        )
        require(h % 32 == 0, op, f"the hidden size must be a multiple of 32, got {h}")
        require(
            w13.dtype == torch.bfloat16 and w2.dtype == torch.bfloat16,
            op,
            "w13 and w2 must be bf16",
        )
        for b, shape in ((w13_bias, (e, two_i)), (w2_bias, (e, h))):
            require(
                b is None or tuple(b.shape) == shape,
                op,
                f"bias must be {list(shape)}, got {None if b is None else tuple(b.shape)}",
            )
        self.experts, self.hidden, self.act = e, h, act
        self.inter = i_pad = -(-i // 32) * 32
        self.p_down = _panel_down(h)
        with torch.inference_mode(False), torch.no_grad():
            w13 = w13.detach().contiguous()
            if act == "swigluoai":
                wg, wu = w13[:, 0::2], w13[:, 1::2]
            else:
                wg, wu = w13[:, :i], w13[:, i:]
            self.wg = _pack_vnni(_pad_rows(wg.contiguous(), i_pad), _PANEL_UP)
            self.wu = _pack_vnni(_pad_rows(wu.contiguous(), i_pad), _PANEL_UP)
            w2p = w2.detach().contiguous()
            if i_pad != i:
                w2p = torch.cat([w2p, w2p.new_zeros(e, h, i_pad - i)], dim=2)
            self.w2 = _pack_vnni(w2p, self.p_down)
            self.bg = self.bu = self.b2 = None
            if w13_bias is not None:
                b = w13_bias.detach().float()
                bg, bu = (
                    (b[:, 0::2], b[:, 1::2])
                    if act == "swigluoai"
                    else (b[:, :i], b[:, i:])
                )
                self.bg = _pad_rows(bg.contiguous(), i_pad).reshape(e, -1, _PANEL_UP)
                self.bu = _pad_rows(bu.contiguous(), i_pad).reshape(e, -1, _PANEL_UP)
            if w2_bias is not None:
                self.b2 = (
                    w2_bias.detach().float().reshape(e, -1, self.p_down).contiguous()
                )
        self._forms: OrderedDict[tuple[int, int], _Form] = OrderedDict()
        self._hs = torch.empty(0, dtype=torch.bfloat16)
        self._ys = torch.empty(0, dtype=torch.float32)
        self._lock = threading.Lock()

    def _storage(self, hs_elements: int, ys_elements: int) -> tuple[Tensor, Tensor]:
        """The expert storage, grown to these sizes if needed (dropping the
        forms, whose views keep the old storage)."""
        if self._hs.numel() < hs_elements or self._ys.numel() < ys_elements:
            self._forms.clear()
            self._hs = self._ys = None
            # Not zeroed: only the row tiles of experts with entries are
            # written and read, so pages of the others are never touched.
            self._hs = torch.empty(hs_elements, dtype=torch.bfloat16)
            self._ys = torch.empty(ys_elements, dtype=torch.float32)
        return self._hs[:hs_elements], self._ys[:ys_elements]

    def _form(self, tokens: int, topk: int) -> _Form:
        """The form of ``(tokens, topk)`` (call under ``_lock``)."""
        key = (tokens, topk)
        form = self._forms.get(key)
        if form is not None:
            self._forms.move_to_end(key)
            return form
        with torch.inference_mode(False):
            form = _Form(self, tokens, topk)
        self._forms[key] = form
        kept = sum(f.bytes for f in self._forms.values())
        while kept > _FORM_BYTES and len(self._forms) > 1:
            kept -= self._forms.popitem(last=False)[1].bytes
        return form

    def __call__(
        self, out: Tensor, x: Tensor, topk_weights: Tensor, topk_ids: Tensor
    ) -> Tensor:
        op, h = "PrepackedMoE", self.hidden
        t = int(x.shape[0]) if x.dim() == 2 else -1
        k = int(topk_ids.shape[1]) if topk_ids.dim() == 2 else -1
        # The messages only on a refusal: formatting them costs per call.
        if not (x.dim() == 2 and x.shape[1] == h and x.dtype == torch.bfloat16):
            require(
                False, op, f"x must be bf16 [T, {h}], got {x.dtype} {tuple(x.shape)}"
            )
        if not (out.shape == x.shape and out.dtype == x.dtype):
            require(
                False,
                op,
                f"out must be bf16 [{t}, {h}], got {out.dtype} {tuple(out.shape)}",
            )
        if not (topk_ids.dim() == 2 and topk_ids.shape[0] == t):
            require(
                False, op, f"topk_ids must be [{t}, k], got {tuple(topk_ids.shape)}"
            )
        if not (
            topk_weights.shape == topk_ids.shape and topk_weights.dtype == torch.float32
        ):
            require(False, op, "topk_weights must be f32 of topk_ids' shape")
        if not (topk_ids.dtype == torch.int32 and 1 <= k <= self.experts):
            require(False, op, f"topk_ids must be int32 with 1 <= k <= {self.experts}")
        if t == 0:
            return out
        dense = (k, 1)
        tid = topk_ids if topk_ids.stride() == dense else as_dense(topk_ids)
        check_index_range("topk_ids", tid, self.experts, op)
        x = x if x.stride() == (h, 1) else as_dense(x)
        tw = topk_weights if topk_weights.stride() == dense else as_dense(topk_weights)
        dst = out if out.is_contiguous() else torch.empty_like(x)
        varying = ((tid.view(-1),), (x.view(t, h // 2, 2),), (), (tid, tw, dst))
        with self._lock:
            form = self._form(t, k)
            entries = [form.calls.get(n) for n in range(4)]
            if entries[3] is None:  # the first call records the native calls
                for n, (kernel, bound) in enumerate(form.kernels(self)):
                    form.calls.run(n, kernel, varying[n], bound)
            else:
                for entry, args in zip(entries, varying):
                    entry.run(*args)
        if dst is not out:
            out.copy_(dst)
        return out


ROUTINGS = ("renormalize", "logsumexp", "softmax")


def _router_topk(
    logits: Tensor, tw: Tensor, tid: Tensor, pos: Tensor, routing: hl.constexpr
) -> None:
    """Per row of ``logits`` ``[T, E]`` (T a runtime size): the top ``k``
    (``tw.size(1)``) in the order of :func:`~.kernels.first_max` (larger
    first, of equal values the lowest expert), k steps each taking the first
    maximum of the experts not yet taken. NaN ranks
    above every number, as in ``torch.topk``, and ``-inf`` entries are taken
    like others, so the ids of a row are always k distinct experts in
    ``[0, E)``; the weights follow the arithmetic (NaN in, NaN out). Weights
    in f32: ``renormalize`` a softmax over the k logits; ``logsumexp``
    ``exp(logit - logsumexp_E)``; ``softmax`` a softmax over E first, then
    the top k of the scores (DeepSeek's grouped top-k with one group).
    ``pos`` is ``arange(E)`` (int32)."""
    n_tok, n_exp = logits.shape
    n_exp = hl.specialize(n_exp)
    k = hl.specialize(tw.size(1))
    hl.specialize(tid.size(1))
    hl.specialize(pos.size(0))
    for tt in hl.tile(n_tok):
        row = logits[tt, :].to(torch.float32)
        idx = pos[None, :]
        mx = torch.amax(row, dim=1, keepdim=True)
        ex = torch.exp(row - mx)
        total = torch.sum(ex, dim=1)
        if routing == "softmax":
            row = ex / total[:, None]
        # NaN as the largest value: the order has no NaN left.
        key = torch.where(row != row, float("inf"), row)
        first = torch.amax(key, dim=1)
        norm = hl.zeros([tt], dtype=torch.float32)
        taken = hl.zeros([tt, n_exp], dtype=torch.float32)
        for j in hl.grid(k):
            # The first maximum of the experts not taken: the next in the
            # order: kernels.first_max(key, idx, mask=taken == 0.0) with the
            # mask computed twice (one mask for both uses lowers to a slower
            # loop).
            cand = torch.where(taken > 0.0, float("-inf"), key)
            m = torch.amax(cand, dim=1)
            hit = torch.logical_and(cand == m[:, None], taken == 0.0)
            at = torch.amin(torch.where(hit, idx, n_exp), dim=1)
            pick = idx == at[:, None]
            v = torch.sum(torch.where(pick, row, 0.0), dim=1)
            tid[tt, j] = at
            if routing == "softmax":
                tw[tt, j] = v
            elif routing == "logsumexp":
                tw[tt, j] = torch.exp(v - first) / total
            else:
                w = torch.exp(v - first)
                norm = norm + w
                tw[tt, j] = w
            taken = torch.where(pick, 1.0, taken)
        if routing == "renormalize":
            for j2 in hl.grid(k):
                tw[tt, j2] = tw[tt, j2] / norm


# The router's prepared calls, by (E, k, logits dtype, routing, one token): one
# compile serves every token count above one.
_ROUTER = Prepared()


class MoERouter:
    """vLLM's CPU MoE router: ``router(x) -> (topk_weights f32, topk_ids
    int32)``, both ``[T, k]`` and new per call. The gate GEMM ``x @ gate.T``
    (bf16 logits, :class:`~.linear.PrepackedLinear`), then
    :func:`_router_topk`: ``renormalize`` (Qwen3-MoE, Qwen3-Next:
    ``_softmax_topk(.., renormalize=True)``), ``logsumexp`` (``False``) or
    ``softmax`` (``_grouped_topk`` with one group, softmax scoring, no
    renormalization or scaling: DeepSeek-V2-Lite). Ties go to the lowest
    expert; ``torch.topk``'s order among ties is unspecified."""

    def __init__(self, gate: Tensor, top_k: int, routing: str = "renormalize") -> None:
        from .linear import PrepackedLinear

        op = "MoERouter"
        require(
            routing in ROUTINGS,
            op,
            f"routing must be one of {ROUTINGS}, got {routing!r}",
        )
        require(
            gate.dim() == 2 and 1 <= top_k <= int(gate.shape[0]),
            op,
            "gate must be [E, H] and 1 <= top_k <= E",
        )
        self.experts, self.hidden = map(int, gate.shape)
        self.top_k, self.routing = top_k, routing
        self.gate = PrepackedLinear(gate)
        e = self.experts
        self.pos = constant(
            ("vllm_moe-pos", e), lambda: torch.arange(e, dtype=torch.int32)
        )

    def topk(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """The top-k of given logits ``[T, E]``."""
        if logits.dim() != 2 or logits.shape[1] != self.experts:
            require(
                False,
                "MoERouter",
                f"logits must be [T, {self.experts}], got {tuple(logits.shape)}",
            )
        t = int(logits.shape[0])
        tw = torch.empty((t, self.top_k), dtype=torch.float32)
        tid = torch.empty((t, self.top_k), dtype=torch.int32)
        if t == 0:
            return tw, tid
        if logits.stride() != (self.experts, 1):
            logits = as_dense(logits)
        # One token (decode of one sequence) has a static compile of its own:
        # a runtime grid of one iteration still enters its parallel region.
        one = t == 1
        key = (self.experts, self.top_k, logits.dtype, self.routing, one)
        entry = _ROUTER.get(key)
        if entry is None:
            rows = 1 if one else PRIME_ROWS
            with torch.inference_mode(False):
                prime = (
                    torch.zeros((rows, self.experts), dtype=logits.dtype),
                    torch.empty((rows, self.top_k), dtype=torch.float32),
                    torch.empty((rows, self.top_k), dtype=torch.int32),
                )
            # One row per iteration: rows are independent, and the row's k
            # steps compile fast and run in registers.
            entry = _ROUTER.prepare(
                key,
                _kernel(_router_topk, 1, static_shapes=one),
                prime,
                (self.pos, self.routing),
            )
        entry.run(logits, tw, tid)
        return tw, tid

    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.topk(self.gate(x))

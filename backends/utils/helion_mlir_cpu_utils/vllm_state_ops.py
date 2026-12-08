"""Helion MLIR CPU kernels with the interfaces of vLLM's CPU ops that update a
recurrent state in place, at rows given by an index tensor:

- ``causal_conv1d_update`` (``causal_conv1d_update_cpu``, sgl-kernels/conv.cpp)
  and ``causal_conv1d_update_vec`` (``causal_conv1d_update_cpu_vec``,
  csrc/cpu/mamba_kernels.hpp): one decode step of a depthwise causal conv;
- ``causal_conv1d_fwd`` (``causal_conv1d_fwd_cpu``): the prefill of it over
  sequences whose ranges come from ``query_start_loc``;
- ``fused_sigmoid_gating_delta_rule_update`` (sgl-kernels/fla.cpp): one decode
  step of Gated DeltaNet with its gating.

The math is in f32, as in vLLM; outputs and states keep their dtypes."""

from __future__ import annotations

import helion.language as hl
import numpy as np
import torch
from torch import Tensor

from .kernels import omp_threads
from .kernels import per_config
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError  # noqa: F401 - the ops' error type
from .vllm_prepared import IndexRangeError
from .vllm_prepared import Prepared
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import require


def _next_power_of_2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


# --- one decode step of a causal conv1d ---------------------------------------------------


def _tap_weight(weight, k, d, packed):
    if packed:
        return weight[k, d].to(torch.float32)
    return weight[d, k].to(torch.float32)


def _conv_step(
    x,
    state,
    weight,
    bias,
    out,
    r,
    slot,
    d,
    tokens,
    width,
    keep,
    has_bias,
    silu,
    sd,
    packed,
):
    """Row ``r``'s step at state slot ``slot`` on channels ``d`` (see
    ``_conv_update_kernel``): its outputs, then its state's columns in order.
    ``tokens`` is the kernel's static count."""
    for t in hl.static_range(tokens):
        acc = hl.zeros([d], dtype=torch.float32)
        if has_bias:
            acc = acc + bias[d].to(torch.float32)
        for k in hl.static_range(width):
            if t + k < width - 1:
                if sd:
                    tap = state[slot, t + k, d].to(torch.float32)
                else:
                    tap = state[slot, d, t + k].to(torch.float32)
            else:
                tap = x[r, t + k - (width - 1), d].to(torch.float32)
            acc = acc + _tap_weight(weight, k, d, packed) * tap
        if silu:
            acc = acc * torch.sigmoid(acc)
        out[r, t, d] = acc.to(out.dtype)
    for j in hl.static_range(keep):
        if j + tokens < keep:
            if sd:
                value = state[slot, tokens + j, d]
            else:
                value = state[slot, d, tokens + j]
        else:
            value = x[r, j + tokens - keep, d]
        if sd:
            state[slot, j, d] = value
        else:
            state[slot, d, j] = value


@per_config(backend="mlir", static_shapes=True)
def _conv_update_kernel(
    x: Tensor,
    state: Tensor,
    weight: Tensor,
    bias: Tensor,
    idx: Tensor,
    accepted: Tensor,
    width: hl.constexpr,
    keep: hl.constexpr,
    has_bias: hl.constexpr,
    silu: hl.constexpr,
    pad: hl.constexpr,
    sd: hl.constexpr,
    multi: hl.constexpr,
    packed: hl.constexpr,
) -> Tensor:
    """Decode steps of a depthwise causal conv. ``x [batch, tokens, dim]``;
    ``weight [width, dim]`` if ``packed`` (a tap's weights are one load), else
    ``[dim, width]`` (vLLM's layout, read in place); ``state [slots, dim, L]``, or with ``sd``
    ``[slots, L, dim]``; row ``b`` uses slot ``idx[b]``, and a row whose slot is
    ``pad`` touches no state memory and outputs x.

    Row ``b``'s inputs are columns ``w0 .. w0 + width - 2`` of its state, then
    its tokens; after the step, columns ``0 .. keep - 1`` of the state hold the
    last ``keep`` of: its columns from ``k0`` on, then its tokens. Without
    ``multi``, ``w0 = 0`` and ``k0 = tokens`` (the state shifts by the tokens:
    vLLM's update ops, ``keep = width - 1``); with ``multi``, ``w0 =
    accepted[b] - 1`` and ``k0 = accepted[b]`` (vLLM's speculative decode:
    the history starts at the last accepted token). With ``multi``, the state
    is slot-major and flat, ``[slots * L', dim]``, and ``accepted [batch,
    width - 1 + 2 * keep]`` holds the rows of it each row reads and writes:
    its history, the ``keep`` sources, the ``keep`` destinations (Helion's
    Triton code takes a position read from a tensor as an index, not a sum
    of one).

    Channels are the outer loop: each tile of them owns its part of every
    slot, so those tiles run in parallel; rows (which may share a slot) run
    in order. All outputs are computed before the state is written, and the
    state is written in order of its columns, each reading only later ones."""
    batch, tokens, dim = x.shape
    # Contiguous whatever x's layout (e.g. vLLM's [batch, dim, 1] read as
    # [batch, 1, dim]): a fresh contiguous result keeps the native call.
    out = torch.empty([batch, tokens, dim], dtype=x.dtype, device=x.device)
    for d in hl.tile(dim):
        for r in hl.grid(batch):
            if multi:
                # The speculative step, at the rows of the flat state in
                # ``accepted``; it has no pad rows (refused before the call),
                # so no branch (one made this kernel's lowering much longer).
                for t in hl.static_range(tokens):
                    acc = hl.zeros([d], dtype=torch.float32)
                    if has_bias:
                        acc = acc + bias[d].to(torch.float32)
                    for k in hl.static_range(width):
                        if t + k < width - 1:
                            tap = state[accepted[r, t + k], d].to(torch.float32)
                        else:
                            tap = x[r, t + k - (width - 1), d].to(torch.float32)
                        acc = acc + _tap_weight(weight, k, d, packed) * tap
                    if silu:
                        acc = acc * torch.sigmoid(acc)
                    out[r, t, d] = acc.to(out.dtype)
                for j in hl.static_range(keep):
                    if j + tokens < keep:
                        value = state[accepted[r, width - 1 + j], d]
                    else:
                        value = x[r, j + tokens - keep, d]
                    state[accepted[r, width - 1 + keep + j], d] = value
            else:
                slot = idx[r]
                # A row at the pad slot touches no state memory (the pad
                # slot need not be a row of the state, e.g. -1): it outputs x.
                if slot == pad:
                    for t in hl.static_range(tokens):
                        out[r, t, d] = x[r, t, d]
                else:
                    _conv_step(
                        x,
                        state,
                        weight,
                        bias,
                        out,
                        r,
                        slot,
                        d,
                        tokens,
                        width,
                        keep,
                        has_bias,
                        silu,
                        sd,
                        packed,
                    )
    return out


# Up to this many outputs, one tile: a grid of one tile runs without a
# parallel region, whose start and join cost more than the work.
_ONE_TILE_ELEMENTS = 2048


def _channels_per_thread(dim: int, top: int) -> int:
    """Channels a tile: dim / max(2 * threads, 64), a power of 2 from 32 (two
    bf16 or f32 vectors of 512 bits, so a tile's loads stay whole vectors) to
    ``top``. At least two tiles per thread and at least 64 tiles: the
    fastest of the tile counts tried (threads to four times threads) at 16
    to 128 threads in development timing; one tile per thread was slower
    below 64 threads. The rows of a tile run in order."""
    tiles = max(2 * omp_threads(), 64)
    return min(top, max(32, _next_power_of_2(-(-dim // tiles))))


def _conv_update_tiles(batch: int, dim: int) -> tuple[int]:
    """Channels a tile. Small steps as one tile; else
    :func:`_channels_per_thread` (at most 512)."""
    if batch * dim <= _ONE_TILE_ELEMENTS:
        return (_next_power_of_2(dim),)
    return (_channels_per_thread(dim, 512),)


# --- prefill of a causal conv1d over sequences from query_start_loc -------------------


def _final_state(x, old, d, start, end, init, j, width):
    """Column ``j`` of a sequence's last ``width - 1`` inputs, the initial
    state's column ``end - start + j`` (``old``, if there is one) or zeros
    shifted in where the sequence is shorter."""
    tokens = x.size(0)
    src = end - (width - 1) + j
    new = x[torch.clamp(src, min=0, max=tokens - 1), d]
    at = end - start + j
    old = torch.where(init & (at < width - 1), old, torch.zeros_like(old))
    return torch.where(src >= start, new, old)


@per_config(backend="mlir", static_shapes=True)
def _conv_fwd_kernel(
    x: Tensor,
    weight: Tensor,
    bias: Tensor,
    state: Tensor,
    starts: Tensor,
    slots: Tensor,
    has_initial_state: Tensor,
    width: hl.constexpr,
    has_bias: hl.constexpr,
    silu: hl.constexpr,
    sd: hl.constexpr,
    packed: hl.constexpr,
) -> Tensor:
    """``x [tokens, dim]``; ``weight [width, dim]`` if ``packed``, else
    ``[dim, width]``; sequence ``s``
    is ``x[starts[s]:starts[s + 1]]``, convolved after ``state[slots[s]]`` if
    ``has_initial_state[s]``, else after zeros; its last ``width - 1`` inputs
    become that state. The state layout is as in ``_conv_update_kernel``.
    Tiles of channels are the outer loop, run in parallel; the sequences and
    their tokens in order within a tile."""
    dim = x.size(1)
    out = torch.empty_like(x)
    for d in hl.tile(dim):
        for s in hl.grid(slots.size(0)):
            start = starts[s]
            end = starts[s + 1]
            slot = slots[s]
            init = has_initial_state[s]
            for t in hl.tile(start, end):
                acc = hl.zeros([t, d], dtype=torch.float32)
                if has_bias:
                    acc = acc + bias[d].to(torch.float32)[None, :]
                for k in hl.static_range(width):
                    at = t.index + (k - (width - 1))
                    inside = (at >= start)[:, None]
                    xv = hl.load(x, [at, d], extra_mask=inside).to(torch.float32)
                    if packed:
                        wk = weight[k, d].to(torch.float32)
                    else:
                        wk = weight[d, k].to(torch.float32)
                    acc = acc + wk[None, :] * xv
                if init:
                    # Before the sequence: tap k of token i reads column
                    # i - start + k of the state, for the first width - 1 tokens.
                    for k in hl.static_range(width - 1):
                        at = t.index + (k - (width - 1))
                        if packed:
                            wk = weight[k, d].to(torch.float32)
                        else:
                            wk = weight[d, k].to(torch.float32)
                        for j in hl.static_range(width - 1):
                            if sd:
                                col = state[slot, j, d].to(torch.float32)
                            else:
                                col = state[slot, d, j].to(torch.float32)
                            hit = ((at - start) == (j - (width - 1)))[:, None]
                            acc = acc + torch.where(
                                hit, wk[None, :] * col[None, :], 0.0
                            )
                if silu:
                    acc = acc * torch.sigmoid(acc)
                out[t, d] = acc.to(out.dtype)
            # In order of j: column j reads old columns from j + 1 on.
            for j in hl.static_range(width - 1):
                # The state's column end - start + j, if it is one: a choice
                # among the columns from j on, not written yet by this loop.
                at = end - start + j
                old = hl.zeros([d], dtype=x.dtype)
                for m in hl.static_range(width - 1):
                    if m >= j:
                        if sd:
                            old = torch.where(at == m, state[slot, m, d], old)
                        else:
                            old = torch.where(at == m, state[slot, d, m], old)
                if sd:
                    state[slot, j, d] = _final_state(
                        x, old, d, start, end, init, j, width
                    )
                else:
                    state[slot, d, j] = _final_state(
                        x, old, d, start, end, init, j, width
                    )
    return out


def _conv_fwd_tiles(tokens: int, dim: int) -> tuple[int, int]:
    """(channels, tokens) a tile. A small prefill (up to
    ``_FWD_ONE_TILE_ELEMENTS``) as one tile of channels: no parallel region,
    whose start and join cost more than its work. Else
    :func:`_channels_per_thread` (at most 256). 32 tokens a tile: a tile's
    f32 accumulator is at most 32 KiB, within L1."""
    if tokens * dim <= _FWD_ONE_TILE_ELEMENTS:
        return (_next_power_of_2(dim), 32)
    return (_channels_per_thread(dim, 256), 32)


_FWD_ONE_TILE_ELEMENTS = 1 << 14


# --- one decode step of Gated DeltaNet ----------------------------------------------------


@per_config(backend="mlir", static_shapes=True)
def _gdn_decode_kernel(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    A_log: Tensor,
    dt_bias: Tensor,
    state: Tensor,
    idx: Tensor,
    group: hl.constexpr,
    l2norm: hl.constexpr,
    threshold: hl.constexpr,
) -> Tensor:
    """vLLM's tensors: ``q, k [1, batch, qk_heads, K]``; ``v [1, batch,
    v_heads, V]``; ``a, b [batch, v_heads]``; ``state [slots, v_heads, K, V]``;
    value head ``h`` uses query/key head ``h // group``. Row ``r``'s state is
    ``state[idx[r]]``. Returns ``[batch, 1, v_heads, V]``. Blocks of value
    heads and V are the outer loop: a tile of them owns its part of every slot
    and runs in parallel; its heads, and its rows (which may share a slot), in
    order."""
    _, batch, heads, vdim = v.shape
    kdim = q.size(3)
    out = torch.empty([batch, 1, heads, vdim], dtype=v.dtype, device=v.device)
    for hb, c in hl.tile([heads, vdim]):
        for h in hl.tile(hb.begin, hb.end, block_size=1):
            softplus_bias = dt_bias[h].to(torch.float32)
            decay_rate = -torch.exp(A_log[h].to(torch.float32))
            head = h.begin // group
            for r in hl.tile(batch, block_size=1):
                x = a[r, h].to(torch.float32) + softplus_bias[None, :]
                softplus = torch.where(x > threshold, x, torch.log1p(torch.exp(x)))
                decay = torch.exp(decay_rate[None, :] * softplus)
                beta = torch.sigmoid(b[r, h].to(torch.float32))
                qv = q[0, r, head, :].to(torch.float32)
                kv = k[0, r, head, :].to(torch.float32)
                if l2norm:
                    qv = qv * torch.rsqrt(
                        torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-5
                    )
                    kv = kv * torch.rsqrt(
                        torch.sum(kv * kv, dim=-1, keepdim=True) + 1e-5
                    )
                qv = qv * (kdim**-0.5)
                s = state[idx[r], h, :, c].to(torch.float32) * decay[:, :, None, None]
                memory = torch.sum(s * kv[:, None, :, None], dim=2)
                delta = (v[0, r, h, c].to(torch.float32) - memory) * beta[:, :, None]
                s = s + kv[:, None, :, None] * delta[:, :, None, :]
                out[r, 0, h, c] = torch.sum(s * qv[:, None, :, None], dim=2).to(
                    out.dtype
                )
                state[idx[r], h, :, c] = s.to(state.dtype)
    return out


# Up to this many state elements of a step, one tile: no parallel region
# (its start and join cost more than this much work).
_GDN_ONE_TILE_ELEMENTS = 1 << 15


def _gdn_tiles(batch: int, heads: int, kdim: int, vdim: int) -> tuple[int, int]:
    """(value heads, V) a tile. A small step (up to
    ``_GDN_ONE_TILE_ELEMENTS`` state elements) as one tile; else one head and all of V a tile, so a
    row's K x V f32 state (at most 64 x 128 = 32 KiB) stays in L1 between its
    three passes, and the heads run in parallel."""
    if batch * heads * kdim * vdim <= _GDN_ONE_TILE_ELEMENTS:
        return (_next_power_of_2(heads), _next_power_of_2(vdim))
    return (1, _next_power_of_2(vdim))


# --- calls ------------------------------------------------------------------------------------


# Prepared calls per key, the key being what decides the checks and the
# kernel's constexprs: the shapes, dtypes and strides of the arguments, and
# flags. A known key skips the checks and the compilation (but for the
# index ranges, checked on every call); the prepared call checks its
# tensors natively and anything it refuses runs the kernel. Outputs are
# fresh and the states the caller's, so calls take no lock.
_CALLS = Prepared()


def _no_bias(dim: int, dtype: torch.dtype) -> Tensor:
    """A stand-in for a missing bias, which the kernel doesn't read: a tensor
    of its own (an argument sharing memory with another one takes the slow
    path), one per dim and dtype."""
    return constant(("conv_no_bias", dim, dtype), lambda: torch.zeros(dim, dtype=dtype))


# Up to this many indices, Python's min and max over ``tolist()`` cost less
# per call than numpy's conversion and reduction (a fixed cost of about a
# microsecond); past it, numpy's.
_FEW_INDICES = 32


def _check_slots(
    op: str, name: str, idx: Tensor, slots: int, pad: int | None = None
) -> None:
    """Every state index in ``[0, slots)``, or ``pad`` (a row that leaves the
    state alone): IndexRangeError otherwise (an index out of range would
    read and write memory outside the state)."""
    if idx.numel() <= _FEW_INDICES:
        values = idx.tolist()
        if not values or (0 <= min(values) and max(values) < slots):
            return
        rest = [v for v in values if v != pad]
        if not rest or (0 <= min(rest) and max(rest) < slots):
            return
        raise IndexRangeError(
            f"{op}: {name} out of range [0, {slots}): min {min(rest)}, max {max(rest)}"
        )
    if pad is None or 0 <= pad < slots:
        check_index_range(name, idx, slots, op)
    elif pad in (-1, slots):
        check_index_range(
            name, idx, slots + 1 if pad == slots else slots, op, low=min(pad, 0)
        )
    else:
        values = idx.numpy()
        check_index_range(name, values[values != pad], slots, op)


def _check_rows(
    op: str,
    idx: Tensor,
    slots: int,
    starts: Tensor,
    tokens: int,
    names: tuple[str, str],
) -> None:
    """:func:`_check_slots` and :func:`_check_starts` (``names``: the index
    and the starts argument) in one pass for few sequences."""
    if idx.numel() <= _FEW_INDICES and starts.numel() <= _FEW_INDICES:
        values, offsets = idx.tolist(), starts.tolist()
        if (not values or (0 <= min(values) and max(values) < slots)) and (
            not offsets
            or (
                0 <= offsets[0] and offsets[-1] <= tokens and sorted(offsets) == offsets
            )
        ):
            return
    _check_slots(op, names[0], idx, slots)
    _check_starts(op, names[1], starts, tokens)


def _check_starts(op: str, name: str, starts: Tensor, tokens: int) -> None:
    """``starts`` (``[sequences + 1]`` offsets) nondecreasing within ``[0,
    tokens]``: IndexRangeError otherwise (a sequence's range would read and
    write outside the tokens)."""
    if starts.numel() <= _FEW_INDICES:
        values = starts.tolist()
        if not values or (
            0 <= values[0] and values[-1] <= tokens and sorted(values) == values
        ):
            return
        first, last = (values[0], values[-1]) if values else (0, 0)
    else:
        values = starts.numpy()
        first, last = int(values[0]), int(values[-1])
        if 0 <= first and last <= tokens:
            steps = values[1:] - values[:-1]
            if (
                steps.size == 0
                or int(steps.view(_UNSIGNED[steps.itemsize]).max()) <= tokens
            ):
                return
    raise IndexRangeError(
        f"{op}: {name} must be nondecreasing in [0, {tokens}]: "
        f"first {first}, last {last}"
    )


_UNSIGNED = {4: np.uint32, 8: np.uint64}


def _state_view(state: Tensor) -> tuple[Tensor, bool]:
    """The state ``[slots, dim, L]`` as the kernels take it, and whether it is
    slot-major (``[slots, L', dim]``). A contiguous state is passed as it is.
    vLLM's KV-cache layout, a view with strides ``(slot_stride, 1, dim)``, is
    passed as the contiguous ``[slots, slot_stride / dim, dim]`` over the same
    memory, of which the kernels touch the first L rows: a non-contiguous
    argument would be staged, copied in and out whole, on every call. Other
    layouts are staged."""
    if state.is_contiguous():
        return state, False
    slots, dim, length = state.shape
    slot_stride, dim_stride, col_stride = state.stride()
    if (
        dim_stride == 1
        and col_stride == dim
        and slot_stride % dim == 0
        and slot_stride >= length * dim
    ):
        rows = slot_stride // dim
        end = state.storage_offset() + slots * slot_stride
        if end * state.element_size() <= state.untyped_storage().nbytes():
            return state.as_strided((slots, rows, dim), (slot_stride, dim, 1)), True
    return state, False


def _check_conv_args(
    op: str,
    x: Tensor,
    state: Tensor,
    weight: Tensor,
    bias,
    idx,
    batch: int,
    wide: bool,
    packed: bool,
) -> None:
    """``weight`` ``[width, dim]`` if ``packed``, else ``[dim, width]``; ``wide``: the state may have more
    than ``width - 1`` columns, if its layout is slot-major (contiguous on
    dim), as vLLM requires."""
    dim = x.size(-1)
    require(weight.dim() == 2, op, "weight must be [dim, width]")
    width, wdim = (
        (weight.size(0), weight.size(1)) if packed else (weight.size(1), weight.size(0))
    )
    require(wdim == dim and width >= 2, op, "weight must be [dim, width >= 2]")
    require(weight.is_contiguous(), op, "weight must be contiguous")
    require(
        x.dtype == weight.dtype == state.dtype,
        op,
        "x, weight and state must share a dtype",
    )
    require(
        state.dim() == 3 and state.size(1) == dim,
        op,
        "state must be [slots, dim, state_len]",
    )
    if wide and state.size(2) > width - 1:
        require(state.stride(1) == 1, op, "wide conv_states must be contiguous on dim")
    else:
        require(state.size(2) == width - 1, op, "state must be [slots, dim, width - 1]")
    require(bias is None or tuple(bias.shape) == (dim,), op, "bias must be [dim]")
    require(
        tuple(idx.shape) == (batch,) and idx.dtype == torch.int32,
        op,
        "the state indices must be int32 [batch]",
    )


def causal_conv1d_weight_pack(weight: Tensor) -> Tensor:
    """The kernels' layout of a conv weight ``[dim, width]``: ``[width, dim]``,
    contiguous, so a tap's weights of a tile of channels are one load. As
    vLLM's ``causal_conv1d_weight_pack``: done once when the weight is loaded.
    The ops also read an unpacked ``[dim, width]`` weight in place. Not vLLM's
    packed layout: the ops refuse vLLM's packed weight (its shape)."""
    if weight.dim() != 2:
        raise ArgumentError("causal_conv1d_weight_pack: weight must be [dim, width]")
    return weight.t().contiguous()


def _no_accepted() -> Tensor:
    """A stand-in for ``num_accepted_tokens`` where there is none (not read)."""
    return constant(("conv_no_accepted",), lambda: torch.ones(1, dtype=torch.int32))


def _conv_update_call(
    x, state, weight, bias, silu, idx, pad, op, accepted=None, wide=False, packed=False
):
    """Shared by the decode-step ops: ``x [batch, tokens, dim]``, ``weight``
    packed. ``accepted``: vLLM's ``num_accepted_tokens`` (speculative decode)."""
    multi = accepted is not None
    key = (
        op,
        x.shape,
        x.dtype,
        x.stride(),
        state.shape,
        state.stride(),
        state.dtype,
        weight.shape,
        weight.stride(),
        weight.dtype,
        None if bias is None else (bias.shape, bias.dtype),
        bool(silu),
        idx.shape,
        idx.dtype,
        pad,
        None if accepted is None else (accepted.shape, accepted.dtype),
        packed,
    )
    entry = _CALLS.get(key)
    if entry is not None and not multi:
        _check_slots(op, "conv_state_indices", idx, state.size(0), pad)
        view, _ = _state_view(state)
        args = (
            x,
            view,
            weight,
            entry.consts[0] if bias is None else bias,
            idx,
            entry.consts[1],
        )
        out = entry.call(*args)
        return entry.kernel(*args, *entry.bound) if out is REFUSED else out
    require(x.dim() == 3, op, "x must be [batch, tokens, dim]")
    batch, tokens, dim = x.shape
    require(tokens >= 1, op, "expect non-empty sequence")
    _check_conv_args(op, x, state, weight, bias, idx, batch, wide, packed)
    width = weight.size(0) if packed else weight.size(1)
    if multi:
        require(
            tuple(accepted.shape) == (batch,) and accepted.dtype == torch.int32,
            op,
            "num_accepted_tokens must be int32 [batch]",
        )
        require(width == 4, op, "support only width of 4 for 3D x")
        require(
            state.stride(1) == 1 and state.stride(2) == dim,
            op,
            "3D x requires SD conv_states layout",
        )
        require(state.size(2) >= tokens, op, "state_len must be >= seqlen for 3D x")
        if batch:
            low, high = int(accepted.min()), int(accepted.max())
            if (idx == pad).any():
                raise RuntimeError(f"{op}: 3D x does not support pad slots.")
            if int(idx.min()) < 0 or int(idx.max()) >= state.size(0):
                raise RuntimeError(f"{op}: conv_state_indices out of range.")
            if low < 1 or high > tokens:
                raise RuntimeError(f"{op}: num_accepted_tokens must be in [1, seqlen].")
            if high - 1 + width - 1 > state.size(2):
                raise RuntimeError(f"{op}: history window exceeds conv_states.")
        keep = state.size(2)
        # The rows of the flat slot-major state each row reads and writes.
        view, _ = _state_view(state)
        rows_per_slot = view.size(1)
        first = idx.long()[:, None] * rows_per_slot
        history = first + accepted.long()[:, None] - 1 + torch.arange(width - 1)
        sources = first + accepted.long()[:, None] + torch.arange(keep)
        accepted = torch.cat([history, sources, first + torch.arange(keep)], dim=1).to(
            torch.int32
        )
    else:
        keep = width - 1
        _check_slots(op, "conv_state_indices", idx, state.size(0), pad)
    view, sd = _state_view(state)
    if multi:
        require(sd, op, "3D x requires SD conv_states layout")
        view = view.view(-1, dim)
    consts = (_no_bias(dim, x.dtype), _no_accepted())  # the fast path's stand-ins
    args = (
        x,
        view,
        weight,
        consts[0] if bias is None else bias,
        idx,
        accepted if multi else consts[1],
    )
    if entry is not None:
        return entry.run(*args)
    flags = (width, keep, bias is not None, bool(silu), int(pad), sd, multi, packed)
    kernel = _conv_update_kernel(_conv_update_tiles(batch * tokens, dim))
    return _CALLS.run(key, kernel, args, flags, consts=consts)


def causal_conv1d_update(
    x: Tensor,
    conv_states: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    silu_activation: bool,
    conv_state_indices: Tensor,
    is_weight_packed: bool = False,
    num_accepted_tokens: Tensor | None = None,
    pad_slot_id: int = -1,
) -> Tensor:
    """vLLM's ``causal_conv1d_update_cpu``: ``x [batch, dim]`` (one token a
    row), or ``[batch, seqlen, dim]`` with ``num_accepted_tokens`` (speculative
    decode: the history starts at the last accepted token, and the state, of
    at least ``seqlen`` columns, keeps the last ones). ``conv_states [slots,
    dim, state_len]`` (any layout; ``state_len > width - 1`` only contiguous
    on dim) is updated in place at the rows of ``conv_state_indices``; for 2D
    x only its first ``width - 1`` columns. ``weight`` is ``[dim, width]``,
    or from ``causal_conv1d_weight_pack`` if ``is_weight_packed``."""
    op = "causal_conv1d_update"
    packed = bool(is_weight_packed)
    if conv_state_indices is None:  # vLLM: row b uses slot b
        conv_state_indices = _arange(x.size(0))
    if x.dim() == 3:
        if num_accepted_tokens is None:
            raise RuntimeError(f"{op}: num_accepted_tokens is required for 3D x.")
        return _conv_update_call(
            x,
            conv_states,
            weight,
            bias,
            silu_activation,
            conv_state_indices,
            int(pad_slot_id),
            op,
            num_accepted_tokens,
            wide=True,
            packed=packed,
        )
    if num_accepted_tokens is not None:
        raise RuntimeError(f"{op}: num_accepted_tokens is only supported for 3D x.")
    require(
        x.dim() == 2 and x.is_contiguous(), op, "x must be a contiguous [batch, dim]"
    )
    out = _conv_update_call(
        x.unsqueeze(1),
        conv_states,
        weight,
        bias,
        silu_activation,
        conv_state_indices,
        int(pad_slot_id),
        op,
        wide=True,
        packed=packed,
    )
    return out.squeeze(1)


def causal_conv1d_update_vec(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    activation: str | None = None,
    conv_state_indices: Tensor | None = None,
    query_start_loc: Tensor | None = None,
    pad_slot_id: int = 0,
) -> Tensor:
    """vLLM's ``causal_conv1d_update_cpu`` of the Mamba layers
    (``causal_conv1d_update_cpu_vec``): ``x [batch, dim]`` or ``[batch, dim,
    seqlen]``, tokens in order; ``conv_state [slots, dim, width - 1]`` (any
    layout). Rows whose slot is ``pad_slot_id`` output ``x`` and leave the
    state alone. Arguments in the order of vLLM's op; ``query_start_loc`` is
    not used (nor by vLLM's op). As vLLM's op: a weight or state of another
    dtype than x is converted (the state's update copied back), indices of
    another integer dtype too."""
    op = "causal_conv1d_update_vec"
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"{op}: activation {activation!r}")
    require(x.dim() in (2, 3), op, "x must be [batch, dim] or [batch, dim, seqlen]")
    if conv_state_indices is None:
        conv_state_indices = _arange(x.size(0))
    elif (
        conv_state_indices.dtype != torch.int32
        and not conv_state_indices.is_floating_point()
    ):
        conv_state_indices = conv_state_indices.to(torch.int32)
    if weight.dtype != x.dtype:
        weight = weight.to(x.dtype)
    state = conv_state if conv_state.dtype == x.dtype else conv_state.to(x.dtype)
    rows = x.unsqueeze(1) if x.dim() == 2 else x.transpose(1, 2)
    out = _conv_update_call(
        rows,
        state,
        weight,
        bias,
        activation is not None,
        conv_state_indices,
        int(pad_slot_id),
        op,
    )
    if state is not conv_state:
        conv_state.copy_(state)
    if x.dim() == 2:
        return out.squeeze(1)
    return out.transpose(1, 2) if x.size(2) == 1 else out.transpose(1, 2).contiguous()


def _no_initial_state(n: int) -> Tensor:
    return constant(
        ("conv_no_initial_state", n), lambda: torch.zeros(n, dtype=torch.bool)
    )


def _arange(n: int) -> Tensor:
    return constant(("conv_arange", n), lambda: torch.arange(n, dtype=torch.int32))


def causal_conv1d_fwd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    conv_states: Tensor,
    query_start_loc: Tensor,
    cache_indices: Tensor,
    has_initial_state: Tensor,
    silu_activation: bool,
    is_weight_packed: bool = False,
) -> Tensor:
    """vLLM's ``causal_conv1d_fwd_cpu`` with ``query_start_loc`` (varlen):
    ``x [dim, tokens]``, a transposed view of ``[tokens, dim]``; the output
    has x's layout. ``conv_states [slots, dim, width - 1]`` (any layout) gets
    each sequence's last inputs at ``cache_indices``. ``weight`` as in
    ``causal_conv1d_update``."""
    op = "causal_conv1d_fwd"
    packed = bool(is_weight_packed)
    require(
        x.dim() == 2, op, "x must be the transposed view of a contiguous [tokens, dim]"
    )
    if cache_indices is None:  # vLLM: sequence s uses slot s
        cache_indices = _arange(query_start_loc.size(0) - 1)
    if has_initial_state is None:  # no initial states
        has_initial_state = _no_initial_state(query_start_loc.size(0) - 1)
    rows = x.t()
    key = (
        op,
        x.shape,
        x.stride(),
        x.dtype,
        weight.shape,
        weight.stride(),
        weight.dtype,
        None if bias is None else (bias.shape, bias.dtype),
        conv_states.shape,
        conv_states.stride(),
        conv_states.dtype,
        query_start_loc.shape,
        query_start_loc.dtype,
        cache_indices.shape,
        cache_indices.dtype,
        has_initial_state.shape,
        has_initial_state.dtype,
        bool(silu_activation),
        packed,
    )
    entry = _CALLS.get(key)
    if entry is not None:
        _check_rows(
            op,
            cache_indices,
            conv_states.size(0),
            query_start_loc,
            rows.size(0),
            ("cache_indices", "query_start_loc"),
        )
        view, _ = _state_view(conv_states)
        args = (
            rows,
            weight,
            entry.consts[0] if bias is None else bias,
            view,
            query_start_loc,
            cache_indices,
            has_initial_state,
        )
        out = entry.call(*args)
        return (entry.kernel(*args, *entry.bound) if out is REFUSED else out).t()
    require(
        x.dim() == 2 and x.stride(0) == 1 and x.stride(1) == x.size(0),
        op,
        "x must be the transposed view of a contiguous [tokens, dim]",
    )
    if rows.size(0) == 0:
        return _empty_prefill(
            op,
            rows,
            conv_states,
            weight,
            bias,
            query_start_loc,
            cache_indices,
            has_initial_state,
            packed,
        )
    seqs = cache_indices.size(0)
    _check_conv_args(
        op, rows, conv_states, weight, bias, cache_indices, seqs, True, packed
    )
    require(
        tuple(query_start_loc.shape) == (seqs + 1,)
        and query_start_loc.dtype == torch.int32,
        op,
        "query_start_loc must be int32 [batch + 1]",
    )
    require(
        tuple(has_initial_state.shape) == (seqs,)
        and has_initial_state.dtype == torch.bool,
        op,
        "has_initial_state must be bool [batch]",
    )
    _check_slots(op, "cache_indices", cache_indices, conv_states.size(0))
    _check_starts(op, "query_start_loc", query_start_loc, rows.size(0))
    view, sd = _state_view(conv_states)
    flags = (
        weight.size(0) if packed else weight.size(1),
        bias is not None,
        bool(silu_activation),
        sd,
        packed,
    )
    args = (
        rows,
        weight,
        _no_bias(rows.size(1), rows.dtype) if bias is None else bias,
        view,
        query_start_loc,
        cache_indices,
        has_initial_state,
    )
    out = _CALLS.run(
        key,
        _conv_fwd_kernel(_conv_fwd_tiles(rows.size(0), rows.size(1))),
        args,
        flags,
        consts=(_no_bias(rows.size(1), rows.dtype),),
    )
    return out.t()


def _empty_prefill(
    op,
    rows,
    conv_states,
    weight,
    bias,
    query_start_loc,
    cache_indices,
    has_initial_state,
    packed,
):
    """No tokens, as vLLM's op: every sequence is empty, so a sequence without
    an initial state gets a zero state and one with an initial state keeps it;
    the output is empty, in x's layout (not cached)."""
    seqs = cache_indices.size(0)
    _check_conv_args(
        op, rows, conv_states, weight, bias, cache_indices, seqs, True, packed
    )
    require(
        tuple(query_start_loc.shape) == (seqs + 1,)
        and query_start_loc.dtype == torch.int32,
        op,
        "query_start_loc must be int32 [batch + 1]",
    )
    require(
        tuple(has_initial_state.shape) == (seqs,)
        and has_initial_state.dtype == torch.bool,
        op,
        "has_initial_state must be bool [batch]",
    )
    require(
        not bool(query_start_loc.any()), op, "no tokens, but query_start_loc names some"
    )
    _check_slots(op, "cache_indices", cache_indices, conv_states.size(0))
    width = weight.size(0) if packed else weight.size(1)
    for s in range(seqs):
        if not bool(has_initial_state[s]):
            conv_states[int(cache_indices[s]), :, : width - 1] = 0
    return rows.new_empty(rows.shape).t()


def fused_sigmoid_gating_delta_rule_update(
    A_log: Tensor,
    dt_bias: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    b: Tensor,
    initial_state_source: Tensor,
    initial_state_indices: Tensor,
    cu_seqlens: Tensor,
    use_qk_l2norm_in_kernel: bool,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> Tensor:
    """vLLM's ``fused_sigmoid_gating_delta_rule_update_cpu``: one token per
    row, ``q, k [1, batch, qk_heads, K]``, ``v [1, batch, v_heads, V]``; the
    state rows ``initial_state_source[initial_state_indices]``
    (``[v_heads, K, V]`` each) are updated in place. Returns ``[batch, 1,
    v_heads, V]``. As vLLM, ``softplus_beta`` is not used, and nor is
    ``cu_seqlens`` but for its shape."""
    op = "fused_sigmoid_gating_delta_rule_update"
    state = initial_state_source
    idx = initial_state_indices
    key = (
        op,
        q.shape,
        q.dtype,
        q.stride(),
        k.shape,
        k.stride(),
        v.shape,
        v.stride(),
        a.shape,
        b.shape,
        A_log.shape,
        dt_bias.shape,
        state.shape,
        state.stride(),
        state.dtype,
        idx.shape,
        idx.dtype,
        cu_seqlens.shape,
        bool(use_qk_l2norm_in_kernel),
        float(softplus_threshold),
    )
    entry = _CALLS.get(key)
    if entry is not None:
        _check_slots(op, "initial_state_indices", idx, state.size(0))
        args = (q, k, v, a, b, A_log, dt_bias, state, idx)
        out = entry.call(*args)
        return entry.kernel(*args, *entry.bound) if out is REFUSED else out
    require(
        q.dim() == 4 and q.size(0) == 1,
        op,
        "q must be [1, batch, heads, K]: one token a row",
    )
    _, batch, qk_heads, kdim = q.shape
    require(v.dim() == 4, op, "v must be [1, batch, v_heads, V]")
    heads, vdim = v.size(2), v.size(3)
    require(k.shape == q.shape and v.shape[:2] == q.shape[:2], op, "q, k, v shapes")
    require(heads % qk_heads == 0, op, "value heads must be a multiple of query heads")
    require(
        tuple(a.shape) == (batch, heads) and tuple(b.shape) == (batch, heads),
        op,
        "a, b must be [batch, heads]",
    )
    require(
        tuple(A_log.shape) == (heads,) and tuple(dt_bias.shape) == (heads,),
        op,
        "A_log, dt_bias must be [heads]",
    )
    require(
        state.dim() == 4
        and tuple(state.shape[1:]) == (heads, kdim, vdim)
        and state.dtype in (torch.float32, torch.bfloat16, torch.float16),
        op,
        "state must be f32, bf16 or f16 [slots, heads, K, V]",
    )
    require(
        tuple(idx.shape) == (batch,) and idx.dtype == torch.int32,
        op,
        "initial_state_indices must be int32 [batch]",
    )
    require(
        tuple(cu_seqlens.shape) == (batch + 1,), op, "cu_seqlens must be [batch + 1]"
    )
    if batch == 0:  # as vLLM's op: an empty result, no state touched (not cached)
        return torch.empty([0, 1, heads, vdim], dtype=v.dtype)
    _check_slots(op, "initial_state_indices", idx, state.size(0))
    flags = (
        heads // qk_heads,
        bool(use_qk_l2norm_in_kernel),
        float(softplus_threshold),
    )
    args = (q, k, v, a, b, A_log, dt_bias, state, idx)
    return _CALLS.run(
        key, _gdn_decode_kernel(_gdn_tiles(batch, heads, kdim, vdim)), args, flags
    )

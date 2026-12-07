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

import threading
from typing import Callable

import helion
import helion.language as hl
import helion_mlir_backend
import torch
from torch import Tensor

from .kernels import per_config


def _next_power_of_2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


# --- one decode step of a causal conv1d ---------------------------------------------------


@per_config(backend="mlir", static_shapes=True)
def _conv_update_kernel(
    x: Tensor,
    state: Tensor,
    weight: Tensor,
    bias: Tensor,
    idx: Tensor,
    width: hl.constexpr,
    has_bias: hl.constexpr,
    silu: hl.constexpr,
    pad: hl.constexpr,
    sd: hl.constexpr,
) -> Tensor:
    """``x [batch, dim]``; ``state [slots, dim, >= width - 1]``, or with
    ``sd`` ``[slots, >= width - 1, dim]``; ``weight [dim, width]``. Row ``b``
    uses and shifts the state of slot ``idx[b]``; a row whose slot is ``pad``
    leaves it alone and outputs x. Channels are the outer loop: each tile of
    them owns its part of every slot, so those tiles run in parallel (rows may
    share a slot, so the loop over them runs in order)."""
    batch, dim = x.shape
    out = torch.empty_like(x)
    for d, b in hl.tile([dim, batch]):
        slot = idx[b]
        live = (slot != pad)[:, None]
        xv = x[b, d].to(torch.float32)
        acc = weight[d, width - 1].to(torch.float32)[None, :] * xv
        if has_bias:
            acc = acc + bias[d].to(torch.float32)[None, :]
        # The layout is a constexpr: one of the two branches is compiled.
        # The output is stored before the state is shifted: reads of the old
        # state after a write to it would make the compiler copy the state.
        if sd:
            for k in hl.static_range(width - 1):
                tap = state[slot, k, d].to(torch.float32)
                acc = acc + weight[d, k].to(torch.float32)[None, :] * tap
        else:
            for k in hl.static_range(width - 1):
                tap = state[slot, d, k].to(torch.float32)
                acc = acc + weight[d, k].to(torch.float32)[None, :] * tap
        if silu:
            acc = acc * torch.sigmoid(acc)
        out[b, d] = torch.where(live, acc, xv).to(out.dtype)
        if sd:
            for k in hl.static_range(width - 2):
                hl.store(state, [slot, k, d], state[slot, k + 1, d], extra_mask=live)
            hl.store(state, [slot, width - 2, d], x[b, d], extra_mask=live)
        else:
            for k in hl.static_range(width - 2):
                hl.store(state, [slot, d, k], state[slot, d, k + 1], extra_mask=live)
            hl.store(state, [slot, d, width - 2], x[b, d], extra_mask=live)
    return out


# Up to this many outputs, one tile: a grid of one tile runs without a
# parallel region, whose start and join on 64 threads cost more than the work.
_ONE_TILE_ELEMENTS = 4096


def _conv_update_tiles(batch: int, dim: int) -> tuple[int, int]:
    """(channels, rows) a tile. Small steps as one tile of channels; else 512
    channels (1 KiB of bf16 x, out and each state column), so that 8192
    channels make 16 tiles. One row a tile: its slot is one position."""
    if batch * dim <= _ONE_TILE_ELEMENTS:
        return (_next_power_of_2(dim), 1)
    return (512, 1)


# --- prefill of a causal conv1d over sequences from query_start_loc -------------------


def _final_state(x, old, d, start, end, init, j, width):
    """Column ``j`` of a sequence's last ``width - 1`` inputs, the initial
    state's column ``end - start + j`` (``old``, clamped to the state) or
    zeros shifted in where the sequence is shorter."""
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
) -> Tensor:
    """``x [tokens, dim]``; sequence ``s`` is ``x[starts[s]:starts[s + 1]]``,
    convolved after ``state[slots[s]]`` if ``has_initial_state[s]``, else
    after zeros; its last ``width - 1`` inputs become that state. The state
    layout is as in ``_conv_update_kernel``. Channels are the outer loop, run
    in parallel; sequences and their tokens in order within a tile."""
    dim = x.size(1)
    out = torch.empty_like(x)
    for d, s in hl.tile([dim, slots.size(0)], block_size=[None, 1]):
        start = starts[s.begin]
        end = starts[s.begin + 1]
        slot = slots[s.begin]
        init = has_initial_state[s.begin]
        for t in hl.tile(start, end):
            acc = hl.zeros([t, d], dtype=torch.float32)
            if has_bias:
                acc = acc + bias[d].to(torch.float32)[None, :]
            for k in hl.static_range(width):
                at = t.index + (k - (width - 1))
                inside = (at >= start)[:, None]
                xv = hl.load(x, [at, d], extra_mask=inside).to(torch.float32)
                # Before the sequence: column at - start + width - 1 of the state.
                before = torch.zeros_like(xv)
                for j in hl.static_range(width - 1):
                    if sd:
                        col = state[slot, j, d].to(torch.float32)
                    else:
                        col = state[slot, d, j].to(torch.float32)
                    col = torch.where(init, col, 0.0)
                    hit = ((at - start) == (j - (width - 1)))[:, None]
                    before = torch.where(hit, col[None, :], before)
                acc = acc + weight[d, k].to(torch.float32)[None, :] * (xv + before)
            if silu:
                acc = acc * torch.sigmoid(acc)
            out[t, d] = acc.to(out.dtype)
        # In order of j: column j reads old columns from j + 1 on.
        for j in hl.static_range(width - 1):
            at = torch.clamp(end - start + j, max=width - 2)
            if sd:
                old = state[slot, at, d]
                state[slot, j, d] = _final_state(x, old, d, start, end, init, j, width)
            else:
                old = state[slot, d, at]
                state[slot, d, j] = _final_state(x, old, d, start, end, init, j, width)
    return out


def _conv_fwd_tiles(dim: int) -> tuple[int, int]:
    """32 channels by 32 tokens: dim / 32 tiles of channels run in parallel,
    and a tile's f32 accumulator is 4 KiB."""
    return (min(32, _next_power_of_2(dim)), 32)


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
    ``state[idx[r]]``. Returns ``[batch, 1, v_heads, V]``. Value heads and V
    are the outer loops: a tile of them owns its part of every slot and runs
    in parallel; rows (which may share a slot) in order."""
    _, batch, heads, vdim = v.shape
    kdim = q.size(3)
    out = torch.empty([batch, 1, heads, vdim], dtype=v.dtype, device=v.device)
    for h, c, r in hl.tile([heads, vdim, batch], block_size=[1, None, 1]):
        x = a[r, h].to(torch.float32) + dt_bias[h].to(torch.float32)[None, :]
        softplus = torch.where(x > threshold, x, torch.log1p(torch.exp(x)))
        decay = torch.exp(-torch.exp(A_log[h].to(torch.float32))[None, :] * softplus)
        beta = torch.sigmoid(b[r, h].to(torch.float32))
        head = h.begin // group
        qv = q[0, r, head, :].to(torch.float32)
        kv = k[0, r, head, :].to(torch.float32)
        if l2norm:
            qv = qv * torch.rsqrt(torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-5)
            kv = kv * torch.rsqrt(torch.sum(kv * kv, dim=-1, keepdim=True) + 1e-5)
        qv = qv * (kdim**-0.5)
        s = state[idx[r], h, :, c].to(torch.float32) * decay[:, :, None, None]
        memory = torch.sum(s * kv[:, None, :, None], dim=2)
        delta = (v[0, r, h, c].to(torch.float32) - memory) * beta[:, :, None]
        s = s + kv[:, None, :, None] * delta[:, :, None, :]
        out[r, 0, h, c] = torch.sum(s * qv[:, None, :, None], dim=2).to(out.dtype)
        state[idx[r], h, :, c] = s.to(state.dtype)
    return out


def _gdn_tiles(vdim: int) -> tuple[int]:
    """V a tile (the only block size; value heads and rows go one at a time):
    all of V, so a row's K x V f32 state (at most 64 x 128 = 32 KiB) stays in
    L1 between its three passes."""
    return (_next_power_of_2(vdim),)


# --- calls ------------------------------------------------------------------------------------


class _Calls:
    """A native prepared call per key, the key being what decides the checks
    and the kernel's constexprs: the shapes, dtypes and strides of the
    arguments, and flags. A known key skips the checks and the compilation;
    the prepared call checks its tensors natively and takes the kernel's
    general path for anything else (e.g. other data pointers' alignment). The
    per-call host work of a kernel call costs as much as these small ops. A
    lock per call keeps two threads apart; one lock for adding calls."""

    def __init__(self) -> None:
        self.calls: dict[tuple, tuple[threading.Lock, Callable[..., object]]] = {}
        self._adding = threading.Lock()

    def get(self, key: tuple) -> tuple[threading.Lock, Callable[..., object]] | None:
        return self.calls.get(key)

    def add(self, kernel: helion.Kernel, key: tuple, args: tuple, bound: tuple) -> object:
        """Run ``kernel(*args, *bound)`` (compiling it) and keep its prepared call."""
        with self._adding:
            result = kernel(*args, *bound)  # compiles; records the native plan
            everything = (*args, *bound)
            call = helion_mlir_backend.prepared_call(
                kernel.bind(everything),
                everything,
                range(len(args)),
                lambda *v: kernel(*v, *bound),
            )
            self.calls[key] = (threading.Lock(), call or (lambda *v: kernel(*v, *bound)))
        return result


_CALLS = _Calls()


_NO_BIAS: dict[tuple, Tensor] = {}


def _no_bias(weight: Tensor) -> Tensor:
    """A stand-in for a missing bias, which the kernel doesn't read: a tensor
    of its own (an argument sharing memory with another one takes the slow
    path), one per dim and dtype."""
    key = (weight.size(0), weight.dtype)
    if key not in _NO_BIAS:
        with torch.inference_mode(False):
            _NO_BIAS[key] = torch.zeros(weight.size(0), dtype=weight.dtype)
    return _NO_BIAS[key]


def _check(cond: bool, op: str, what: str) -> None:
    if not cond:
        raise ValueError(f"{op}: {what}")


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
    if dim_stride == 1 and col_stride == dim and slot_stride % dim == 0 and slot_stride >= length * dim:
        rows = slot_stride // dim
        end = state.storage_offset() + slots * slot_stride
        if end * state.element_size() <= state.untyped_storage().nbytes():
            return state.as_strided((slots, rows, dim), (slot_stride, dim, 1)), True
    return state, False


def _check_conv_args(op: str, x: Tensor, state: Tensor, weight: Tensor, bias, idx, batch: int) -> None:
    dim = x.size(-1)
    width = weight.size(-1)
    _check(weight.dim() == 2 and weight.size(0) == dim and width >= 2, op, "weight must be [dim, width >= 2]")
    _check(x.dtype == weight.dtype == state.dtype, op, "x, weight and state must share a dtype")
    _check(
        state.dim() == 3 and state.size(1) == dim and state.size(2) == width - 1,
        op,
        "state must be [slots, dim, width - 1]",
    )
    _check(bias is None or tuple(bias.shape) == (dim,), op, "bias must be [dim]")
    _check(
        tuple(idx.shape) == (batch,) and idx.dtype == torch.int32,
        op,
        "the state indices must be int32 [batch]",
    )


def _conv_update_call(x, state, weight, bias, silu, idx, pad, op):
    """Shared by both decode-step ops: ``x [batch, dim]``, contiguous."""
    key = (op, x.shape, x.dtype, x.stride(), state.shape, state.stride(), state.dtype,
           weight.shape, weight.dtype, None if bias is None else bias.shape, bool(silu),
           idx.shape, idx.dtype, pad)
    entry = _CALLS.get(key)
    if entry is not None:
        lock, call = entry
        view, _ = _state_view(state)
        with lock:
            return call(x, view, weight, _no_bias(weight) if bias is None else bias, idx)
    _check(x.dim() == 2, op, "x must be [batch, dim]")
    _check(x.is_contiguous(), op, "x must be contiguous")
    batch, dim = x.shape
    _check_conv_args(op, x, state, weight, bias, idx, batch)
    view, sd = _state_view(state)
    flags = (weight.size(1), bias is not None, bool(silu), int(pad), sd)
    kernel = _conv_update_kernel(_conv_update_tiles(batch, dim))
    args = (x, view, weight, _no_bias(weight) if bias is None else bias, idx)
    return _CALLS.add(kernel, key, args, flags)


def causal_conv1d_update(
    x: Tensor,
    conv_states: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    silu_activation: bool,
    conv_state_indices: Tensor,
) -> Tensor:
    """vLLM's ``causal_conv1d_update_cpu`` for 2D ``x [batch, dim]`` (one
    token a row): ``conv_states [slots, dim, width - 1]`` (any layout) is
    updated in place at the rows of ``conv_state_indices``. ``weight`` is
    unpacked ``[dim, width]``."""
    return _conv_update_call(
        x, conv_states, weight, bias, silu_activation, conv_state_indices, -1,
        "causal_conv1d_update",
    )


def causal_conv1d_update_vec(
    x: Tensor,
    conv_state: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    activation: str | None = None,
    conv_state_indices: Tensor | None = None,
    pad_slot_id: int = 0,
) -> Tensor:
    """vLLM's ``causal_conv1d_update_cpu`` of the Mamba layers
    (``causal_conv1d_update_cpu_vec``) for one token a row: ``x [batch, dim]``
    or ``[batch, dim, 1]``; rows whose slot is ``pad_slot_id`` output ``x``
    and leave the state alone."""
    op = "causal_conv1d_update_vec"
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"{op}: activation {activation!r}")
    squeeze = x.dim() == 3
    if squeeze:
        _check(x.size(2) == 1, op, "x must be [batch, dim(, 1)]: one token a row")
        x = x.view(x.shape[:2])
    if conv_state_indices is None:
        conv_state_indices = _arange(x.size(0))
    out = _conv_update_call(
        x, conv_state, weight, bias, activation is not None, conv_state_indices,
        int(pad_slot_id), op,
    )
    return out.unsqueeze(-1) if squeeze else out


_ARANGE: dict[int, Tensor] = {}


def _arange(n: int) -> Tensor:
    if n not in _ARANGE:
        with torch.inference_mode(False):
            _ARANGE[n] = torch.arange(n, dtype=torch.int32)
    return _ARANGE[n]


def causal_conv1d_fwd(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    conv_states: Tensor,
    query_start_loc: Tensor,
    cache_indices: Tensor,
    has_initial_state: Tensor,
    silu_activation: bool,
) -> Tensor:
    """vLLM's ``causal_conv1d_fwd_cpu`` with ``query_start_loc`` (varlen):
    ``x [dim, tokens]``, a transposed view of ``[tokens, dim]``; the output
    has x's layout. ``conv_states [slots, dim, width - 1]`` (any layout) gets
    each sequence's last inputs at ``cache_indices``."""
    op = "causal_conv1d_fwd"
    rows = x.t()
    key = (op, x.shape, x.stride(), x.dtype, weight.shape, weight.dtype,
           None if bias is None else bias.shape, conv_states.shape, conv_states.stride(),
           conv_states.dtype, query_start_loc.shape, query_start_loc.dtype,
           cache_indices.shape, cache_indices.dtype, has_initial_state.shape,
           has_initial_state.dtype, bool(silu_activation))
    entry = _CALLS.get(key)
    if entry is not None:
        lock, call = entry
        view, _ = _state_view(conv_states)
        with lock:
            out = call(rows, weight, _no_bias(weight) if bias is None else bias, view,
                       query_start_loc, cache_indices, has_initial_state)
        return out.t()
    _check(x.dim() == 2 and x.stride(0) == 1 and x.stride(1) == x.size(0), op,
           "x must be the transposed view of a contiguous [tokens, dim]")
    _check(rows.size(0) > 0, op, "no tokens")
    seqs = cache_indices.size(0)
    _check_conv_args(op, rows, conv_states, weight, bias, cache_indices, seqs)
    _check(tuple(query_start_loc.shape) == (seqs + 1,) and query_start_loc.dtype == torch.int32,
           op, "query_start_loc must be int32 [batch + 1]")
    _check(tuple(has_initial_state.shape) == (seqs,) and has_initial_state.dtype == torch.bool,
           op, "has_initial_state must be bool [batch]")
    view, sd = _state_view(conv_states)
    flags = (weight.size(1), bias is not None, bool(silu_activation), sd)
    args = (rows, weight, _no_bias(weight) if bias is None else bias, view, query_start_loc,
            cache_indices, has_initial_state)
    out = _CALLS.add(_conv_fwd_kernel(_conv_fwd_tiles(rows.size(1))), key, args, flags)
    return out.t()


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
    key = (op, q.shape, q.dtype, q.stride(), k.shape, k.stride(), v.shape, v.stride(),
           a.shape, b.shape, A_log.shape, dt_bias.shape, state.shape, state.stride(),
           state.dtype, idx.shape, idx.dtype, cu_seqlens.shape,
           bool(use_qk_l2norm_in_kernel), float(softplus_threshold))
    entry = _CALLS.get(key)
    if entry is not None:
        lock, call = entry
        with lock:
            return call(q, k, v, a, b, A_log, dt_bias, state, idx)
    _check(q.dim() == 4 and q.size(0) == 1, op, "q must be [1, batch, heads, K]: one token a row")
    _, batch, qk_heads, kdim = q.shape
    _check(v.dim() == 4, op, "v must be [1, batch, v_heads, V]")
    heads, vdim = v.size(2), v.size(3)
    _check(k.shape == q.shape and v.shape[:2] == q.shape[:2], op, "q, k, v shapes")
    _check(heads % qk_heads == 0, op, "value heads must be a multiple of query heads")
    _check(tuple(a.shape) == (batch, heads) and tuple(b.shape) == (batch, heads), op,
           "a, b must be [batch, heads]")
    _check(tuple(A_log.shape) == (heads,) and tuple(dt_bias.shape) == (heads,), op,
           "A_log, dt_bias must be [heads]")
    _check(
        state.dim() == 4 and tuple(state.shape[1:]) == (heads, kdim, vdim)
        and state.dtype in (torch.float32, torch.bfloat16, torch.float16),
        op,
        "state must be f32, bf16 or f16 [slots, heads, K, V]",
    )
    _check(tuple(idx.shape) == (batch,) and idx.dtype == torch.int32,
           op, "initial_state_indices must be int32 [batch]")
    _check(tuple(cu_seqlens.shape) == (batch + 1,), op, "cu_seqlens must be [batch + 1]")
    flags = (heads // qk_heads, bool(use_qk_l2norm_in_kernel), float(softplus_threshold))
    args = (q, k, v, a, b, A_log, dt_bias, state, idx)
    return _CALLS.add(_gdn_decode_kernel(_gdn_tiles(vdim)), key, args, flags)

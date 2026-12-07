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
) -> Tensor:
    """``x [batch, dim]``; ``state [slots, dim, width - 1]`` in any layout;
    ``weight [dim, width]``. Row ``b`` uses and shifts the state of slot
    ``idx[b]``; a row whose slot is ``pad`` leaves it alone and outputs x."""
    batch, dim = x.shape
    out = torch.empty_like(x)
    for b, d in hl.tile([batch, dim]):
        slot = idx[b]
        live = (slot != pad)[:, None]
        xv = x[b, d].to(torch.float32)
        acc = weight[d, width - 1].to(torch.float32)[None, :] * xv
        if has_bias:
            acc = acc + bias[d].to(torch.float32)[None, :]
        for k in hl.static_range(width - 1):
            acc = acc + weight[d, k].to(torch.float32)[None, :] * state[slot, d, k].to(
                torch.float32
            )
        for k in hl.static_range(width - 2):
            hl.store(state, [slot, d, k], state[slot, d, k + 1], extra_mask=live)
        hl.store(state, [slot, d, width - 2], x[b, d], extra_mask=live)
        if silu:
            acc = acc * torch.sigmoid(acc)
        out[b, d] = torch.where(live, acc, xv).to(out.dtype)
    return out


# Up to this many outputs, one tile: a grid of one tile runs without a
# parallel region, whose start and join on 64 threads cost more than the work.
_ONE_TILE_ELEMENTS = 4096


def _conv_update_tiles(batch: int, dim: int) -> tuple[int, int]:
    """Small steps as one tile; else rows of 512 channels (2 KiB of bf16 x,
    out and each state column), so that 8192 channels make 16 tiles a row."""
    if batch * dim <= _ONE_TILE_ELEMENTS:
        return (_next_power_of_2(batch), _next_power_of_2(dim))
    return (1, 512)


# --- prefill of a causal conv1d over sequences from query_start_loc -------------------


def _final_state(x, state, d, slot, start, end, init, j, width):
    """Column ``j`` of a sequence's last ``width - 1`` inputs, the initial
    state (or zeros) shifted in where the sequence is shorter."""
    tokens = x.size(0)
    src = end - (width - 1) + j
    new = x[torch.clamp(src, min=0, max=tokens - 1), d]
    at = end - start + j
    old = state[slot, d, torch.clamp(at, max=width - 2)]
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
) -> Tensor:
    """``x [tokens, dim]``; sequence ``s`` is ``x[starts[s]:starts[s + 1]]``,
    convolved after ``state[slots[s]]`` (``[dim, width - 1]``, any layout) if
    ``has_initial_state[s]``, else after zeros; its last ``width - 1`` inputs
    become that state."""
    dim = x.size(1)
    out = torch.empty_like(x)
    for s, d in hl.tile([slots.size(0), dim], block_size=[1, None]):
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
                    col = torch.where(init, state[slot, d, j].to(torch.float32), 0.0)
                    hit = ((at - start) == (j - (width - 1)))[:, None]
                    before = torch.where(hit, col[None, :], before)
                acc = acc + weight[d, k].to(torch.float32)[None, :] * (xv + before)
            if silu:
                acc = acc * torch.sigmoid(acc)
            out[t, d] = acc.to(out.dtype)
        # In order of j: column j reads old columns from j + 1 on.
        for j in hl.static_range(width - 1):
            state[slot, d, j] = _final_state(x, state, d, slot, start, end, init, j, width)
    return out


def _conv_fwd_tiles(dim: int) -> tuple[int, int]:
    """32 channels by 32 tokens: a sequence's channels make dim / 32 tiles to
    run in parallel, and a tile's f32 accumulator is 4 KiB."""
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
    """``q, k [batch, qk_heads, K]``; ``v [batch, v_heads, V]``; ``a, b
    [batch, v_heads]``; ``state [slots, v_heads, K, V]``; value head ``h``
    uses query/key head ``h // group``. Row ``r``'s state is ``state[idx[r]]``.
    """
    batch, heads, vdim = v.shape
    kdim = q.size(2)
    out = torch.empty_like(v)
    for r, h, c in hl.tile([batch, heads, vdim], block_size=[1, 1, None]):
        x = a[r, h].to(torch.float32) + dt_bias[h].to(torch.float32)[None, :]
        softplus = torch.where(x > threshold, x, torch.log1p(torch.exp(x)))
        decay = torch.exp(-torch.exp(A_log[h].to(torch.float32))[None, :] * softplus)
        beta = torch.sigmoid(b[r, h].to(torch.float32))
        head = h.begin // group
        qv = q[r, head, :].to(torch.float32)
        kv = k[r, head, :].to(torch.float32)
        if l2norm:
            qv = qv * torch.rsqrt(torch.sum(qv * qv, dim=-1, keepdim=True) + 1e-5)
            kv = kv * torch.rsqrt(torch.sum(kv * kv, dim=-1, keepdim=True) + 1e-5)
        qv = qv * (kdim**-0.5)
        s = state[idx[r], h, :, c].to(torch.float32) * decay[:, :, None, None]
        memory = torch.sum(s * kv[:, None, :, None], dim=2)
        delta = (v[r, h, c].to(torch.float32) - memory) * beta[:, :, None]
        s = s + kv[:, None, :, None] * delta[:, :, None, :]
        out[r, h, c] = torch.sum(s * qv[:, None, :, None], dim=2).to(out.dtype)
        state[idx[r], h, :, c] = s.to(state.dtype)
    return out


def _gdn_tiles(vdim: int) -> tuple[int, int, int]:
    """One (row, value head) a tile, all of V: a state of K x V f32 (at most
    64 x 128 = 32 KiB) stays in L1 between its three passes."""
    return (1, 1, _next_power_of_2(vdim))


# --- calls ------------------------------------------------------------------------------------


class _Prepared:
    """Native prepared calls per key (shapes, strides, dtypes, flags): the
    per-call host work of a kernel call costs as much as these small ops.
    A prepared call checks its tensors and falls back to the kernel's general
    path for anything else; a lock per call keeps two threads apart."""

    def __init__(self) -> None:
        self._calls: dict[tuple, tuple[threading.Lock, Callable[..., object]]] = {}
        self._lock = threading.Lock()

    def __call__(
        self, kernel: helion.Kernel, key: tuple, args: tuple, bound: tuple
    ) -> object:
        entry = self._calls.get(key)
        if entry is not None:
            lock, call = entry
            with lock:
                return call(*args)
        with self._lock:
            result = kernel(*args, *bound)  # compiles; records the native plan
            everything = (*args, *bound)
            call = helion_mlir_backend.prepared_call(
                kernel.bind(everything),
                everything,
                range(len(args)),
                lambda *v: kernel(*v, *bound),
            )
            self._calls[key] = (
                threading.Lock(),
                call or (lambda *v: kernel(*v, *bound)),
            )
        return result


_PREPARED = _Prepared()


def _meta(*tensors: Tensor) -> tuple:
    return tuple((t.dtype, tuple(t.shape), t.stride()) for t in tensors)


def _check(cond: bool, op: str, what: str) -> None:
    if not cond:
        raise ValueError(f"{op}: {what}")


def _check_conv_args(op: str, x: Tensor, state: Tensor, weight: Tensor, bias, idx) -> None:
    batch, dim = x.shape
    width = weight.size(-1)
    _check(weight.shape == (dim, width) and width >= 2, op, "weight must be [dim, width >= 2]")
    _check(x.dtype == weight.dtype == state.dtype, op, "x, weight and state must share a dtype")
    _check(
        state.dim() == 3 and state.size(1) == dim and state.size(2) == width - 1,
        op,
        "state must be [slots, dim, width - 1]",
    )
    _check(bias is None or bias.shape == (dim,), op, "bias must be [dim]")
    _check(
        idx is not None and idx.shape == (batch,) and idx.dtype == torch.int32,
        op,
        "conv_state_indices must be int32 [batch]",
    )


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
    op = "causal_conv1d_update"
    _check(x.dim() == 2, op, "only 2D x (one token a row) is supported")
    _check_conv_args(op, x, conv_states, weight, bias, conv_state_indices)
    return _conv_update(x, conv_states, weight, bias, silu_activation, conv_state_indices, -1)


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
    _check(activation in (None, "silu", "swish"), op, f"activation {activation!r}")
    squeeze = x.dim() == 3
    _check(x.dim() == 2 or (squeeze and x.size(2) == 1), op, "x must be [batch, dim(, 1)]")
    x2 = x[..., 0] if squeeze else x
    if conv_state_indices is None:
        conv_state_indices = _arange(x2.size(0))
    _check_conv_args(op, x2, conv_state, weight, bias, conv_state_indices)
    out = _conv_update(
        x2, conv_state, weight, bias, activation is not None, conv_state_indices, pad_slot_id
    )
    return out.unsqueeze(-1) if squeeze else out


_ARANGE: dict[int, Tensor] = {}


def _arange(n: int) -> Tensor:
    if n not in _ARANGE:
        _ARANGE[n] = torch.arange(n, dtype=torch.int32)
    return _ARANGE[n].clone()


def _conv_update(x, state, weight, bias, silu, idx, pad) -> Tensor:
    batch, dim = x.shape
    width = weight.size(1)
    has_bias = bias is not None
    if not has_bias:
        bias = weight[:, 0]  # not read
    flags = (width, has_bias, bool(silu), int(pad))
    key = ("conv_update", *_meta(x, state, weight, bias, idx), flags)
    kernel = _conv_update_kernel(_conv_update_tiles(batch, dim))
    return _PREPARED(kernel, key, (x, state, weight, bias, idx), flags)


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
    _check(x.dim() == 2 and x.stride(0) == 1 and x.stride(1) == x.size(0), op,
           "x must be the transposed view of a contiguous [tokens, dim]")
    rows = x.t()
    seqs = cache_indices.size(0)
    _check_conv_args(op, rows[:1].expand(seqs, -1), conv_states, weight, bias, cache_indices)
    _check(query_start_loc.shape == (seqs + 1,) and query_start_loc.dtype == torch.int32,
           op, "query_start_loc must be int32 [batch + 1]")
    _check(has_initial_state.shape == (seqs,) and has_initial_state.dtype == torch.bool,
           op, "has_initial_state must be bool [batch]")
    _check(rows.size(0) > 0, op, "no tokens")
    dim = rows.size(1)
    width = weight.size(1)
    has_bias = bias is not None
    if not has_bias:
        bias = weight[:, 0]  # not read
    flags = (width, has_bias, bool(silu_activation))
    args = (rows, weight, bias, conv_states, query_start_loc, cache_indices, has_initial_state)
    key = ("conv_fwd", *_meta(*args), flags)
    out = _PREPARED(_conv_fwd_kernel(_conv_fwd_tiles(dim)), key, args, flags)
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
    _check(q.dim() == 4 and q.size(0) == 1, op, "q must be [1, batch, heads, K]: one token a row")
    _, batch, qk_heads, kdim = q.shape
    _, _, heads, vdim = v.shape
    _check(k.shape == q.shape and v.shape[:2] == q.shape[:2], op, "q, k, v shapes")
    _check(heads % qk_heads == 0, op, "value heads must be a multiple of query heads")
    _check(a.shape == (batch, heads) and b.shape == (batch, heads), op, "a, b must be [batch, heads]")
    _check(A_log.shape == (heads,) and dt_bias.shape == (heads,), op, "A_log, dt_bias must be [heads]")
    state = initial_state_source
    _check(
        state.dim() == 4 and state.shape[1:] == (heads, kdim, vdim)
        and state.dtype in (torch.float32, torch.bfloat16, torch.float16),
        op,
        "state must be f32, bf16 or f16 [slots, heads, K, V]",
    )
    _check(initial_state_indices.shape == (batch,) and initial_state_indices.dtype == torch.int32,
           op, "initial_state_indices must be int32 [batch]")
    _check(cu_seqlens.shape == (batch + 1,), op, "cu_seqlens must be [batch + 1]")
    flags = (heads // qk_heads, bool(use_qk_l2norm_in_kernel), float(softplus_threshold))
    args = (q[0], k[0], v[0], a, b, A_log, dt_bias, state, initial_state_indices)
    key = ("gdn_decode", *_meta(*args), flags)
    out = _PREPARED(_gdn_decode_kernel(_gdn_tiles(vdim)), key, args, flags)
    return out.unsqueeze(1)

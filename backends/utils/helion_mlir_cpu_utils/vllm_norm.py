"""Helion MLIR CPU kernels with the interfaces of vLLM's RMSNorm IR ops
(``vllm/ir/ops/layernorm.py``): ``rms_norm(x, weight, epsilon, variance_size)``
and ``fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size)``, and of
``GemmaRMSNorm.forward_native`` (weight used as ``1 + w``). On x86, vLLM runs
these as ``forward_native`` under Inductor; these kernels replace that region.

Math in f32 as vLLM's native: the row's mean square in f32, then
``x * rsqrt(ms + eps) * w`` rounded once to the input dtype (vLLM's eager native
rounds the normalized row to the weight's dtype before the multiply when the
weight is bf16; one rounding is closer to fp64). ``fused_add_rms_norm`` returns
the sum ``x + x_residual`` rounded to the input dtype, as vLLM's native, and new
tensors (the IR op's default overload is functional). Inputs: rank >= 1, the
last dim normalized; other shapes and strides go through a contiguous 2-D copy.

Calls: the first call of an (op, dtype, rows, hidden, eps, Gemma) form runs the
Helion kernel and records a native prepared call of it; later calls of that
form take it (x, residual, weight and the outputs are its varying arguments,
checked natively; anything it refuses takes the checked path). One lock per
prepared call; outputs are fresh tensors per call."""

from __future__ import annotations

import threading
from typing import Callable

import helion.language as hl
import helion_mlir_backend
import torch
from torch import Tensor

from .kernels import per_config

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@per_config(backend="mlir")
def _rms_norm_kernel(
    x: Tensor, weight: Tensor, out: Tensor, eps: hl.constexpr, plus_one: hl.constexpr
) -> None:
    rows, hidden = x.shape
    hl.specialize(hidden)
    for tile in hl.tile(rows):
        v = x[tile, :].to(torch.float32)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if plus_one:
            w = w + 1.0
        out[tile, :] = (v * w).to(out.dtype)


@per_config(backend="mlir")
def _add_rms_norm_kernel(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    out: Tensor,
    total: Tensor,
    eps: hl.constexpr,
    plus_one: hl.constexpr,
) -> None:
    rows, hidden = x.shape
    hl.specialize(hidden)
    for tile in hl.tile(rows):
        v = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(total.dtype)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if plus_one:
            w = w + 1.0
        out[tile, :] = (v * w).to(out.dtype)


# Rows per tile: about this many f32 elements (a tile's rows stay in L1).
_TILE_ELEMENTS = 4096
# Up to this many elements in all, one tile: no parallel region, whose start
# and join on 64 threads cost more than such work (k1: 7 x 512 SiLU).
_ONE_TILE_ELEMENTS = 16384


def _rows_per_tile(rows: int, hidden: int) -> int:
    if rows * hidden <= _ONE_TILE_ELEMENTS:
        return 1 << max(0, rows - 1).bit_length()
    per = max(1, _TILE_ELEMENTS // hidden)
    threads = max(1, torch.get_num_threads())
    while per > 1 and (rows + per - 1) // per < threads:
        per //= 2
    return per


class _Entry:
    __slots__ = ("call", "lock")

    def __init__(self, call: Callable[..., object] | None) -> None:
        self.call, self.lock = call, threading.Lock()


_REFUSED = object()
_PREPARED: dict[tuple, _Entry] = {}
_PREPARE_LOCK = threading.Lock()


def _refused(*_: object) -> object:
    return _REFUSED


def _check(x: Tensor, weight: Tensor | None, variance_size: int | None) -> None:
    if variance_size is not None:
        raise NotImplementedError("variance_size is not supported")
    if not isinstance(x, Tensor) or x.device.type != "cpu" or x.dim() < 1:
        raise ValueError("x: a CPU tensor of rank >= 1")
    if x.dtype not in _DTYPES:
        raise TypeError(f"dtype {x.dtype} not supported ({_DTYPES})")
    if weight is not None:
        if weight.dim() != 1 or weight.shape[0] != x.shape[-1]:
            raise ValueError(f"weight shape {tuple(weight.shape)} vs hidden {x.shape[-1]}")
        if weight.dtype not in _DTYPES or weight.device.type != "cpu":
            raise TypeError(f"weight dtype {weight.dtype} not supported")


def _supported(x, weight, variance_size) -> bool:
    try:
        _check(x, weight, variance_size)
    except (NotImplementedError, TypeError, ValueError):
        return False
    return True


def rms_norm_supports_args(x, weight, epsilon, variance_size=None) -> bool:
    """For ``ir.ops.rms_norm.register_impl(supports_args=...)``."""
    return _supported(x, weight, variance_size)


def fused_add_rms_norm_supports_args(
    x, x_residual, weight, epsilon, variance_size=None
) -> bool:
    """For ``ir.ops.fused_add_rms_norm.register_impl(supports_args=...)``."""
    return (
        _supported(x, weight, variance_size)
        and isinstance(x_residual, Tensor)
        and x_residual.shape == x.shape
        and x_residual.dtype == x.dtype
    )


def _plain(t: Tensor) -> bool:
    return t.dim() == 2 and t.is_contiguous()


def _weight(weight: Tensor | None, hidden: int) -> Tensor:
    if weight is None:
        return torch.ones(hidden, dtype=torch.float32)
    return weight if weight.is_contiguous() else weight.contiguous()


def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """vLLM's ``ir.ops.rms_norm`` (same signature, as its registration requires)."""
    return _rms(x, weight, epsilon, variance_size, False)


def _rms(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    if variance_size is None and weight is not None and isinstance(x, Tensor) and x.dim() == 2:
        entry = _PREPARED.get(("rms", x.dtype, x.shape, weight.dtype, epsilon, plus_one))
        if entry is not None and entry.call is not None:
            out = torch.empty_like(x)
            with entry.lock:
                if entry.call(x, weight, out) is not _REFUSED:
                    return out
    return _rms_checked(x, weight, epsilon, variance_size, plus_one)


def _rms_checked(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    _check(x, weight, variance_size)
    shape, hidden = x.shape, x.shape[-1]
    x2 = x.reshape(-1, hidden)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    rows = x2.shape[0]
    out = torch.empty((rows, hidden), dtype=x.dtype)
    if rows == 0 or hidden == 0:
        return out.view(shape)
    w = _weight(weight, hidden)
    kernel = _rms_norm_kernel((_rows_per_tile(rows, hidden),))
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    key = ("rms", x.dtype, x.shape, weight.dtype if weight is not None else None,
           epsilon, plus_one)
    if weight is None or not _plain(x) or key in _PREPARED:
        kernel(x2, w, out, *bound)
    else:
        _prepare(key, kernel, (x2, w, out), bound)
    return out.view(shape)


def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """vLLM's ``ir.ops.fused_add_rms_norm`` (functional overload): returns
    ``(rms_norm(x + x_residual), x + x_residual)`` as new tensors."""
    return _add(x, x_residual, weight, epsilon, variance_size, False)


def _add(x, x_residual, weight, epsilon, variance_size, plus_one):
    if variance_size is None and weight is not None and isinstance(x, Tensor) and x.dim() == 2:
        entry = _PREPARED.get(("add", x.dtype, x.shape, weight.dtype, epsilon, plus_one))
        if entry is not None and entry.call is not None:
            out = torch.empty_like(x)
            total = torch.empty_like(x)
            with entry.lock:
                if entry.call(x, x_residual, weight, out, total) is not _REFUSED:
                    return out, total
    return _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one)


def _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one):
    _check(x, weight, variance_size)
    if (not isinstance(x_residual, Tensor) or x_residual.shape != x.shape
            or x_residual.dtype != x.dtype or x_residual.device.type != "cpu"):
        raise ValueError("x_residual must match x in shape, dtype and device")
    shape, hidden = x.shape, x.shape[-1]
    x2, r2 = x.reshape(-1, hidden), x_residual.reshape(-1, hidden)
    x2 = x2 if x2.is_contiguous() else x2.contiguous()
    r2 = r2 if r2.is_contiguous() else r2.contiguous()
    rows = x2.shape[0]
    out = torch.empty((rows, hidden), dtype=x.dtype)
    total = torch.empty((rows, hidden), dtype=x.dtype)
    if rows == 0 or hidden == 0:
        return out.view(shape), total.view(shape)
    if x2.untyped_storage().data_ptr() == r2.untyped_storage().data_ptr():
        r2 = r2.clone()  # the same memory twice: a plan for distinct tensors only
    w = _weight(weight, hidden)
    kernel = _add_rms_norm_kernel((_rows_per_tile(rows, hidden),))
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    key = ("add", x.dtype, x.shape, weight.dtype if weight is not None else None,
           epsilon, plus_one)
    if weight is None or not (_plain(x) and _plain(x_residual)) or key in _PREPARED:
        kernel(x2, r2, w, out, total, *bound)
    else:
        _prepare(key, kernel, (x2, r2, w, out, total), bound)
    return out.view(shape), total.view(shape)


def _prepare(key: tuple, kernel, args: tuple, bound: tuple) -> None:
    """Run ``kernel(*args, *bound)`` and keep a native prepared call of it for
    ``key`` (the ``args`` vary per call, the ``bound`` constants stay)."""
    with _PREPARE_LOCK:
        kernel(*args, *bound)
        if key not in _PREPARED:
            everything = (*args, *bound)
            call = helion_mlir_backend.prepared_call(
                kernel.bind(everything), everything, range(len(args)), _refused
            )
            _PREPARED[key] = _Entry(call)


def gemma_rms_norm(x: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """``GemmaRMSNorm.forward_native(x)``: weight is the learned offset w."""
    return _rms(x, weight, epsilon, None, True)


def gemma_fused_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, epsilon: float
) -> tuple[Tensor, Tensor]:
    """``GemmaRMSNorm.forward_native(x, residual)``."""
    return _add(x, residual, weight, epsilon, None, True)

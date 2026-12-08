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
last dim normalized; dtypes bf16, f16 and f32 (the weight in any of them);
other strides go through a dense copy.

Calls (``vllm_prepared``): the first call of an (op, dtype, shape, weight dtype,
eps, Gemma) form with dense tensors records a native prepared call; later
calls of the form take it, with x, residual, weight and the outputs varying,
and anything it refuses takes the checked path. Outputs are fresh tensors per
call, so calls take no lock. A missing weight stands for ones (one kept
tensor per hidden size)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .kernels import omp_threads
from .kernels import per_config
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import constant
from .vllm_prepared import is_dense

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
# and join cost more than such small work.
_ONE_TILE_ELEMENTS = 16384


def _rows_per_tile(rows: int, hidden: int) -> int:
    if rows * hidden <= _ONE_TILE_ELEMENTS:
        return 1 << max(0, rows - 1).bit_length()
    per = max(1, _TILE_ELEMENTS // hidden)
    threads = omp_threads()
    while per > 1 and (rows + per - 1) // per < threads:
        per //= 2
    return per


_CALLS = Prepared()


def _check(x: Tensor, weight: Tensor | None, variance_size: int | None) -> None:
    if variance_size is not None:
        raise NotImplementedError("variance_size is not supported")
    if not isinstance(x, Tensor) or x.device.type != "cpu" or x.dim() < 1:
        raise ArgumentError("x: a CPU tensor of rank >= 1")
    if x.dtype not in _DTYPES:
        raise TypeError(f"dtype {x.dtype} not supported ({_DTYPES})")
    if weight is not None:
        if (
            not isinstance(weight, Tensor)
            or weight.dim() != 1
            or weight.shape[0] != x.shape[-1]
        ):
            raise ArgumentError(
                f"weight shape {tuple(weight.shape)} vs hidden {x.shape[-1]}"
            )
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


def _ones(hidden: int) -> Tensor:
    """The weight a missing one stands for."""
    return constant(
        ("rms_norm_ones", hidden), lambda: torch.ones(hidden, dtype=torch.float32)
    )


def _weight(weight: Tensor | None, hidden: int) -> Tensor:
    return _ones(hidden) if weight is None else as_dense(weight)


def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """vLLM's ``ir.ops.rms_norm`` (same signature, as its registration requires)."""
    return _rms(x, weight, epsilon, variance_size, False)


def _rms(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    if variance_size is None and isinstance(x, Tensor) and x.dim():
        no_weight = weight is None
        entry = _CALLS.get(
            (
                "rms",
                x.dtype,
                x.shape,
                None if no_weight else weight.dtype,
                epsilon,
                plus_one,
            )
        )
        if entry is not None:
            out = torch.empty_like(x)
            w = _ones(x.shape[-1]) if no_weight else weight
            if entry.call(x, w, out) is not REFUSED:
                return out
    return _rms_checked(x, weight, epsilon, variance_size, plus_one)


def _rms_checked(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    _check(x, weight, variance_size)
    shape, hidden = x.shape, x.shape[-1]
    out = torch.empty(shape, dtype=x.dtype)
    if out.numel() == 0:
        return out
    x2 = as_dense(x).view(-1, hidden)
    rows = x2.shape[0]
    w = _weight(weight, hidden)
    kernel = _rms_norm_kernel((_rows_per_tile(rows, hidden),))
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    key = (
        "rms",
        x.dtype,
        shape,
        weight.dtype if weight is not None else None,
        epsilon,
        plus_one,
    )
    # Planned only from dense caller tensors: later calls pass them as they
    # are, standing for the kernel's 2-D views.
    plannable = is_dense(x) and (weight is None or is_dense(weight))
    # Rank > 2: the caller's tensors stand for the kernel's 2-D views.
    views = None if x.dim() == 2 else [tuple(shape), None, tuple(shape)]
    _CALLS.run(
        key,
        kernel,
        (x2, w, out.view(rows, hidden)),
        bound,
        plannable=plannable,
        views=views,
    )
    return out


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
    if variance_size is None and isinstance(x, Tensor) and x.dim():
        no_weight = weight is None
        entry = _CALLS.get(
            (
                "add",
                x.dtype,
                x.shape,
                None if no_weight else weight.dtype,
                epsilon,
                plus_one,
            )
        )
        if entry is not None:
            out = torch.empty_like(x)
            total = torch.empty_like(x)
            w = _ones(x.shape[-1]) if no_weight else weight
            if entry.call(x, x_residual, w, out, total) is not REFUSED:
                return out, total
    return _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one)


def _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one):
    _check(x, weight, variance_size)
    if (
        not isinstance(x_residual, Tensor)
        or x_residual.shape != x.shape
        or x_residual.dtype != x.dtype
        or x_residual.device.type != "cpu"
    ):
        raise ArgumentError("x_residual must match x in shape, dtype and device")
    shape, hidden = x.shape, x.shape[-1]
    out = torch.empty(shape, dtype=x.dtype)
    total = torch.empty(shape, dtype=x.dtype)
    if out.numel() == 0:
        return out, total
    x2 = as_dense(x).view(-1, hidden)
    r2 = as_dense(x_residual).view(-1, hidden)
    if x2.untyped_storage().data_ptr() == r2.untyped_storage().data_ptr():
        r2 = r2.clone()  # the same memory twice: plan for distinct tensors only
    rows = x2.shape[0]
    w = _weight(weight, hidden)
    kernel = _add_rms_norm_kernel((_rows_per_tile(rows, hidden),))
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    key = (
        "add",
        x.dtype,
        shape,
        weight.dtype if weight is not None else None,
        epsilon,
        plus_one,
    )
    plannable = (
        is_dense(x)
        and is_dense(x_residual)
        and (weight is None or is_dense(weight))
        and x.untyped_storage().data_ptr() != x_residual.untyped_storage().data_ptr()
    )
    view = tuple(shape)
    views = None if x.dim() == 2 else [view, view, None, view, view]
    _CALLS.run(
        key,
        kernel,
        (x2, r2, w, out.view(rows, hidden), total.view(rows, hidden)),
        bound,
        plannable=plannable,
        views=views,
    )
    return out, total


def gemma_rms_norm(x: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """``GemmaRMSNorm.forward_native(x)``: weight is the learned offset w."""
    return _rms(x, weight, epsilon, None, True)


def gemma_fused_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, epsilon: float
) -> tuple[Tensor, Tensor]:
    """``GemmaRMSNorm.forward_native(x, residual)``."""
    return _add(x, residual, weight, epsilon, None, True)

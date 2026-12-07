"""Helion MLIR CPU kernels with the interfaces of vLLM's RMSNorm IR ops
(``vllm/ir/ops/layernorm.py``): ``rms_norm(x, weight, epsilon, variance_size)``
and ``fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size)``, and of
``GemmaRMSNorm.forward_native`` (weight used as ``1 + w``). On x86, vLLM runs
these as ``forward_native`` under Inductor; these kernels replace that region.

Math in f32 as vLLM's native: the row's mean square in f32, then
``x * rsqrt(ms + eps) * w`` rounded once to the input dtype (vLLM's native rounds
the normalized row to the weight's dtype before the multiply when the weight is
bf16; one rounding is closer to fp64). ``fused_add_rms_norm`` returns the sum
``x + x_residual`` rounded to the input dtype, as vLLM's native, and new tensors
(the IR op's default overload is functional). Inputs: 2-D or more, last dim
contiguous rows; leading dims are flattened (a copy if they are not)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import per_config

_DTYPES = (torch.bfloat16, torch.float32)


@per_config(backend="mlir")
def _rms_norm_kernel(
    x: Tensor, weight: Tensor, eps: hl.constexpr, plus_one: hl.constexpr
) -> Tensor:
    rows, hidden = x.shape
    hl.specialize(hidden)
    out = output_pool.empty_like(x)
    for tile in hl.tile(rows):
        v = x[tile, :].to(torch.float32)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if plus_one:
            w = w + 1.0
        out[tile, :] = (v * w).to(x.dtype)
    return out


@per_config(backend="mlir")
def _add_rms_norm_kernel(
    x: Tensor, residual: Tensor, weight: Tensor, eps: hl.constexpr, plus_one: hl.constexpr
) -> tuple[Tensor, Tensor]:
    rows, hidden = x.shape
    hl.specialize(hidden)
    out = output_pool.empty_like(x)
    total = output_pool.empty_like(x)
    for tile in hl.tile(rows):
        v = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(x.dtype)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if plus_one:
            w = w + 1.0
        out[tile, :] = (v * w).to(x.dtype)
    return out, total


def _rows_per_tile(rows: int, hidden: int) -> int:
    """About 4096 f32 elements per tile (a tile's rows stay in L1), and at least
    one tile per thread when rows allow (few rows: one row per tile)."""
    per = max(1, 4096 // hidden)
    threads = max(1, torch.get_num_threads())
    while per > 1 and (rows + per - 1) // per < threads:
        per //= 2
    return per


def _check(x: Tensor, weight: Tensor | None, variance_size: int | None) -> None:
    if variance_size is not None:
        raise NotImplementedError("variance_size is not supported")
    if x.dtype not in _DTYPES:
        raise TypeError(f"dtype {x.dtype} not supported ({_DTYPES})")
    if x.dim() < 1 or x.device.type != "cpu":
        raise ValueError("x: a CPU tensor of rank >= 1")
    if weight is not None and (weight.dim() != 1 or weight.shape[0] != x.shape[-1]):
        raise ValueError(f"weight shape {tuple(weight.shape)} vs hidden {x.shape[-1]}")


def _supported(x, weight, variance_size) -> bool:
    try:
        _check(x, weight, variance_size)
    except (NotImplementedError, TypeError, ValueError):
        return False
    return weight is None or weight.dtype in _DTYPES


def rms_norm_supports_args(x, weight, epsilon, variance_size=None) -> bool:
    """For ``ir.ops.rms_norm.register_impl(supports_args=...)``."""
    return _supported(x, weight, variance_size)


def fused_add_rms_norm_supports_args(
    x, x_residual, weight, epsilon, variance_size=None
) -> bool:
    """For ``ir.ops.fused_add_rms_norm.register_impl(supports_args=...)``."""
    return (
        _supported(x, weight, variance_size)
        and x_residual.shape == x.shape
        and x_residual.dtype == x.dtype
    )


def _rows(x: Tensor) -> Tensor:
    return x.reshape(-1, x.shape[-1]).contiguous()


def _weight(weight: Tensor | None, x: Tensor) -> Tensor:
    if weight is None:
        return torch.ones(x.shape[-1], dtype=torch.float32)
    return weight.contiguous()


def rms_norm(
    x: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
    *,
    plus_one: bool = False,
) -> Tensor:
    """vLLM's ``ir.ops.rms_norm``; ``plus_one`` uses ``1 + weight`` (Gemma)."""
    _check(x, weight, variance_size)
    shape = x.shape
    x2 = _rows(x)
    if x2.shape[0] == 0:
        return torch.empty(shape, dtype=x.dtype)
    w = _weight(weight, x)
    k = _rms_norm_kernel((_rows_per_tile(x2.shape[0], x2.shape[1]),))
    out = k(x2, w, hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    return out.reshape(shape)


def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
    *,
    plus_one: bool = False,
) -> tuple[Tensor, Tensor]:
    """vLLM's ``ir.ops.fused_add_rms_norm`` (functional overload): returns
    ``(rms_norm(x + x_residual), x + x_residual)`` as new tensors."""
    _check(x, weight, variance_size)
    if x_residual.shape != x.shape or x_residual.dtype != x.dtype:
        raise ValueError("x_residual must match x in shape and dtype")
    shape = x.shape
    x2, r2 = _rows(x), _rows(x_residual)
    if x2.shape[0] == 0:
        return torch.empty(shape, dtype=x.dtype), torch.empty(shape, dtype=x.dtype)
    w = _weight(weight, x)
    k = _add_rms_norm_kernel((_rows_per_tile(x2.shape[0], x2.shape[1]),))
    out, total = k(x2, r2, w, hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    return out.reshape(shape), total.reshape(shape)


def gemma_rms_norm(x: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """``GemmaRMSNorm.forward_native(x)``: weight is the learned offset w."""
    return rms_norm(x, weight, epsilon, plus_one=True)


def gemma_fused_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, epsilon: float
) -> tuple[Tensor, Tensor]:
    """``GemmaRMSNorm.forward_native(x, residual)``."""
    return fused_add_rms_norm(x, residual, weight, epsilon, plus_one=True)

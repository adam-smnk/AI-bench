"""Elementwise Helion MLIR CPU kernels (ReLU, LeakyReLU, scalar multiply, gated
activations)."""

from __future__ import annotations

from typing import Callable

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
from helion_mlir_backend import output_pool
import torch
from torch import Tensor


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8, 1024]))
def _relu_kernel(x: Tensor) -> Tensor:
    out = output_pool.empty_like(x)
    for tile in hl.tile(x.shape):
        out[tile] = torch.relu(x[tile])
    return out


# `negative_slope`/`s` use hl.constexpr so the MLIR backend sees a compile-time
# constant instead of a dynamic SymFloat (which it can't lower).
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8, 1024]))
def _leaky_relu_kernel(x: Tensor, negative_slope: hl.constexpr) -> Tensor:
    out = output_pool.empty_like(x)
    for tile in hl.tile(x.shape):
        out[tile] = torch.nn.functional.leaky_relu(
            x[tile], negative_slope=negative_slope
        )
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[8, 1024]))
def _scalar_mul_kernel(a: Tensor, s: hl.constexpr) -> Tensor:
    out = output_pool.empty_like(a)
    for tile in hl.tile(a.shape):
        out[tile] = a[tile] * s
    return out


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[1, 512]))
def _gated_activation_kernel(
    halves: Tensor, activation: Callable[[Tensor], Tensor]
) -> Tensor:
    rows, _, cols = halves.shape
    out = output_pool.empty([rows, cols], dtype=halves.dtype, device=halves.device)
    for r, c in hl.tile([rows, cols]):
        gate = halves[r, 0, c].to(torch.float32)
        out[r, c] = (activation(gate) * halves[r, 1, c].to(torch.float32)).to(out.dtype)
    return out


def relu(x: Tensor) -> Tensor:
    """Elementwise ``max(x, 0)``."""
    return _relu_kernel(x)


def leaky_relu(x: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Elementwise LeakyReLU: ``max(x, x * negative_slope)``."""
    return _leaky_relu_kernel(x, hl.constexpr(negative_slope))


def scalar_mul(a: Tensor, s: float | Tensor) -> Tensor:
    """Elementwise ``a * s``."""
    if isinstance(s, Tensor):
        s = float(s)
    return _scalar_mul_kernel(a, hl.constexpr(s))


def gated_activation(x: Tensor, activation: Callable[[Tensor], Tensor]) -> Tensor:
    """``activation(x[:, :d]) * x[:, d:]`` of ``[rows, 2 * d]``, in f32."""
    return _gated_activation_kernel(x.unflatten(-1, (2, -1)), activation)

"""What the helpers share: kernels of one body that differ by tile config, the
number of threads, and the first maximum of a row (inside kernels)."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING

import helion
import torch

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

INT32_MAX = 2**31 - 1


def per_config(
    **kernel_args: object,
) -> Callable[[Callable[..., object]], Callable[[tuple[int, ...]], helion.Kernel]]:
    """A kernel per tile config: ``@per_config(backend="mlir")`` on a kernel body
    makes its name take a hashable ``block_sizes`` and return that config's
    kernel. The raw body stays reachable as ``.body``."""

    def wrap(body: Callable[..., object]) -> Callable[[tuple[int, ...]], helion.Kernel]:
        @functools.cache
        def for_config(block_sizes: tuple[int, ...]) -> helion.Kernel:
            return helion.kernel(
                body, config=helion.Config(block_sizes=list(block_sizes)), **kernel_args
            )

        for_config.body = body
        return for_config

    return wrap


def omp_threads() -> int:
    """The thread count OpenMP uses at the outermost level: the first entry of
    ``OMP_NUM_THREADS`` (a list such as ``64,8`` sets nested levels), else
    the CPU count."""
    value = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    return int(value) if value.isdigit() and int(value) > 0 else os.cpu_count() or 1


@functools.cache
def l2_bytes() -> int:
    """The bytes of one core's L2 cache; 2 MiB if the system doesn't say."""
    try:
        size = os.sysconf("SC_LEVEL2_CACHE_SIZE")
    except (ValueError, OSError):
        size = 0
    return size if size > 0 else 2 << 20


def first_max(
    x: Tensor,
    ids: Tensor,
    *,
    mask: Tensor | None = None,
    nan_wins: bool = True,
    sentinel: int = INT32_MAX,
) -> tuple[Tensor, Tensor]:
    """The maximum of ``x`` along its last dim and the smallest of ``ids``
    that holds it (ties go to the lowest id), for use inside kernels. With
    ``nan_wins``, a NaN counts as the maximum, as in torch.argmax (the
    maximum is then NaN). Only elements where ``mask`` is true count; where
    none does, the maximum is -inf and the id ``sentinel``. Without
    ``nan_wins`` a NaN maximum matches no element: the id is ``sentinel``."""
    if mask is not None:
        x = torch.where(mask, x, float("-inf"))
    top = torch.amax(x, dim=-1, keepdim=True)
    hit = x == top
    if nan_wins:
        hit = hit | (x != x)
    if mask is not None:
        hit = hit & mask
    return top.squeeze(-1), torch.amin(torch.where(hit, ids, sentinel), dim=-1)


def below(x: Tensor, ids: Tensor, value: Tensor, index: Tensor) -> Tensor:
    """Where ``(x, ids)`` comes after ``(value, index)`` in the order of
    ``first_max`` (larger values first, then lower ids): the mask of the
    "next best" step, ``first_max(x, ids, mask=below(...))`` (x without
    NaNs)."""
    return (x < value) | ((x == value) & (ids > index))

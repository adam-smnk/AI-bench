"""What the helpers share: kernels of one body that differ by tile config, and the
number of threads."""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING

import helion

if TYPE_CHECKING:
    from collections.abc import Callable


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

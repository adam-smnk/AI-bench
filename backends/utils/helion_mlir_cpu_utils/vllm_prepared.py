"""Prepared native calls for the vLLM layer wrappers (``vllm_norm``,
``vllm_rope``, ``vllm_embed``).

A wrapper's first call of a form runs its Helion kernel and records a native
``prepared_call`` of it; later calls of the form take that call, which checks
every varying tensor natively (dtype, sizes, strides) and refuses anything that
doesn't match, and the wrapper then takes its checked path. Only dense tensors
are planned: the native check compares strides exactly, so a plan recorded
from a tensor that torch calls contiguous but whose size-1 dims carry other
strides would refuse every later dense call."""

from __future__ import annotations

import threading
from typing import Callable, Sequence

import helion_mlir_backend
import torch
from torch import Tensor


def dense_strides(sizes: Sequence[int]) -> tuple[int, ...]:
    strides, step = [], 1
    for n in reversed(sizes):
        strides.append(step)
        step *= max(int(n), 1)
    return tuple(reversed(strides))


def is_dense(t: Tensor) -> bool:
    """Row-major with the dense strides, size-1 dims included."""
    return tuple(t.stride()) == dense_strides(t.shape)


def as_dense(t: Tensor) -> Tensor:
    """``t``, or a dense copy of it."""
    if is_dense(t):
        return t
    return torch.empty(t.shape, dtype=t.dtype, device=t.device).copy_(t)


class Entry:
    """A prepared native call of one form, with its lock and the constant
    tensors the wrapper passes in place of optional arguments."""

    __slots__ = ("call", "lock", "consts")

    def __init__(self, call: Callable[..., object] | None, consts: tuple = ()) -> None:
        self.call, self.lock, self.consts = call, threading.Lock(), consts


REFUSED = object()


def refused(*_: object) -> object:
    return REFUSED


class Registry:
    """Prepared calls by form. ``prepare`` runs the kernel once more under a
    lock only for a form not yet recorded; other calls run unlocked."""

    def __init__(self) -> None:
        self.entries: dict[tuple, Entry] = {}
        self._lock = threading.Lock()

    def get(self, key: tuple) -> Entry | None:
        return self.entries.get(key)

    def run(self, key: tuple, kernel, args: tuple, bound: tuple, *, plannable: bool,
            views: list | None = None, consts: tuple = ()) -> None:
        """``kernel(*args, *bound)``; if ``plannable`` and ``key`` is new, also
        record a prepared call whose varying arguments are ``args``."""
        if not plannable or key in self.entries:
            kernel(*args, *bound)
            return
        with self._lock:
            kernel(*args, *bound)
            if key not in self.entries:
                everything = (*args, *bound)
                call = helion_mlir_backend.prepared_call(
                    kernel.bind(everything), everything, range(len(args)), refused,
                    views=views,
                )
                self.entries[key] = Entry(call, consts)


def check_index_range(name: str, idx: Tensor, bound: int) -> None:
    """Raise IndexError unless every element of ``idx`` is in ``[0, bound)``,
    as vLLM's paths (eager and Inductor) raise for out-of-range indices."""
    if idx.numel() == 0:
        return
    lo, hi = torch.aminmax(idx)
    if int(lo) < 0 or int(hi) >= bound:
        raise IndexError(f"{name} out of range [0, {bound}): min {int(lo)}, max {int(hi)}")

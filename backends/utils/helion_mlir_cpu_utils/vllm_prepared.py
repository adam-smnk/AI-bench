"""Prepared native calls of Helion kernels, and the checks the vLLM CPU ops
share.

A wrapper's first call of a form (op, dtypes, the fixed sizes) compiles its
kernel and records a native ``prepared_call`` of it in an ``Entry``; later
calls of the form take ``entry.call``, which checks every varying tensor
natively (dtype, sizes, strides, overlap) and returns ``REFUSED`` for
anything that doesn't match. The wrapper then takes its checked path, which
validates the arguments in Python and runs the kernel. The per-call host
work of a plain kernel call costs as much as a small op itself, hence the
native call.

    _PREPARED = Prepared()

    def op(x):
        entry = _PREPARED.get(("op", x.dtype, x.shape[1]))
        if entry is not None:                      # the fast path
            out = entry.call(x)
            if out is not REFUSED:
                return out
        require(x.dim() == 2, "op", "x must be [rows, cols]")   # checked path
        prime = (torch.zeros(PRIME_ROWS, x.shape[1], dtype=x.dtype),)
        entry = _PREPARED.prepare(("op", x.dtype, x.shape[1]), _kernel, prime)
        return entry.run(x.contiguous())

- ``Prepared(max_entries=None)``: entries by key; with ``max_entries``, the
  least recently used ones beyond it are dropped (for entries that hold
  large buffers).
- ``Prepared.prepare(key, kernel, prime, bound=(), ...)``: the entry of
  ``key``, made on first use by running ``kernel(*prime, *bound)`` once
  (compiling it and recording its native plan). ``prime`` are the varying
  arguments: tensors of their own (``PRIME_ROWS`` rows for a runtime row
  count: a first call of one row could fix that size in the compile), or
  the caller's. ``bound`` stay fixed in the native call. ``views`` and
  ``result_shape`` go to ``prepared_call``. ``make(rows)`` gives the entry
  per-row buffers (``Entry.rows``); ``shared=True`` marks bound buffers that
  calls write. Both give the entry a ``lock``.
- ``Prepared.run(key, kernel, args, bound=(), *, plannable=True, ...)``:
  ``kernel(*args, *bound)``, its result returned; the first such call of a
  plannable new key also records the entry, with ``args`` as the prime.
- ``Entry.call(*varying)``: the native call, or ``REFUSED`` (also when the
  kernel has no native run). ``Entry.run(*varying)``: the call, else the
  kernel. ``Entry.call_rows(n, *varying, run=False, then=None)``: under the
  lock, with the per-row buffers' first ``n`` rows appended; ``REFUSED``
  for ``n == 0`` (the empty result is the checked path's), the kernel on a
  refusal with ``run``, and ``then(result, buffers)`` applied under the lock
  (to read the buffers before another call reuses them). ``Entry.consts``:
  constants the wrapper passes for optional arguments.
- ``constant(key, factory)``: a value made once and kept, e.g. a stand-in
  tensor for a missing optional argument; made outside inference mode, so
  that calls in and out of it can pass it.
- ``require(cond, op, message)`` raises ``ArgumentError``, a ValueError and
  a RuntimeError (vLLM's ``TORCH_CHECK`` raises the latter).
  ``check_index_range`` raises ``IndexRangeError``, also an IndexError.
  ``raise_flagged(flags, op, what)`` raises it for a kernel's per-row flags
  of indices it skipped as out of range; ``RowFlags().get(n)`` keeps such
  flags per thread (tensor and numpy views of one buffer).
- ``is_dense`` / ``as_dense``: row-major with the dense strides, size-1 dims
  included (the native check compares strides exactly: a plan recorded from
  a tensor that torch calls contiguous but whose size-1 dims carry other
  strides would refuse every later dense call).

Locks: a native call copies its descriptors per call and runs without the
GIL, so calls on fresh or caller-owned outputs need no lock; only entries
whose buffers are shared between calls have one.
"""

from __future__ import annotations

from collections import OrderedDict
import threading
from typing import Callable
from typing import Hashable
from typing import NamedTuple
from typing import Sequence

import helion_mlir_backend
import numpy as np
import torch
from torch import Tensor

# A prepared call's answer when it refuses its arguments.
REFUSED = object()

# Rows of the tensors that prime a kernel with a runtime row count.
PRIME_ROWS = 2


def refused(*_: object) -> object:
    return REFUSED


class ArgumentError(ValueError, RuntimeError):
    """A refused argument: a ValueError, and a RuntimeError as vLLM's checks
    (``TORCH_CHECK``) raise, so callers catching either see it."""


class IndexRangeError(ArgumentError, IndexError):
    """An index outside its range; also an IndexError, as vLLM's paths
    (eager and Inductor) raise for out-of-range indices."""


def require(cond: object, op: str, message: str) -> None:
    """Raise ``ArgumentError("op: message")`` unless ``cond``."""
    if not cond:
        raise ArgumentError(f"{op}: {message}")


_UNSIGNED = {np.dtype(f"i{n}"): np.dtype(f"u{n}") for n in (1, 2, 4, 8)}


def check_index_range(
    name: str, idx: Tensor | np.ndarray, bound: int, op: str = "", low: int = 0
) -> None:
    """Raise IndexRangeError unless every element of the integer tensor (or
    numpy array) ``idx`` is in ``[low, bound)``. One reduction in numpy (less
    per call than torch's): as unsigned, ``idx - low`` puts every value
    below ``low`` above every bound."""
    values = idx.numpy() if isinstance(idx, Tensor) else idx
    if values.size == 0:
        return
    shifted = values if low == 0 else values - low
    unsigned = _UNSIGNED.get(shifted.dtype)
    if unsigned is not None:
        shifted = shifted.view(unsigned)
    if int(shifted.max()) < bound - low:
        return
    lo, hi = int(values.min()), int(values.max())
    where = f"{op}: " if op else ""
    raise IndexRangeError(
        f"{where}{name} out of range [{low}, {bound}): min {lo}, max {hi}"
    )


def raise_flagged(flags: Tensor | np.ndarray, op: str, what: str) -> None:
    """Raise IndexRangeError naming the rows whose flag is nonzero: for
    kernels that skip an out-of-range index and record it in a flag per
    grid row (``flags[row]``, written by every row, so the grid stays
    parallel). One read of the flags per call."""
    values = flags.numpy() if isinstance(flags, Tensor) else flags
    if values.any():
        rows = values.nonzero()[0][:8].tolist()
        raise IndexRangeError(f"{op}: {what} out of range in rows {rows}")


class RowFlags:
    """Per-thread int32 flag rows for such kernels, kept between calls:
    ``get(n)`` gives the first ``n`` as a tensor (for the kernel, which
    writes every one) and as a numpy array (for ``raise_flagged``)."""

    def __init__(self) -> None:
        self._local = threading.local()

    def get(self, n: int) -> tuple[Tensor, np.ndarray]:
        local = self._local
        views = getattr(local, "views", None)
        if views is None:
            views = local.views = {}
        pair = views.get(n)
        if pair is None:
            buf = getattr(local, "buf", None)
            if buf is None or buf.shape[0] < n:
                with torch.inference_mode(False):  # written in and out of it
                    buf = local.buf = torch.zeros(
                        _next_power_of_2(n), dtype=torch.int32
                    )
                views.clear()
            if len(views) >= 256:
                views.clear()
            pair = views[n] = (buf[:n], buf.numpy()[:n])
        return pair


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


def _next_power_of_2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


class Entry:
    """A prepared native call of one form (see the module docstring)."""

    __slots__ = (
        "call",
        "kernel",
        "bound",
        "consts",
        "lock",
        "make",
        "buffers",
        "capacity",
        "views",
    )

    def __init__(
        self,
        call: Callable[..., object] | None,
        kernel: Callable[..., object],
        bound: tuple = (),
        consts: tuple = (),
        make: Callable[[int], tuple[Tensor, ...]] | None = None,
        shared: bool = False,
    ) -> None:
        self.call = refused if call is None else call
        self.kernel, self.bound, self.consts, self.make = kernel, bound, consts, make
        self.lock = threading.Lock() if shared or make is not None else None
        self.buffers: tuple[Tensor, ...] = ()
        self.capacity = 0
        # Views per row count (a batch's sizes repeat; slicing costs per call).
        self.views: dict[int, tuple[Tensor, ...]] = {}

    @property
    def native(self) -> bool:
        """Whether calls run natively (else ``call`` refuses everything)."""
        return self.call is not refused

    def run(self, *args: object) -> object:
        """``call(*args)``, else ``kernel(*args, *bound)``."""
        out = self.call(*args)
        return self.kernel(*args, *self.bound) if out is REFUSED else out

    def rows(self, n: int) -> tuple[Tensor, ...]:
        """The per-row buffers' first ``n`` rows, grown to the next power of
        2 rows as needed (call under ``lock``)."""
        views = self.views.get(n)
        if views is not None:
            return views
        if n > self.capacity:
            self.capacity = _next_power_of_2(n)
            with torch.inference_mode(False):  # written in and out of it
                self.buffers = self.make(self.capacity)
            self.views.clear()
        if len(self.views) >= 256:
            self.views.clear()
        views = self.views[n] = tuple(b[:n] for b in self.buffers)
        return views

    def call_rows(
        self,
        n: int,
        *args: object,
        run: bool = False,
        then: Callable[[object, tuple[Tensor, ...]], object] | None = None,
    ) -> object:
        """``call(*args, *rows(n))`` under ``lock`` (``kernel`` on a refusal
        with ``run``), then ``then(result, rows(n))`` before the lock is
        released. ``REFUSED`` for no rows, whose result is the caller's."""
        if n == 0:
            return REFUSED
        with self.lock:
            buffers = self.rows(n)
            out = self.call(*args, *buffers)
            if out is REFUSED:
                if not run:
                    return REFUSED
                out = self.kernel(*args, *buffers, *self.bound)
            return out if then is None else then(out, buffers)


class Prepared:
    """Entries by key (see the module docstring). Making an entry runs its
    kernel under one lock; finding one takes no lock."""

    def __init__(self, max_entries: int | None = None) -> None:
        self.max_entries = max_entries
        self.entries: dict[tuple, Entry] = {} if max_entries is None else OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, key: tuple) -> bool:
        return key in self.entries

    def __iter__(self):
        return iter(list(self.entries))

    def items(self):
        return list(self.entries.items())

    def get(self, key: tuple) -> Entry | None:
        entry = self.entries.get(key)
        if entry is not None and self.max_entries is not None:
            try:
                self.entries.move_to_end(key)
            except KeyError:  # dropped by another thread meanwhile
                pass
        return entry

    def prepare(
        self,
        key: tuple,
        kernel: Callable[..., object],
        prime: tuple,
        bound: tuple = (),
        *,
        views: list | None = None,
        result_shape: tuple | None = None,
        make: Callable[[int], tuple[Tensor, ...]] | None = None,
        shared: bool = False,
        consts: tuple = (),
    ) -> Entry:
        entry = self.get(key)
        if entry is None:
            entry = self._add(
                key, kernel, prime, bound, views, result_shape, make, shared, consts
            )[0]
        return entry

    def run(
        self,
        key: tuple,
        kernel: Callable[..., object],
        args: tuple,
        bound: tuple = (),
        *,
        plannable: bool = True,
        views: list | None = None,
        result_shape: tuple | None = None,
        shared: bool = False,
        consts: tuple = (),
    ) -> object:
        if not plannable or key in self.entries:
            return kernel(*args, *bound)
        entry, result = self._add(
            key, kernel, args, bound, views, result_shape, None, shared, consts
        )
        return kernel(*args, *bound) if result is REFUSED else result

    def _add(
        self, key, kernel, prime, bound, views, result_shape, make, shared, consts
    ):
        """The entry of ``key`` and the priming run's result (``REFUSED`` if
        another thread made the entry meanwhile, and nothing ran)."""
        with self._lock:
            entry = self.entries.get(key)
            if entry is not None:
                return entry, REFUSED
            everything = (*prime, *bound)
            result = kernel(*everything)  # compiles; records the native plan
            call = helion_mlir_backend.prepared_call(
                kernel.bind(everything),
                everything,
                range(len(prime)),
                refused,
                views=views,
                result_shape=result_shape,
            )
            entry = self.entries[key] = Entry(call, kernel, bound, consts, make, shared)
            if self.max_entries is not None:
                while len(self.entries) > self.max_entries:
                    self.entries.popitem(last=False)
        return entry, result


_CONSTANTS: dict[tuple, object] = {}
_CONSTANTS_LOCK = threading.Lock()


class Never(NamedTuple):
    """What a form maker gives for calls that never get a :class:`Form` (they
    take another path at these rows, e.g. staged or held inputs): unlike
    None (no form yet, a first call compiles it), asking again won't help."""

    why: str


class Form(NamedTuple):
    """A kernel's prepared call for one row count, for a caller that runs it
    with arguments it binds once (a decoder layer's calls per step):
    ``call(*args)`` with every ``str`` of ``args`` replaced by the tensor the
    caller has under that name (x, the outputs, the step's tensors), each
    tensor of ``args`` passed as it is (weights, constants, the kernel's own
    buffers for these rows). It writes the arguments named in ``results``, or
    returns a new tensor where ``results`` is empty; a refusal returns
    ``REFUSED``, and ``fallback`` with the same arguments then gives the same
    result through the checked path. ``key`` tells a kernel's forms apart
    (the rows and the kernel's prepared call), not the callers that bind
    them (e.g. layers of other weights): a cached sequence of calls is stale
    when a key changes. A teardown frees the buffers forms bind and changes
    the keys of later forms; a caller drops its older forms then, or they keep
    the freed buffers alive."""

    key: Hashable
    call: Callable[..., object]
    args: tuple
    results: tuple[str, ...]
    fallback: Callable[..., object]


def constant(key: tuple, factory: Callable[[], object]) -> object:
    """``factory()``, made once per ``key`` (outside inference mode) and kept."""
    value = _CONSTANTS.get(key, REFUSED)
    if value is REFUSED:
        with _CONSTANTS_LOCK:
            value = _CONSTANTS.get(key, REFUSED)
            if value is REFUSED:
                with torch.inference_mode(False):
                    value = _CONSTANTS[key] = factory()
    return value

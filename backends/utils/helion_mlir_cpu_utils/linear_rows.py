"""``RuntimeRowsLinear``: vLLM's ``onednn_mm`` handle with the token count a
runtime size, so a new batch size compiles nothing.

:class:`~.linear.PrepackedLinear` compiles and prepares one GEMM per row count.
This handle has a few row buckets per weight (:func:`row_buckets`), each one
compile of the prepacked VNNI kernel with its own tile rows and panel width,
called natively for any row count in the bucket (the last row tile partial).
Everything it doesn't take (other dtypes, strided x, no rows) goes to a
``PrepackedLinear`` of the same weight.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import torch

from .linear import PrepackedLinear
from .linear import _pack_weight
from .matmul import _round_up
from .matmul import prepacked_rows_call
from .kernels import omp_threads

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor


def row_buckets(n: int, k: int) -> list[tuple[int, int, int]]:
    """``(max_rows, tile_m, panel)`` per bucket, by increasing ``max_rows``
    (the last one takes any larger count): tiles of ``tile_m`` rows, B
    packed in ``panel``-wide column panels. Three compiles per weight.

    From a sweep of 16/32/64-row tiles and 64/128/256-wide panels over 13
    row counts (temp/rtshape/r2/linear-sweep.jsonl, lin/policy.py): tiles
    as small as the bucket's rows (the last one partial; AMX rests are
    padded); 256-wide panels where N is one panel (up to 32 rows) or where
    those panels alone give every thread a tile (up to 16 rows), else 64
    (wider ones starve the threads of tiles at few rows)."""
    threads = omp_threads()

    def panel(top: int) -> int:
        if (n <= 256 and top <= 32) or (n // 256 >= threads and top <= 16):
            return 256
        return 64

    return [(16, 16, panel(16)), (63, 32, panel(63)), (1 << 30, 64, panel(1 << 30))]


class _Bucket:
    """One bucket's packed weight, prepared calls (without bias / with the
    padded bias buffer: ``plain``; a bias read in place: ``direct``) and,
    for an odd K, its staging buffer, all made when first needed."""

    __slots__ = ("bias_buf", "buffered", "direct", "direct_bias", "direct_ptr", "lock",
                 "packed", "panel", "plain", "stage", "tile_m")

    def __init__(self, packed: Tensor, tile_m: int, panel: int) -> None:
        self.packed, self.tile_m, self.panel = packed, tile_m, panel
        self.plain = self.direct = self.direct_bias = self.direct_ptr = None
        self.bias_buf = self.buffered = None
        self.stage: Tensor | None = None
        # Reentrant: an odd K's call holds it while staging, then its bias
        # copy takes it again.
        self.lock = threading.RLock()


class RuntimeRowsLinear:
    """``h(x, bias=None)`` = ``x @ weight.T + bias`` for a constant ``[N, K]``
    weight (copied at construction), as vLLM's ``create_onednn_mm`` handle
    and ``onednn_mm`` op. bf16 ``x [M, K]``, contiguous, any M >= 1: the
    native prepared call of M's bucket; anything else: a
    :class:`PrepackedLinear` of the same weight. ``bias``: ``None`` or
    ``[N]`` of x's dtype, its current values; the first contiguous bias of
    a whole-panel N a bucket sees is read in place (that tensor object with
    the same storage; after ``bias.data = t`` it takes the copy below),
    others are copied per call into a padded buffer. First calls of a
    bucket hold a handle-wide lock while they pack and compile; later calls
    don't take it. An odd K is staged per
    call into a buffer with a zero K column. Result ``[M, N]`` (a view of
    ``[M, N_pad]`` for a ragged N). Calls that share a buffer (a bias
    copy, a stage) are serialized per bucket."""

    def __init__(self, weight: Tensor) -> None:
        if weight.dim() != 2:
            raise ValueError(f"weight must be [N, K], got {tuple(weight.shape)}")
        self.fallback = PrepackedLinear(weight)
        self.weight = self.fallback.weight
        self.n, self.k = map(int, weight.shape)
        self.k_even = self.k + self.k % 2
        self.buckets = row_buckets(self.n, self.k_even)
        self._made: list[_Bucket | None] = [None] * len(self.buckets)
        self._packed: dict[int, Tensor] = {}
        self._lock = threading.Lock()

    def _bucket(self, rows: int) -> int:
        for index, (top, _, _) in enumerate(self.buckets):
            if rows <= top:
                return index
        return len(self.buckets) - 1

    def _made_bucket(self, index: int) -> _Bucket:
        made = self._made[index]  # set once, read without the lock
        if made is not None:
            return made
        with self._lock:
            made = self._made[index]
            if made is None:
                _, tile_m, panel = self.buckets[index]
                packed = self._packed.get(panel)
                if packed is None:
                    packed = self._packed[panel] = _pack_weight(self.weight, tile_m, panel)
                made = self._made[index] = _Bucket(packed, tile_m, panel)
            return made

    def _call(self, made: _Bucket, bias: Tensor | None) -> Callable:
        """The bucket's call for ``bias``: in place, the buffer's, or none."""
        # Steady calls: the calls made, without the handle-wide lock.
        if bias is None:
            if made.plain is not None:
                return made.plain
        elif bias is made.direct_bias and bias.data_ptr() == made.direct_ptr:
            return made.direct
        n_pad = int(made.packed.shape[0]) * made.panel
        if bias is not None and (made.direct is not None or n_pad != self.n or not bias.is_contiguous()):
            return None
        with self._lock:
            if bias is None:
                if made.plain is None:
                    made.plain = prepacked_rows_call(made.packed, self.n, self.k_even, None, made.tile_m)
                return made.plain
            if made.direct is None:
                # Published last: a steady call that sees direct_bias sees the rest.
                made.direct = prepacked_rows_call(made.packed, self.n, self.k_even, bias, made.tile_m)
                made.direct_ptr = bias.data_ptr()
                made.direct_bias = bias
                return made.direct
            if bias is made.direct_bias and bias.data_ptr() == made.direct_ptr:
                return made.direct
        return None

    def __call__(self, x: Tensor, bias: Tensor | None = None) -> Tensor:
        if x.dim() != 2 or int(x.shape[1]) != self.k:
            raise ValueError(
                f"x must be [M, {self.k}] for a [{self.n}, {self.k}] weight, "
                f"got {tuple(x.shape)}"
            )
        if bias is not None and (
            bias.shape != (self.n,) or bias.dtype != x.dtype or bias.device != x.device
        ):
            raise ValueError(
                f"bias must be [{self.n}] of {x.dtype} on {x.device}, got "
                f"{tuple(bias.shape)} of {bias.dtype} on {bias.device}"
            )
        rows = int(x.shape[0])
        if rows == 0:
            return torch.empty(0, self.n, dtype=x.dtype, device=x.device)
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            return self.fallback(x, bias)
        made = self._made_bucket(self._bucket(rows))
        out = None
        if self.k % 2 == 0:
            call = self._call(made, bias)
            if call is not None:
                out = call(x)
            else:
                out = self._with_bias_buffer(made, x, bias)
        else:
            with made.lock:
                staged = self._staged(made, x)
                call = self._call(made, bias)
                out = call(staged) if call is not None else self._with_bias_buffer(made, staged, bias)
        if out is None:
            return self.fallback(x, bias)
        return out if int(out.shape[1]) == self.n else out[:, : self.n]

    def _staged(self, made: _Bucket, x: Tensor) -> Tensor:
        """x in a buffer of an even K (a zero column), call under ``made.lock``."""
        rows = int(x.shape[0])
        if made.stage is None or int(made.stage.shape[0]) < rows:
            with torch.inference_mode(False):
                made.stage = torch.zeros(_round_up(rows, 64), self.k_even, dtype=x.dtype)
        made.stage[:rows, : self.k].copy_(x)
        return made.stage[:rows]

    def _with_bias_buffer(self, made: _Bucket, x: Tensor, bias: Tensor) -> Tensor | None:
        """The call with ``bias`` copied into the bucket's padded buffer."""
        n_pad = int(made.packed.shape[0]) * made.panel
        if made.buffered is None:  # set once (bias_buf first), read without the lock
            with self._lock:
                if made.buffered is None:
                    with torch.inference_mode(False):
                        made.bias_buf = torch.zeros(n_pad, dtype=x.dtype)
                    made.buffered = prepacked_rows_call(
                        made.packed, self.n, self.k_even, made.bias_buf, made.tile_m
                    )
        with made.lock:
            made.bias_buf[: self.n].copy_(bias)
            return made.buffered(x)

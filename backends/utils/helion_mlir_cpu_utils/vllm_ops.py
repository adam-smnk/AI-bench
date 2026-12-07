"""Helion MLIR CPU kernels with the interfaces of vLLM's CPU ops (``csrc/cpu``):
the activations of ``activation.cpp``, ``fused_gdn_gating_cpu``,
``greedy_argmax`` and ``fused_gumbel_argmax``. Outputs and dtypes are
vLLM's; the math is in f32 (the Gumbel noise in f64, as vLLM's)."""

from __future__ import annotations

import math
import threading
from typing import Callable

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn.functional as F

from .kernels import per_config

_GELU_TANH_SCALE = math.sqrt(2.0 / math.pi)


def _silu(v: Tensor) -> Tensor:
    return F.silu(v)


def _gelu(v: Tensor) -> Tensor:
    return F.gelu(v)


def _gelu_tanh(v: Tensor) -> Tensor:
    # Also gelu_new, and gelu_fast: its 0.7978845608 is sqrt(2 / pi) to 3e-12,
    # below f32's resolution.
    return F.gelu(v, approximate="tanh")


def _gelu_quick(v: Tensor) -> Tensor:
    return v * torch.sigmoid(1.702 * v)


ACTIVATIONS: dict[str, Callable[[Tensor], Tensor]] = {
    "silu_and_mul": _silu,
    "gelu_and_mul": _gelu,
    "gelu_tanh_and_mul": _gelu_tanh,
    "gelu_new": _gelu_tanh,
    "gelu_fast": _gelu_tanh,
    "gelu_quick": _gelu_quick,
}


# Kernels: the token count (rows) is a runtime size, so one compile serves
# every batch; every other dim is fixed with hl.specialize (part of Helion's
# key: another width compiles anew). Static, the specializations do nothing.
@per_config(backend="mlir", static_shapes=False)
def _act_and_mul_kernel(
    halves: Tensor, out: Tensor, activation: Callable[[Tensor], Tensor]
) -> None:
    rows, _, cols = halves.shape
    cols = hl.specialize(cols)
    hl.specialize(halves.size(1))
    hl.specialize(out.size(1))
    for r, c in hl.tile([rows, cols]):
        gate = halves[r, 0, c].to(torch.float32)
        up = halves[r, 1, c].to(torch.float32)
        out[r, c] = (activation(gate) * up).to(out.dtype)


@per_config(backend="mlir", static_shapes=False)
def _act_kernel(
    x: Tensor, out: Tensor, activation: Callable[[Tensor], Tensor]
) -> None:
    rows, cols = x.shape
    cols = hl.specialize(cols)
    hl.specialize(out.size(1))
    for r, c in hl.tile([rows, cols]):
        out[r, c] = activation(x[r, c].to(torch.float32)).to(out.dtype)


# Up to this many outputs, one tile on one thread: a grid of one tile runs
# on the calling thread (with runtime rows, the backend's serial version of
# the parallel region), whose start and join on many threads cost more than
# the work at these sizes.
_ONE_TILE_ELEMENTS = 4096


def _act_tiles(small: bool, cols: int) -> tuple[int, int]:
    """One row and 512 columns per tile: rows are few (decode steps), so
    columns give the threads work, and 512 f32 columns of gate and up stay in
    L1. ``small`` (at most _ONE_TILE_ELEMENTS outputs): all of it as one
    tile, the rows of a call a runtime part of it."""
    if small:
        return (_next_power_of_2(max(1, _ONE_TILE_ELEMENTS // cols)), _next_power_of_2(cols))
    return (1, 512)


def _next_power_of_2(n: int) -> int:
    """The smallest power of 2 at least ``n``."""
    return 1 << max(0, n - 1).bit_length()


class _Entry:
    """A prepared native call of one op, dtypes and static dims (the token
    count is a runtime size), with the buffers its kernel works in: bound
    ones (``bound``), or per-row buffers grown to ``capacity`` rows and
    passed as views of a call's rows (``rows``), never returned. ``lock``
    serializes calls that use the per-row buffers."""

    __slots__ = ("call", "lock", "bound", "make", "buffers", "capacity", "views")

    def __init__(
        self,
        call: Callable[..., object] | None,
        bound: tuple = (),
        make: Callable[[int], tuple[Tensor, ...]] | None = None,
    ) -> None:
        self.call, self.lock, self.bound, self.make = call, threading.Lock(), bound, make
        self.buffers: tuple[Tensor, ...] = ()
        self.capacity = 0
        # Views per row count (a batch's sizes repeat; slicing costs per call).
        self.views: dict[int, tuple[Tensor, ...]] = {}

    def rows(self, rows: int) -> tuple[Tensor, ...]:
        """The per-row buffers' first ``rows`` rows (call under ``lock``)."""
        views = self.views.get(rows)
        if views is not None:
            return views
        if rows > self.capacity:
            self.capacity = _next_power_of_2(rows)
            with torch.inference_mode(False):  # written in and out of it
                self.buffers = self.make(self.capacity)
            self.views.clear()
        if len(self.views) >= 256:
            self.views.clear()
        views = self.views[rows] = tuple(b[:rows] for b in self.buffers)
        return views


# A prepared call's answer when it refuses its arguments: the op then takes
# its checked path.
_REFUSED = object()
_PREPARED: dict[tuple, _Entry] = {}
_PREPARE_LOCK = threading.Lock()
# Rows of the call that compiles a kernel and records its native plan: a
# first call of one row could fix that size in the compile (Helion's trace
# may take a size of 1 as a constant).
_PRIME_ROWS = 2


def _refused(*_: object) -> object:
    return _REFUSED


def _prepare(
    key: tuple,
    kernel: helion.Kernel,
    prime: tuple,
    bound: tuple = (),
    *,
    make: Callable[[int], tuple[Tensor, ...]] | None = None,
    views: list | None = None,
    result_shape: tuple | None = None,
) -> _Entry:
    """The entry of ``key``, made on first use: ``kernel(*prime, *bound)``
    runs once on ``prime``, contiguous tensors of _PRIME_ROWS rows that
    share no memory (it compiles the kernel and records its native plan),
    then a native prepared call takes the ``prime`` positions per call
    (``views[k]``: the caller's shape for argument k, -1 for its rows; a
    ``result_shape`` likewise) and keeps ``bound``. ``make(rows)``: the
    entry's per-row buffers (the last ``prime`` arguments are of them). The
    per-call host work of a plain kernel call costs as much as a small op
    itself."""
    with _PREPARE_LOCK:
        entry = _PREPARED.get(key)
        if entry is None:
            everything = (*prime, *bound)
            kernel(*everything)
            call = helion_mlir_backend.prepared_call(
                kernel.bind(everything),
                everything,
                range(len(prime)),
                _refused,
                views=views,
                result_shape=result_shape,
            )
            entry = _PREPARED[key] = _Entry(call, bound, make)
    return entry


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


_FLOATS = (torch.float32, torch.bfloat16, torch.float16)


def _cpu_float(name: str, t: Tensor) -> None:
    _require(isinstance(t, Tensor), f"{name} must be a tensor")
    _require(t.device.type == "cpu", f"{name} must be a CPU tensor")
    _require(t.dtype in _FLOATS, f"{name}: dtype {t.dtype} is not one of {_FLOATS}")


def _shares_memory(a: Tensor, b: Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


_GATED = frozenset(op for op in ACTIVATIONS if op.endswith("_and_mul"))


def activation(op: str, out: Tensor, x: Tensor) -> Tensor:
    """vLLM's ``torch.ops._C.<op>(out, x)``: for ``*_and_mul``,
    ``act(x[..., :d]) * x[..., d:]`` into ``out [..., d]``; else ``act(x)``.
    Refuses (ValueError) an unknown op and shapes or dtypes that don't
    match."""
    # Fast path: the prepared call of this op, x dtype, width and tile choice,
    # for any number of rows. It checks every tensor natively (dtypes, the
    # static dims, contiguity, overlap of x and out) and refuses anything
    # else, which then takes the checked path; out's rows, a runtime size of
    # its own in the kernel, are checked here. A non-tensor x or out takes
    # the checked path, which refuses it (ValueError).
    ok = isinstance(x, Tensor) and isinstance(out, Tensor)
    shape = x.shape if ok else ()
    if len(shape) == 2 and out.dim() == 2 and out.shape[0] == shape[0]:
        width = shape[1]
        cols = width // 2 if op in _GATED else width
        small = shape[0] * cols <= _ONE_TILE_ELEMENTS
        entry = _PREPARED.get((op, x.dtype, width, small))
        if entry is not None and entry.call is not None:
            if entry.call(x, out) is not _REFUSED:
                return out
    return _activation_checked(op, out, x)


def _activation_checked(op: str, out: Tensor, x: Tensor) -> Tensor:
    _require(op in ACTIVATIONS, f"unknown activation {op!r}")
    _cpu_float("x", x)
    _cpu_float("out", out)
    _require(out.dtype == x.dtype, f"out is {out.dtype}, x is {x.dtype}")
    _require(x.dim() >= 1, "x must have a last dim")
    gated = op in _GATED
    width = x.shape[-1]
    _require(not gated or width % 2 == 0, f"{op}: the last dim ({width}) must be even")
    want = (*x.shape[:-1], width // 2 if gated else width)
    _require(tuple(out.shape) == want, f"out has shape {tuple(out.shape)}, not {want}")
    if out.numel() == 0:
        return out
    rows = out.numel() // want[-1]
    if (x.dim() != 2 or not x.is_contiguous() or not out.is_contiguous()
            or _shares_memory(out, x)):
        # Other ranks, strides, or out in place of x: as 2-D contiguous
        # tensors with a fresh output.
        fresh = torch.empty(rows, want[-1], dtype=out.dtype)
        _activation_checked(op, fresh, x.reshape(rows, width).contiguous())
        out.copy_(fresh.view(want))
        return out
    cols = int(want[-1])
    small = rows * cols <= _ONE_TILE_ELEMENTS
    kernel = (_act_and_mul_kernel if gated else _act_kernel)(_act_tiles(small, cols))
    key = (op, x.dtype, width, small)
    fn = ACTIVATIONS[op]
    if key not in _PREPARED:
        prime_x = torch.zeros(_PRIME_ROWS, width, dtype=x.dtype)
        prime = (
            prime_x.unflatten(-1, (2, -1)) if gated else prime_x,
            torch.empty(_PRIME_ROWS, cols, dtype=out.dtype),
        )
        # x as it is passed: the kernel sees its [rows, 2, d] view.
        _prepare(key, kernel, prime, (fn,), views=[(-1, width), None] if gated else None)
    call = _PREPARED[key].call
    if call is None or call(x, out) is _REFUSED:
        kernel(x.unflatten(-1, (2, -1)) if gated else x, out, fn)
    return out


# One tile for a step's tokens and heads (decode: a few of each); no threads
# are worth starting for that. g is the kernel's result, so the native call
# allocates it; beta is passed in.
@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[16, 16])
)
def _gdn_gating_kernel(
    A_log: Tensor, a: Tensor, b: Tensor, dt_bias: Tensor, beta: Tensor
) -> Tensor:
    tokens, heads = a.shape
    heads = hl.specialize(heads)
    hl.specialize(b.size(1))
    hl.specialize(A_log.size(0))
    hl.specialize(dt_bias.size(0))
    hl.specialize(beta.size(0))
    hl.specialize(beta.size(2))
    g = torch.empty([tokens, heads], dtype=torch.float32, device=a.device)
    for t, h in hl.tile([tokens, heads]):
        x = a[t, h].to(torch.float32) + dt_bias[h].to(torch.float32)[None, :]
        softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
        g[t, h] = -torch.exp(A_log[h].to(torch.float32))[None, :] * softplus
        beta[0, t, h] = torch.sigmoid(b[t, h].to(torch.float32)).to(beta.dtype)
    return g


def fused_gdn_gating(
    A_log: Tensor, a: Tensor, b: Tensor, dt_bias: Tensor
) -> tuple[Tensor, Tensor]:
    """vLLM's ``fused_gdn_gating_cpu``: ``g = -exp(A_log) * softplus(a + dt_bias)``
    (f32) and ``beta = sigmoid(b)`` (b's dtype), both ``[1, tokens, heads]``."""
    # A non-tensor argument takes the checked path, which refuses it (ValueError).
    ok = all(isinstance(t, Tensor) for t in (A_log, a, b, dt_bias))
    shape = a.shape if ok else ()
    if len(shape) == 2 and b.shape == shape:  # b's rows: a runtime size of its own
        entry = _PREPARED.get(("gating", a.dtype, b.dtype, shape[1]))
        if entry is not None and entry.call is not None:
            beta = torch.empty([1, *shape], dtype=b.dtype)
            g = entry.call(A_log, a, b, dt_bias, beta)
            if g is not _REFUSED:
                return g, beta
    return _gating_checked(A_log, a, b, dt_bias)


def _gating_checked(
    A_log: Tensor, a: Tensor, b: Tensor, dt_bias: Tensor
) -> tuple[Tensor, Tensor]:
    for name, t in (("A_log", A_log), ("a", a), ("b", b), ("dt_bias", dt_bias)):
        _cpu_float(name, t)
    _require(a.dim() == 2 and a.shape == b.shape, f"a {tuple(a.shape)} and b {tuple(b.shape)}: 2-D, same shape")
    tokens, heads = a.shape
    _require(tuple(A_log.shape) == (heads,) and tuple(dt_bias.shape) == (heads,),
             f"A_log {tuple(A_log.shape)} and dt_bias {tuple(dt_bias.shape)} must be [{heads}]")
    beta = torch.empty([1, tokens, heads], dtype=b.dtype)
    if tokens == 0 or heads == 0:
        return torch.empty([1, tokens, heads]), beta
    args = tuple(t.contiguous() for t in (A_log, a, b, dt_bias)) + (beta,)
    key = ("gating", a.dtype, b.dtype, heads)
    if key not in _PREPARED:
        prime = (
            args[0],
            torch.zeros(_PRIME_ROWS, heads, dtype=a.dtype),
            torch.zeros(_PRIME_ROWS, heads, dtype=b.dtype),
            args[3],
            torch.empty([1, _PRIME_ROWS, heads], dtype=b.dtype),
        )
        _prepare(key, _gdn_gating_kernel, prime, result_shape=(1, -1, heads))
    call = _PREPARED[key].call
    g = _REFUSED if call is None else call(*args)
    if g is _REFUSED:
        g = _gdn_gating_kernel(*args).view(1, tokens, heads)
    return g, beta


def _first_max(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Maximum of every row and the smallest id that holds it. As torch.argmax,
    a NaN counts as the maximum."""
    top = torch.amax(x, dim=-1, keepdim=True)
    hit = (x == top) | (x != x)
    return top.squeeze(-1), torch.amin(torch.where(hit, ids, 2**31 - 1), dim=-1)


# The runner's greedy_sample (vllm_cpu/runner/01) with its buffers as
# arguments and its result allocated by the native call. A chunk of 4096
# logits fits in L1 as f32, as it is read twice. Chunks of a row go to
# different threads: a step may have fewer rows than there are threads.
@helion.kernel(
    backend="mlir",
    static_shapes=False,
    config=helion.Config(block_sizes=[4096], pid_type="persistent_blocked"),
)
def _greedy_argmax_kernel(logits: Tensor, top: Tensor, top_id: Tensor) -> Tensor:
    rows, vocab = logits.shape
    vocab = hl.specialize(vocab)
    hl.specialize(top.size(1))
    hl.specialize(top_id.size(1))
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    chunk = hl.register_block_size(vocab)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        value, token = _first_max(logits[r, v].to(torch.float32), v.index[None, :])
        top[r, v.id] = value
        top_id[r, v.id] = token.to(torch.int32)
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        _, best = _first_max(top[r, :], top_id[r, :])
        out[r] = best.to(torch.int64)
    return out


# The kernel's chunk: the buffers have a column per chunk of this size, so the
# config's block size may not be smaller.
_GREEDY_CHUNK = 4096


def _chunk_buffers(
    rows: int, vocab: int, *dtypes: torch.dtype, chunk: int = _GREEDY_CHUNK
) -> tuple[Tensor, ...]:
    """Per row and chunk, one buffer per dtype: -inf (floats) or INT32_MAX,
    so that entries no chunk writes lose (the kernel's chunk is its block
    size, which reference mode changes). Prepared calls keep them, bound:
    calls of one op and shape take turns under the entry's lock."""
    chunks = (vocab + chunk - 1) // chunk
    return tuple(
        torch.full([rows, chunks], 2**31 - 1 if dt == torch.int32 else -math.inf, dtype=dt)
        for dt in dtypes
    )


def greedy_argmax(logits: Tensor) -> Tensor:
    """vLLM's ``greedy_argmax``: the first index of every row's maximum, int64."""
    if isinstance(logits, Tensor) and logits.dim() == 2:
        entry = _PREPARED.get(("greedy", logits.dtype, logits.shape[1]))
        if entry is not None and entry.call is not None:
            with entry.lock:
                out = entry.call(logits, *entry.rows(logits.shape[0]))
            if out is not _REFUSED:
                return _in_vocab(out, logits.shape[1])
    return _greedy_checked(logits)


def _in_vocab(out: Tensor, vocab: int) -> Tensor:
    """``out``, after checking every token is below ``vocab``: _first_max's
    sentinel INT32_MAX means no element equaled the row's maximum, which only
    a code generator's bug can cause (as the Gumbel kernel's Triton code
    did on triton-cpu, with an earlier marker)."""
    if int(out.max()) >= vocab:
        raise RuntimeError(f"greedy_argmax: token {int(out.max())} outside the vocabulary ({vocab})")
    return out


def _greedy_checked(logits: Tensor) -> Tensor:
    _cpu_float("logits", logits)
    _require(logits.dim() == 2 and logits.shape[1] > 0, f"logits {tuple(logits.shape)}: [batch, vocab > 0]")
    logits = logits.contiguous()
    rows, vocab = logits.shape
    if rows == 0:
        return torch.empty([0], dtype=torch.int64)
    key = ("greedy", logits.dtype, vocab)

    def make(capacity: int) -> tuple[Tensor, ...]:
        return _chunk_buffers(capacity, vocab, torch.float32, torch.int32)

    if key not in _PREPARED:
        prime = (torch.zeros(_PRIME_ROWS, vocab, dtype=logits.dtype), *make(_PRIME_ROWS))
        _prepare(key, _greedy_argmax_kernel, prime, make=make)
    entry = _PREPARED[key]
    with entry.lock:
        scratch = entry.rows(rows)
        out = _REFUSED if entry.call is None else entry.call(logits, *scratch)
        if out is _REFUSED:
            out = _greedy_argmax_kernel(logits, *scratch)
    return _in_vocab(out, vocab)


# fused_gumbel_argmax: vLLM's CPU noise (csrc/cpu/sampling_kernels.cpp),
# SplitMix64 per (row seed, token), in int64 arithmetic: products wrap as
# uint64's do, and a logical right shift is an arithmetic one with the sign
# bits masked off. Constants above 2**63 are written as their int64 values.
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15 - 2**64
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9 - 2**64
_SPLITMIX_M2 = 0x94D049BB133111EB - 2**64


def _shr(z: Tensor, s: int) -> Tensor:
    """``z >> s`` of z's bits as a uint64."""
    return (z >> s) & ((1 << (64 - s)) - 1)


def _splitmix64(z: Tensor) -> Tensor:
    z = (z ^ _shr(z, 30)) * _SPLITMIX_M1
    z = (z ^ _shr(z, 27)) * _SPLITMIX_M2
    return z ^ _shr(z, 31)


def _gumbel_bits(key: Tensor, token: Tensor) -> Tensor:
    """vLLM's 53 random bits of a token: splitmix64(key + (token + 1) * gamma) >> 11."""
    return _shr(_splitmix64(key + (token + 1) * _SPLITMIX_GAMMA), 11)


def _gumbel(key: Tensor, token: Tensor) -> Tensor:
    """vLLM's Gumbel noise of a token, in f64: u = (bits + 0.5) / 2**53 in
    (0, 1), then -log(-log u)."""
    u = (_gumbel_bits(key, token).to(torch.float64) + 0.5) * 2.0**-53
    return -torch.log(-torch.log(u))


def _total(x: Tensor, rel: Tensor, g: Tensor) -> Tensor:
    """A token's score ``rel + g`` with vLLM's infinities: a -inf logit never
    wins; a +inf logit or +inf noise (u rounds to 1 for bits = 2**53 - 1)
    is +inf, and +inf scores tie, so the first one wins, as in vLLM's loop,
    where every later candidate's comparison is false or NaN."""
    return torch.where(x == -math.inf, -math.inf, torch.where(g == math.inf, math.inf, rel + g))


def _chunk_total(chunk_x: Tensor, row_max: Tensor, score: Tensor) -> Tensor:
    """A chunk's best score relative to the row's maximum logit: +inf and
    -inf stay (an infinite score is the same in every frame)."""
    shifted = _relative(chunk_x, row_max) + score
    return torch.where(score == math.inf, math.inf, torch.where(score == -math.inf, -math.inf, shifted))


def _relative(x: Tensor, top: Tensor) -> Tensor:
    """``x - top`` in f64 with vLLM's handling of infinities: -inf logits
    never win, a +inf logit beats every finite one (and +inf - +inf is 0,
    not NaN, so that the first +inf logit wins, as in vLLM's loop)."""
    rel = torch.where(x == top, 0.0, x - top)
    return torch.where(x == -math.inf, -math.inf, torch.where(x == math.inf, math.inf, rel))


def _first_max64(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Maximum of every row and the smallest id that holds it (no NaNs)."""
    top = torch.amax(x, dim=-1, keepdim=True)
    return top.squeeze(-1), torch.amin(torch.where(x == top, ids, 2**31 - 1), dim=-1)


# Chunks of 1024 tokens over the threads (a token's noise costs far more than
# a greedy compare, so smaller chunks than greedy's, more threads at a few
# rows: 1 x 32000 is 32 chunks). vLLM compares
# candidates in (logit, noise) space, (x - best_x) + g > best_g, so noise
# still breaks ties of logits at f32's maximum; here every chunk scores
# (x - chunk max) + g, and the chunks are compared after shifting by their
# maxima's difference to the row's maximum. -inf logits never win.
_GUMBEL_CHUNK = 1024


@helion.kernel(
    backend="mlir",
    static_shapes=False,
    config=helion.Config(block_sizes=[_GUMBEL_CHUNK], pid_type="persistent_blocked"),
)
def _gumbel_argmax_kernel(
    logits: Tensor, seeds: Tensor, top_x: Tensor, top_score: Tensor, top_id: Tensor
) -> Tensor:
    rows, vocab = logits.shape
    vocab = hl.specialize(vocab)
    hl.specialize(top_x.size(1))
    hl.specialize(top_score.size(1))
    hl.specialize(top_id.size(1))
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    chunk = hl.register_block_size(vocab)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        x = logits[r, v].to(torch.float64)
        key = _splitmix64(seeds[r])[:, None]
        g = _gumbel(key, v.index[None, :].to(torch.int64))
        chunk_max = torch.amax(x, dim=-1, keepdim=True)
        score = _total(x, _relative(x, chunk_max), g)
        best, token = _first_max64(score, v.index[None, :])
        top_x[r, v.id] = chunk_max.squeeze(-1)
        top_score[r, v.id] = best
        top_id[r, v.id] = token.to(torch.int32)
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        chunk_x = top_x[r, :]
        row_max = torch.amax(chunk_x, dim=-1, keepdim=True)
        score = _chunk_total(chunk_x, row_max, top_score[r, :])
        _, best = _first_max64(score, top_id[r, :])
        out[r] = best.to(torch.int64)
    return out


# The exact noise takes two f64 logs per token, which cost most of the
# kernel (f64 log is not vectorized). So every token is scored in f32 first
# (_gumbel_f32: one f32 log for E, one for g, +inf exactly where vLLM's noise
# is), and only the two best tokens of a chunk by that score get vLLM's
# exact f64 noise; the better of them is the chunk's. The bound: the f32
# score's noise differs from the f64 noise by at most D. The rounding terms:
# rounding u or 1 - u to f32 changes E by a relative 2**-24 to 2 * 2**-24, and
# rounding g to f32 adds up to 37 * 2**-24 = 2.2e-6; the f32 logs' own errors
# are not bounded here, only measured (test_gumbel_f32_screen_bound asserts
# D <= 1e-5 over 16398 chosen bit patterns). If the exact winner w were not one
# of the f32 top two, its f32 score would be at least the best's minus 2 D
# and at most the third best's, so s3 >= s1 - 2 D. Hence when the third
# best is more than _GUMBEL_MARGIN (1e-4 > 2 D) below the best, the exact
# winner is one of the two. Otherwise the chunk's token is -1 and the row
# goes to a transcription of vLLM's loop (_vllm_gumbel_row). A +inf logit is
# exact in both scores.
# vLLM's loop skips a token without its noise if the running best B already
# reaches the token's skip score x - log(1 - u), with 1 - u = (k + 0.5) /
# 2**53, k = 2**53 - 1 - bits, unrounded; its noise uses the rounded u. For
# odd bits >= 2**52 (k even, 0 < k < 2**52) u rounds up, 1 - u becomes
# k / 2**53, and the noise exceeds the skip score's by up to about
# log((k + 0.5) / k): vLLM then skips a winner whose lead over B is in that
# window (k = 2: 0.22). k = 0 (bits 2**53 - 1) is u = 1, +inf noise, which
# vLLM gives only to a token its skips let through. So the kernel keeps, per
# chunk, its best's skip score and a bound on its second best, and flags a
# row whose winner's skip score is reached by any other token's bound (and
# rows with +inf noise on a finite logit, marker -2): those rows go to
# _vllm_gumbel_row too. B is at most the best other token's score, so an
# unflagged winner is not skipped, and vLLM picks it.
_GUMBEL_MARGIN = 1e-4


def _gumbel_f32(bits: Tensor) -> Tensor:
    """The noise of ``bits`` in f32. u is vLLM's f64 u, (bits + 0.5) / 2**53,
    rounded as vLLM rounds it: from 2**52 on, bits + 0.5 rounds to even, and
    bits = 2**53 - 1 gives u = 1 and noise +inf. E = -log u from u where
    u < 1/2, and from w = 1 - u (exact in f64) by -log1p(-w) otherwise, so
    that neither rounds to 0 or 1 in f32; g = -log E: +inf exactly when
    vLLM's is, else finite in [-3.63, 36.05]."""
    u = (bits.to(torch.float64) + 0.5) * 2.0**-53
    w = 1.0 - u
    low = u < 0.5
    w32 = w.to(torch.float32)
    # One f32 log for both sides: log u for u < 1/2, and log1p(-w) as
    # log(v) * -w / (v - 1) with v = 1 - w rounded (Goldberg's log1p; -w
    # where v rounds to 1).
    v = 1.0 - w32
    log_arg = torch.log(torch.where(low, u.to(torch.float32), v))
    log1p = torch.where(v == 1.0, -w32, log_arg * (-w32) / (v - 1.0))
    e = -torch.where(low, log_arg, log1p)
    return torch.where(w == 0.0, math.inf, -torch.log(e))


def _candidate(x: Tensor, rel: Tensor, ids: Tensor, token: Tensor, key: Tensor) -> Tensor:
    """The exact score of one token per row (``token`` [rows, 1]), vLLM's
    f64 noise computed for it alone."""
    pick = ids == token
    xt = torch.amax(torch.where(pick, x, -math.inf), dim=-1)
    rt = torch.amax(torch.where(pick, rel, -math.inf), dim=-1)
    return _total(xt, rt, _gumbel(key, token.to(torch.int64)).squeeze(-1))


@helion.kernel(
    backend="mlir",
    static_shapes=False,
    config=helion.Config(block_sizes=[_GUMBEL_CHUNK], pid_type="persistent_blocked"),
)
def _gumbel_argmax_fast_kernel(
    logits: Tensor,
    seeds: Tensor,
    top_x: Tensor,
    top_score: Tensor,
    top_id: Tensor,
    top_skip: Tensor,
    top_next: Tensor,
    unsure: Tensor,
    skipped: Tensor,
) -> Tensor:
    rows, vocab = logits.shape
    vocab = hl.specialize(vocab)
    hl.specialize(top_x.size(1))
    hl.specialize(top_score.size(1))
    hl.specialize(top_id.size(1))
    hl.specialize(top_skip.size(1))
    hl.specialize(top_next.size(1))
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    chunk = hl.register_block_size(vocab)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        x = logits[r, v].to(torch.float64)
        ids = v.index[None, :]
        key = _splitmix64(seeds[r])[:, None]
        chunk_max = torch.amax(x, dim=-1, keepdim=True)
        rel = _relative(x, chunk_max)
        g32 = _gumbel_f32(_gumbel_bits(key, ids.to(torch.int64)))
        approx = _total(x, rel, g32.to(torch.float64))
        # +inf noise (bits 2**53 - 1) on a finite logit: vLLM's loop gives the
        # token +inf only if its skip tests (on 1 - u, not on the rounded u)
        # let it through, which depends on the running best: that row goes
        # to the wrapper's transcription of vLLM's loop (marker -2).
        inf_noise = torch.amax(((g32 == math.inf) & (x != -math.inf)).to(torch.int32), dim=-1)
        s1, i1 = _first_max64(approx, ids)
        approx = torch.where(ids == i1[:, None], -math.inf, approx)
        s2, i2 = _first_max64(approx, ids)
        approx = torch.where(ids == i2[:, None], -math.inf, approx)
        s3 = torch.amax(approx, dim=-1)
        # The two candidates' exact scores, vLLM's noise on [rows, 1].
        e1 = _candidate(x, rel, ids, i1.unsqueeze(-1), key)
        e2 = _candidate(x, rel, ids, i2.unsqueeze(-1), key)
        second = (e2 > e1) | ((e2 == e1) & (i2 < i1))
        best = torch.where(second, e2, e1)
        token = torch.where(second, i2, i1)
        # For vLLM's skip test (see _GUMBEL_MARGIN's comment): the chunk best's
        # skip score, rel - log(1 - u) with 1 - u = (2**53 - 1 - bits + 0.5) /
        # 2**53 unrounded, and a bound on the chunk's second best: the other
        # candidate's exact score, or the third f32 score + 1e-4 (> D).
        tok = token.unsqueeze(-1)
        rt = torch.amax(torch.where(ids == tok, rel, -math.inf), dim=-1)
        k = (2**53 - 1) - _gumbel_bits(key, tok.to(torch.int64)).squeeze(-1)
        skip_score = rt - torch.log((k.to(torch.float64) + 0.5) * 2.0**-53)
        nxt = torch.maximum(torch.where(second, e1, e2), s3 + 1e-4)
        # 1e-4: _GUMBEL_MARGIN, a literal (a module float is a run-time
        # scalar, which keeps the call off the native path).
        # A best of +inf is the chunk's first +inf logit, i1: decided.
        near = (s3 != -math.inf) & (s3 >= s1 - 1e-4) & (s1 != math.inf)
        # An unsure chunk is marked by the token -1 (no NaN marker: no
        # comparison of a value with itself, which code generators may fold).
        top_x[r, v.id] = chunk_max.squeeze(-1)
        top_score[r, v.id] = best
        top_id[r, v.id] = torch.where(inf_noise > 0, -2, torch.where(near, -1, token.to(torch.int32)))
        top_skip[r, v.id] = skip_score
        top_next[r, v.id] = nxt
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        chunk_x = top_x[r, :]
        row_max = torch.amax(chunk_x, dim=-1, keepdim=True)
        # The row's smallest chunk token, < 0 if a chunk is unsure, goes to
        # its own buffer: combined with the result in one expression,
        # Helion's Triton code gave INT32_MAX on triton-cpu, where the
        # valid-kernels gate runs it.
        unsure[r] = torch.amin(top_id[r, :], dim=-1)
        score = _chunk_total(chunk_x, row_max, top_score[r, :])
        ids = top_id[r, :]
        _, best = _first_max64(score, ids)
        # vLLM skips its winner w if the best before it reaches w's skip
        # score; possible only if some other token's score does: bounded by
        # the best of the other chunks and w's chunk's second best. Also a
        # result that is no token: _first_max64's sentinel, from a NaN score
        # (no element equals a NaN maximum) in either phase.
        win = ids == best[:, None]
        found = torch.amax(win.to(torch.int32), dim=-1)
        other = torch.amax(torch.where(win, -math.inf, score), dim=-1)
        nxt = torch.amax(torch.where(win, _chunk_total(chunk_x, row_max, top_next[r, :]), -math.inf), dim=-1)
        sk = torch.amax(torch.where(win, _chunk_total(chunk_x, row_max, top_skip[r, :]), -math.inf), dim=-1)
        # 1e-9: below vLLM's f64 rounding in that test, it errs to the loop.
        reach = (torch.maximum(other, nxt) >= sk - 1e-9) & (sk != -math.inf)
        reach = reach | (best < 0) | (best >= vocab) | (found == 0)
        skipped[r] = reach.to(torch.int32)
        out[r] = best.to(torch.int64)
    return out


def fused_gumbel_argmax(logits: Tensor, seeds: Tensor) -> Tensor:
    """vLLM's ``fused_gumbel_argmax``: per row, the token vLLM's loop picks
    (logit + Gumbel noise from SplitMix64(seed, token), compared in f64, with
    its skips), int64; a row of only -inf gives 0. Rows the kernel can't
    decide exactly (near ties of the f32 screen, +inf noise, a winner vLLM's
    skip test might skip) run vLLM's loop in Python (_vllm_gumbel_row)."""
    # A non-tensor argument takes the checked path, which refuses it
    # (ValueError). seeds' rows are a runtime size of their own in the
    # kernel: checked here.
    ok = isinstance(logits, Tensor) and isinstance(seeds, Tensor)
    if ok and logits.dim() == 2 and seeds.shape == logits.shape[:1]:
        entry = _PREPARED.get(("gumbel", logits.dtype, logits.shape[1]))
        if entry is not None and entry.call is not None:
            with entry.lock:
                scratch = entry.rows(logits.shape[0])
                out = entry.call(logits, seeds, *scratch)
                if out is not _REFUSED:
                    rows = _gumbel_undecided(scratch)
            if out is not _REFUSED:
                return _gumbel_resolve(logits, seeds, out, rows)
    return _gumbel_checked(logits, seeds)


def _gumbel_buffers(vocab: int) -> Callable[[int], tuple[Tensor, ...]]:
    def make(capacity: int) -> tuple[Tensor, ...]:
        f64, i32 = torch.float64, torch.int32
        chunks = _chunk_buffers(capacity, vocab, f64, f64, i32, f64, f64, chunk=_GUMBEL_CHUNK)
        return (*chunks, torch.zeros([capacity], dtype=i32), torch.zeros([capacity], dtype=i32))

    return make


# The fast kernel's buffers: top_x, top_score, top_id, top_skip, top_next
# (per row and chunk); unsure, skipped (per row).
_UNSURE, _SKIPPED = 5, 6


def _gumbel_undecided(scratch: tuple[Tensor, ...]) -> list[int]:
    """The rows the last call left undecided (read before another call can
    run on ``scratch``): unsure chunks, +inf noise, a winner vLLM's skip
    test might skip, or a result that is no chunk's token."""
    unsure, skipped = scratch[_UNSURE], scratch[_SKIPPED]
    if int(unsure.min()) >= 0 and int(skipped.max()) == 0:
        return []
    return ((unsure < 0) | (skipped > 0)).nonzero().flatten().tolist()


def _gumbel_resolve(logits: Tensor, seeds: Tensor, out: Tensor, rows: list[int]) -> Tensor:
    """``out`` with the undecided rows from vLLM's loop (outside any lock)."""
    for r in rows:
        out[r] = _vllm_gumbel_row(logits[r].tolist(), int(seeds[r]))
    return out


def _vllm_gumbel_row(row: list[float], seed: int) -> int:
    """vLLM's fused_gumbel_argmax_row (csrc/cpu/sampling_kernels.cpp:39-71)
    in Python floats (the same glibc exp and log), its two skips included;
    for the rows the kernel leaves undecided."""
    mask = (1 << 64) - 1
    gamma, m1, m2 = _SPLITMIX_GAMMA & mask, _SPLITMIX_M1 & mask, _SPLITMIX_M2 & mask

    def mix(z: int) -> int:
        z = ((z ^ (z >> 30)) * m1) & mask
        z = ((z ^ (z >> 27)) * m2) & mask
        return z ^ (z >> 31)

    def exp(v: float) -> float:
        try:
            return math.exp(v)
        except OverflowError:
            return math.inf

    key = mix(seed & mask)
    best_x = best_g = 0.0
    best, have = 0, False
    for i, x in enumerate(row):
        if x == -math.inf:
            continue
        if have and (x - best_x) + 37.5 <= best_g:
            continue
        bits = mix((key + (i + 1) * gamma) & mask) >> 11
        one_minus_u = (float((1 << 53) - 1 - bits) + 0.5) * 2.0**-53
        if have and one_minus_u >= exp((x - best_x) - best_g):
            continue
        u = (float(bits) + 0.5) * 2.0**-53
        g = math.inf if u == 1.0 else -math.log(-math.log(u))
        if not have or (x - best_x) + g > best_g:
            have, best_x, best_g, best = True, x, g, i
    return best


def _gumbel_checked(logits: Tensor, seeds: Tensor, *, exact: bool = False) -> Tensor:
    _cpu_float("logits", logits)
    _require(logits.dim() == 2 and logits.shape[1] > 0, f"logits {tuple(logits.shape)}: [batch, vocab > 0]")
    _require(isinstance(seeds, Tensor) and seeds.device.type == "cpu" and seeds.dtype == torch.int64
             and tuple(seeds.shape) == (logits.shape[0],), "seeds: int64 CPU tensor [batch]")
    logits, seeds = logits.contiguous(), seeds.contiguous()
    rows, vocab = logits.shape
    if rows == 0:
        return torch.empty([0], dtype=torch.int64)
    key = ("gumbel", logits.dtype, vocab)
    if key not in _PREPARED:
        make = _gumbel_buffers(vocab)
        prime = (
            torch.zeros(_PRIME_ROWS, vocab, dtype=logits.dtype),
            torch.zeros(_PRIME_ROWS, dtype=torch.int64),
            *make(_PRIME_ROWS),
        )
        _prepare(key, _gumbel_argmax_fast_kernel, prime, make=make)
    entry = _PREPARED[key]
    with entry.lock:
        scratch = entry.rows(rows)
        out = _REFUSED if entry.call is None else entry.call(logits, seeds, *scratch)
        if out is _REFUSED:
            out = _gumbel_argmax_fast_kernel(logits, seeds, *scratch)
        undecided = _gumbel_undecided(scratch)
        if exact:  # the exact kernel for every row (tests)
            out = _gumbel_argmax_kernel(logits, seeds, *scratch[:3])
    return _gumbel_resolve(logits, seeds, out, undecided)

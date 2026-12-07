"""Helion MLIR CPU kernels with the interfaces of vLLM's CPU ops (``csrc/cpu``):
the activations of ``activation.cpp``, ``fused_gdn_gating_cpu`` and
``greedy_argmax``. Outputs and dtypes are vLLM's; the math is in f32."""

from __future__ import annotations

import math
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


@per_config(backend="mlir")
def _act_and_mul_kernel(
    halves: Tensor, out: Tensor, activation: Callable[[Tensor], Tensor]
) -> None:
    rows, _, cols = halves.shape
    for r, c in hl.tile([rows, cols]):
        gate = halves[r, 0, c].to(torch.float32)
        up = halves[r, 1, c].to(torch.float32)
        out[r, c] = (activation(gate) * up).to(out.dtype)


@per_config(backend="mlir")
def _act_kernel(
    x: Tensor, out: Tensor, activation: Callable[[Tensor], Tensor]
) -> None:
    rows, cols = x.shape
    for r, c in hl.tile([rows, cols]):
        out[r, c] = activation(x[r, c].to(torch.float32)).to(out.dtype)


# Up to this many outputs, one tile on one thread: a grid of one tile runs
# without a parallel region, whose start and join on 64 threads cost more than
# the work (7 x 512 SiLU: 2.6 us as one tile, 7.1 us as 7 tiles).
_ONE_TILE_ELEMENTS = 4096


def _act_tiles(rows: int, cols: int) -> tuple[int, int]:
    """One row and 512 columns per tile: rows are few (decode steps), so
    columns give the threads work, and 512 f32 columns of gate and up stay in
    L1. Small outputs: the whole of it as one tile."""
    if rows * cols <= _ONE_TILE_ELEMENTS:
        return (_next_power_of_2(rows), _next_power_of_2(cols))
    return (1, 512)


def _next_power_of_2(n: int) -> int:
    """The smallest power of 2 at least ``n``."""
    return 1 << max(0, n - 1).bit_length()


_PREPARED: dict[tuple, Callable[..., object]] = {}


def _call(kernel: helion.Kernel, key: tuple, args: tuple, bound: tuple) -> None:
    """``kernel(*args, *bound)``, through a native prepared call per ``key``
    (the tensors ``args`` vary, ``bound`` is fixed): the per-call host work
    of a kernel call costs as much as a small op itself. The prepared call
    checks its arguments and takes the kernel's general path for anything
    else."""
    call = _PREPARED.get(key)
    if call is not None:
        call(*args)
        return
    kernel(*args, *bound)  # compiles, and records the plan of native calls
    everything = (*args, *bound)
    call = helion_mlir_backend.prepared_call(
        kernel.bind(everything),
        everything,
        range(len(args)),
        lambda *v: kernel(*v, *bound),
    )
    _PREPARED[key] = call or (lambda *v: kernel(*v, *bound))


def activation(op: str, out: Tensor, x: Tensor) -> Tensor:
    """vLLM's ``torch.ops._C.<op>(out, x)``: for ``*_and_mul``,
    ``act(x[:, :d]) * x[:, d:]`` into ``out [rows, d]``; else ``act(x)``."""
    key = (op, x.dtype, x.shape)
    call = _PREPARED.get(key)
    if op.endswith("_and_mul"):
        x = x.unflatten(-1, (2, -1))
    if call is not None:
        call(x, out)
        return out
    kernel = _act_and_mul_kernel if x.dim() == 3 else _act_kernel
    tiles = _act_tiles(int(out.shape[0]), int(out.shape[1]))
    _call(kernel(tiles), key, (x, out), (ACTIVATIONS[op],))
    return out


# One tile for a step's tokens and heads (decode: a few of each); no threads
# are worth starting for that.
@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[16, 16]))
def _gdn_gating_kernel(
    A_log: Tensor, a: Tensor, b: Tensor, dt_bias: Tensor, g: Tensor, beta: Tensor
) -> None:
    tokens, heads = a.shape
    for t, h in hl.tile([tokens, heads]):
        x = a[t, h].to(torch.float32) + dt_bias[h].to(torch.float32)[None, :]
        softplus = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
        g[0, t, h] = -torch.exp(A_log[h].to(torch.float32))[None, :] * softplus
        beta[0, t, h] = torch.sigmoid(b[t, h].to(torch.float32)).to(beta.dtype)


def fused_gdn_gating(
    A_log: Tensor, a: Tensor, b: Tensor, dt_bias: Tensor
) -> tuple[Tensor, Tensor]:
    """vLLM's ``fused_gdn_gating_cpu``: ``g = -exp(A_log) * softplus(a + dt_bias)``
    (f32) and ``beta = sigmoid(b)`` (b's dtype), both ``[1, tokens, heads]``."""
    tokens, heads = a.shape
    g = torch.empty([1, tokens, heads], dtype=torch.float32, device=a.device)
    beta = torch.empty([1, tokens, heads], dtype=b.dtype, device=b.device)
    args = (A_log, a, b, dt_bias, g, beta)
    _call(_gdn_gating_kernel, ("gating", a.dtype, a.shape), args, ())
    return g, beta


def _first_max(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Maximum of every row and the smallest id that holds it. As torch.argmax,
    a NaN counts as the maximum."""
    top = torch.amax(x, dim=-1, keepdim=True)
    hit = (x == top) | (x != x)
    return top.squeeze(-1), torch.amin(torch.where(hit, ids, 2**31 - 1), dim=-1)


# The runner's greedy_sample (vllm_cpu/runner/01) with its buffers as
# arguments. A chunk of 4096 logits fits in L1 as f32, as it is read twice.
# Chunks of a row go to different threads: a step may have fewer rows than
# there are threads.
@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[4096], pid_type="persistent_blocked"),
)
def _greedy_argmax_kernel(
    logits: Tensor, top: Tensor, top_id: Tensor, out: Tensor
) -> None:
    rows, vocab = logits.shape
    chunk = hl.register_block_size(vocab)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        value, token = _first_max(logits[r, v].to(torch.float32), v.index[None, :])
        top[r, v.id] = value
        top_id[r, v.id] = token.to(torch.int32)
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        _, best = _first_max(top[r, :], top_id[r, :])
        out[r] = best.to(torch.int64)


# The kernel's chunk: the buffers have a column per chunk of this size, so the
# config's block size may not be smaller.
_GREEDY_CHUNK = 4096


def greedy_argmax(logits: Tensor) -> Tensor:
    """vLLM's ``greedy_argmax``: the first index of every row's maximum, int64."""
    rows, vocab = logits.shape
    chunks = (vocab + _GREEDY_CHUNK - 1) // _GREEDY_CHUNK
    # Filled so that entries no chunk writes lose: the kernel's chunk is its
    # block size, which other configs (and reference mode) change.
    top = torch.full([rows, chunks], -math.inf, device=logits.device)
    top_id = torch.full([rows, chunks], 2**31 - 1, dtype=torch.int32, device=logits.device)
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    args = (logits, top, top_id, out)
    _call(_greedy_argmax_kernel, ("greedy", logits.dtype, logits.shape), args, ())
    return out

"""Reductions on Helion's MLIR backend: matrix-vector products (gemv) and sums
over rows and columns, reductions over any dimension but the last, and sums of an
elementwise term of two tensors.

They read every element once. For a bf16 gemv that costs less than converting the
elements to f32, so whole AMX blocks go to AMX: the vector is broadcast over the
columns of one tile. The others are vector code, bound by the memory's bandwidth on
large inputs.
"""

from __future__ import annotations

from collections import OrderedDict
import functools
import math
import os
from typing import Callable

import helion
import helion.language as hl
from helion_mlir_backend import output_pool
import torch
from torch import Tensor

from .kernels import per_config
from .matmul import _prepared_call
from .matmul import identity_epilogue


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[32, 32]))
def _matvec_kernel(a: Tensor, x: Tensor) -> Tensor:
    """``a @ x`` of ``[M, K]`` and ``[K]``. Products accumulate per K lane, summed
    once at the end: a sum per K tile vectorizes across rows, reading A by
    columns."""
    m, k = a.shape
    block_k = hl.register_block_size(k)
    out = output_pool.empty([m], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, block_k], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = acc + a[tile_m, tile_k].float() * x[tile_k].float()[None, :]
        out[tile_m] = acc.sum(-1).to(a.dtype)
    return out


@per_config(backend="mlir")
def _matvec_amx_kernel(a: Tensor, x: Tensor) -> Tensor:
    """``a @ x`` of bf16 ``[M, K]`` and ``[K]`` on AMX tiles: a GEMM with ``x``
    repeated in all 16 columns of its second operand, so all columns of the
    accumulator are equal. Their average is one of them: scaling by a power of two
    first keeps it exact and in range."""
    m, k = a.shape
    k = hl.specialize(k)
    out = output_pool.empty([m], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, 16], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a_tile, x_tile = a[tile_m, tile_k], x[tile_k]
            a3 = a_tile.reshape(a_tile.size(0), a_tile.size(1) // 2, 2)
            x3 = x_tile.reshape(x_tile.size(0) // 2, 1, 2).expand(-1, 16, -1)
            acc = acc + torch.einsum("mcv,cnv->mn", a3, x3)
        out[tile_m] = (acc * 0.0625).sum(-1).to(a.dtype)
    return out


# K elements per chunk of _matvec_amx_kernel: the repeated vector is 16 times as
# large as the K elements it holds, 16 KiB here, and stays in L1 with its A tiles.
_MATVEC_K_CHUNK = 512
# Least recently used prepared calls, evicted past _MATVEC_CALLS_SIZE.
_MATVEC_CALLS: OrderedDict[tuple, Callable[[Tensor, Tensor], Tensor]] = OrderedDict()
_MATVEC_CALLS_SIZE = 64


@functools.cache
def _has_amx() -> bool:
    return bool(torch.cpu.get_capabilities().get("amx_bf16"))


def _matvec_kernel_of(m: int, k: int, dtype: torch.dtype) -> helion.Kernel:
    """The AMX kernel for a bf16 problem of whole AMX blocks (32 rows, 64 K) on a
    host with AMX, else the f32 one."""
    if dtype != torch.bfloat16 or m % 32 or k % 64 or not _has_amx():
        return _matvec_kernel
    chunk = next(c for c in (_MATVEC_K_CHUNK, 256, 128, 64) if k % c == 0)
    return _matvec_amx_kernel((32, chunk))


def _matvec_call(a: Tensor, b: Tensor) -> Callable[[Tensor, Tensor], Tensor]:
    """``matvec`` of operands like ``a`` ``[M, K]`` and ``b`` ``[K, 1]``, its host
    work done once where the backend has native calls."""
    m, k = a.shape
    kernel = _matvec_kernel_of(m, k, a.dtype)

    def general(a: Tensor, b: Tensor) -> Tensor:
        return kernel(a, b.reshape(k)).reshape(m, 1)

    if _prepared_call is None or not (a.is_contiguous() and b.is_contiguous()):
        return general
    args = (a, b.reshape(k))
    bound = kernel.bind(args)
    call = _prepared_call(
        bound, args, [0, 1], general, views=[None, (k, 1)], result_shape=(m, 1)
    )
    return general if call is None else call


def supports_matvec(a: Tensor, b: Tensor) -> bool:
    """Whether :func:`matvec` can handle this pair of operands."""
    if a.dtype != b.dtype or a.dtype not in (torch.float32, torch.bfloat16):
        return False
    if a.device.type != "cpu" or b.device.type != "cpu":
        return False
    if a.dim() != 2 or b.dim() != 2 or b.shape[1] != 1:
        return False
    return a.shape[1] == b.shape[0]


def matvec(a: Tensor, b: Tensor) -> Tensor:
    """``A @ b`` for ``A: [M, K]``, ``b: [K, 1]`` -> ``[M, 1]``.

    Raises ``ValueError`` if unsupported (see :func:`supports_matvec`) instead
    of silently falling back to eager PyTorch -- callers that need a fallback
    must check :func:`supports_matvec` themselves and choose one explicitly.
    """
    if not supports_matvec(a, b):
        raise ValueError(
            f"matvec() does not support these operands: a.shape={tuple(a.shape)} "
            f"a.dtype={a.dtype} a.device={a.device}, b.shape={tuple(b.shape)} "
            f"b.dtype={b.dtype} b.device={b.device}. b must be K-by-1, dtype must be "
            "float32 or bfloat16, both on cpu. Check supports_matvec() before "
            "calling, or use torch.matmul directly for unsupported cases."
        )
    key = (a.shape, a.dtype, a.is_contiguous(), b.is_contiguous())
    if (call := _MATVEC_CALLS.get(key)) is None:
        call = _MATVEC_CALLS[key] = _matvec_call(a, b)
        if len(_MATVEC_CALLS) > _MATVEC_CALLS_SIZE:
            _MATVEC_CALLS.popitem(last=False)
    else:
        _MATVEC_CALLS.move_to_end(key)
    return call(a, b)


def _row_tile(m: int, threads: int) -> int:
    """Rows per tile of a row reduction: every thread a tile, whole tiles only.
    A partial row tile reads its rows through a padded view of unknown strides,
    element by element, and building such a bf16 vector of more than 32 lanes
    aborts LLVM's x86 code generation (33x65 on 8 threads)."""
    rows = max(1, min(32, -(-m // threads)))
    return rows if m % rows == 0 else 1


@per_config(backend="mlir")
def _row_sum_kernel(x: Tensor, epilogue: Callable[[Tensor], Tensor]) -> Tensor:
    """``epilogue`` of the f32 row sums of ``[M, N]``, as ``[M, 1]``."""
    m, n = x.shape
    hl.specialize(n)
    block_n = hl.register_block_size(n)
    out = output_pool.empty((m, 1), dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc = acc + x[tile_m, tile_n].to(torch.float32)
        out[tile_m, :] = epilogue(acc.sum(-1, keepdim=True)).to(x.dtype)
    return out


# Least recently used bound kernels, evicted past _ROW_SUM_BOUND_SIZE.
_ROW_SUM_BOUND: OrderedDict[tuple, object] = OrderedDict()
_ROW_SUM_BOUND_SIZE = 64


def row_sum(
    x: Tensor, epilogue: Callable[[Tensor], Tensor] = identity_epilogue
) -> Tensor:
    """``epilogue(x.sum(1, keepdim=True))`` of a 2-D ``x``, summed in f32; rows
    split evenly over the threads."""
    if x.dim() != 2:
        raise ValueError(f"row_sum() expects a 2-D tensor, got {tuple(x.shape)}")
    m, n = map(int, x.shape)
    threads = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    # The column block is registered first.
    block_sizes = (min(n, 512), _row_tile(m, threads))
    x = x.contiguous()
    # The kernel bound once per shape, dtype and epilogue: binding per call
    # costs more host time than a small kernel itself.
    key = (block_sizes, m, n, x.dtype, x.device, epilogue)
    if (bound := _ROW_SUM_BOUND.get(key)) is None:
        bound = _row_sum_kernel(block_sizes).bind((x, epilogue))
        _ROW_SUM_BOUND[key] = bound
        if len(_ROW_SUM_BOUND) > _ROW_SUM_BOUND_SIZE:
            _ROW_SUM_BOUND.popitem(last=False)
    else:
        _ROW_SUM_BOUND.move_to_end(key)
    return bound(x, epilogue)


@per_config(backend="mlir")
def _column_sum_kernel(x: Tensor) -> Tensor:
    """The f32 sums of the columns of ``[M, N]``, as ``[N]``."""
    m, n = x.shape
    hl.specialize(m)
    block_m = hl.register_block_size(m)
    out = output_pool.empty((n,), dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([block_m, tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            acc = acc + x[tile_m, tile_n].to(torch.float32)
        out[tile_n] = acc.sum(0)
    return out


_COLUMN_SUM_BOUND: OrderedDict[tuple, object] = OrderedDict()


def column_sum(x: Tensor) -> Tensor:
    """``x.sum(0)`` of a 2-D ``x`` in f32; columns split evenly over the threads.
    One row needs no sum, and no kernel: a partial column tile of one bf16 row aborts
    LLVM's x86 code generation (1x577 on one thread)."""
    if x.dim() != 2:
        raise ValueError(f"column_sum() expects a 2-D tensor, got {tuple(x.shape)}")
    m, n = map(int, x.shape)
    if m == 1:
        # New memory, as the sum is, and +0.0 where the row has -0.0, as a sum has.
        return x[0].to(torch.float32) + 0.0
    threads = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    block_sizes = (min(m, 32), max(1, min(512, -(-n // threads))))
    x = x.contiguous()
    key = (block_sizes, m, n, x.dtype, x.device)
    if (bound := _COLUMN_SUM_BOUND.get(key)) is None:
        bound = _column_sum_kernel(block_sizes).bind((x,))
        _COLUMN_SUM_BOUND[key] = bound
        if len(_COLUMN_SUM_BOUND) > _ROW_SUM_BOUND_SIZE:
            _COLUMN_SUM_BOUND.popitem(last=False)
    else:
        _COLUMN_SUM_BOUND.move_to_end(key)
    return bound(x)


@per_config(backend="mlir")
def _row_dot_kernel(
    x: Tensor, v: Tensor, epilogue: Callable[[Tensor], Tensor]
) -> Tensor:
    """``epilogue`` of the f32 dot products of the rows of ``[M, N]`` with the
    f32 ``[N]``, as ``[M, 1]``."""
    m, n = x.shape
    hl.specialize(n)
    hl.specialize(v.size(0))
    block_n = hl.register_block_size(n)
    out = output_pool.empty((m, 1), dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc = acc + x[tile_m, tile_n].to(torch.float32) * v[tile_n][None, :]
        out[tile_m, :] = epilogue(acc.sum(-1, keepdim=True)).to(x.dtype)
    return out


_ROW_DOT_BOUND: OrderedDict[tuple, object] = OrderedDict()


def row_dot(
    x: Tensor, v: Tensor, epilogue: Callable[[Tensor], Tensor] = identity_epilogue
) -> Tensor:
    """``epilogue(x @ v)`` of a 2-D ``x`` and an f32 ``[N]``, in f32 and rounded
    once, as ``[M, 1]``; rows split evenly over the threads. Reads each element
    of ``x`` once, so its speed is ``x``'s bandwidth."""
    if x.dim() != 2 or v.dim() != 1 or x.shape[1] != v.shape[0]:
        raise ValueError(
            f"row_dot() expects [M, N] and [N], got {tuple(x.shape)}, {tuple(v.shape)}"
        )
    if v.dtype != torch.float32:
        raise ValueError(f"row_dot() expects an f32 vector, got {v.dtype}")
    m, n = map(int, x.shape)
    threads = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    block_sizes = (min(n, 512), _row_tile(m, threads))
    x = x.contiguous()
    key = (block_sizes, m, n, x.dtype, x.device, epilogue)
    if (bound := _ROW_DOT_BOUND.get(key)) is None:
        bound = _row_dot_kernel(block_sizes).bind((x, v, epilogue))
        _ROW_DOT_BOUND[key] = bound
        if len(_ROW_DOT_BOUND) > _ROW_SUM_BOUND_SIZE:
            _ROW_DOT_BOUND.popitem(last=False)
    else:
        _ROW_DOT_BOUND.move_to_end(key)
    return bound(x, v, epilogue)


# Columns per tile: the running values of a tile stay in L1.
_REDUCE_COLUMNS = 4096
# Rows per f32 running sum. The groups' sums are added in f64, so the rounding
# error doesn't grow with the number of rows.
_REDUCE_GROUP = 32


def _sum_rows(x: Tensor) -> Tensor:
    return x.sum(1)


def _amax_rows(x: Tensor) -> Tensor:
    return x.amax(1)


def _amin_rows(x: Tensor) -> Tensor:
    return x.amin(1)


@per_config(backend="mlir")
def _reduce_middle_kernel(
    x: Tensor,
    parts: hl.constexpr,
    rows: hl.constexpr,
    chain: hl.constexpr,
    reduce_rows: Callable[[Tensor], Tensor],
    combine: Callable[[Tensor, Tensor], Tensor],
    unit: hl.constexpr,
    divisor: hl.constexpr,
) -> Tensor:
    """``[B, M, N]`` reduced over M, over ``divisor``, as ``[B, N]``. Each batch
    entry is split into ``parts`` of ``rows`` rows for the threads, and a part into
    groups of ``chain`` rows, reduced in f32 and combined in f64."""
    b, m, n = x.shape
    hl.specialize(m)
    hl.specialize(n)
    partial = torch.empty([b, parts, n], dtype=torch.float64, device=x.device)
    out = output_pool.empty([b, n], dtype=x.dtype, device=x.device)
    block_n = hl.register_block_size(n)
    for tile_b, tile_p, tile_n in hl.tile([b, parts, n], block_size=[1, 1, block_n]):
        acc = hl.full([tile_b, tile_n], unit, dtype=torch.float64)
        begin = tile_p.begin * rows
        end = min(begin + rows, m)
        for group in hl.grid((rows + chain - 1) // chain):
            start = begin + group * chain
            inner = hl.full([tile_b, tile_n], unit, dtype=torch.float32)
            for i in hl.grid(start, min(start + chain, end)):
                inner = combine(inner, x[tile_b, i, tile_n].to(torch.float32))
            acc = combine(acc, inner.to(torch.float64))
        partial[tile_b, tile_p, tile_n] = acc[:, None, :]
    hl.barrier()
    for tile_b, tile_n in hl.tile([b, n]):
        total = reduce_rows(partial[tile_b, :, tile_n])
        out[tile_b, tile_n] = (total / divisor).to(x.dtype)
    return out


def _takes(
    v: Tensor, best: Tensor, better: Callable[[Tensor, Tensor], Tensor]
) -> Tensor:
    """1 where ``v`` replaces ``best``: it is better, or the first NaN. i32, as a
    boolean tile with two users goes through memory one element at a time; so
    the two users also compare it differently (``!= 0``, ``> 0``)."""
    take = (better(v, best) | (v != v)) & (best == best)
    return torch.where(take, 1, 0).to(torch.int32)


@per_config(backend="mlir")
def _arg_middle_kernel(
    x: Tensor,
    parts: hl.constexpr,
    rows: hl.constexpr,
    better: Callable[[Tensor, Tensor], Tensor],
    unit: hl.constexpr,
) -> Tensor:
    """Over M of ``[B, M, N]``, the first row of the best value per column, or of
    the first NaN, as i64 ``[B, N]``; split like :func:`_reduce_middle_kernel`."""
    b, m, n = x.shape
    hl.specialize(m)
    hl.specialize(n)
    best_part = torch.empty([b, parts, n], dtype=torch.float32, device=x.device)
    row_part = torch.empty([b, parts, n], dtype=torch.int32, device=x.device)
    out = output_pool.empty([b, n], dtype=torch.int64, device=x.device)
    block_n = hl.register_block_size(n)
    for tile_b, tile_p, tile_n in hl.tile([b, parts, n], block_size=[1, 1, block_n]):
        begin = tile_p.begin * rows
        best = hl.full([tile_b, tile_n], unit, dtype=torch.float32)
        row = hl.zeros([tile_b, tile_n], dtype=torch.int32)
        for i in hl.grid(min(rows, m - begin)):
            v = x[tile_b, begin + i, tile_n].to(torch.float32)
            take = _takes(v, best, better)
            best = torch.where(take != 0, v, best)
            row = torch.where(take > 0, i, row)
        best_part[tile_b, tile_p, tile_n] = best[:, None, :]
        row_part[tile_b, tile_p, tile_n] = (row + begin)[:, None, :]
    hl.barrier()
    for tile_b, tile_n in hl.tile([b, n]):
        best = best_part[tile_b, 0, tile_n]
        row = row_part[tile_b, 0, tile_n]
        for i in hl.grid(1, parts):
            v = best_part[tile_b, i, tile_n]
            take = _takes(v, best, better)
            best = torch.where(take != 0, v, best)
            row = torch.where(take > 0, row_part[tile_b, i, tile_n], row)
        out[tile_b, tile_n] = row.to(torch.int64)
    return out


def _split(b: int, m: int) -> tuple[int, int]:
    """Parts per batch entry, and rows per part, for reductions over M of
    ``[B, M, N]``: every thread gets the same number of parts, of at least 8 rows."""
    threads = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    parts = 1 if b >= 4 * threads else threads // math.gcd(b, threads)
    rows = -(-m // min(parts, max(1, m // 8)))
    return -(-m // rows), rows


# Per reduction: over the parts, of two values, the start value.
_REDUCTIONS = {
    "sum": (_sum_rows, torch.add, 0.0),
    "mean": (_sum_rows, torch.add, 0.0),
    "amax": (_amax_rows, torch.maximum, -math.inf),
    "amin": (_amin_rows, torch.minimum, math.inf),
}
_ARG_REDUCTIONS = {"argmax": (torch.gt, -math.inf), "argmin": (torch.lt, math.inf)}


def supports_reduce_dim(x: Tensor, dim: int) -> bool:
    """Whether :func:`reduce_dim` can reduce ``x`` over ``dim``: a non-empty f32 or
    bf16 CPU tensor with elements after ``dim``, which the kernels vectorize over."""
    return (
        x.device.type == "cpu"
        and x.dtype in (torch.float32, torch.bfloat16)
        and x.numel() > 0
        and -x.dim() <= dim < x.dim()
        and math.prod(x.shape[dim % x.dim() + 1 :]) > 1
    )


def reduce_dim(x: Tensor, dim: int, kind: str, *, keepdim: bool = False) -> Tensor:
    """``sum``, ``mean``, ``amax``, ``amin``, ``argmax`` or ``argmin`` of ``x`` over
    ``dim``. NaN, and the first of equal values, win as in torch."""
    if not supports_reduce_dim(x, dim):
        raise ValueError(
            f"reduce_dim() does not support dim {dim} of {tuple(x.shape)} {x.dtype} "
            f"on {x.device}; check supports_reduce_dim() first"
        )
    dim %= x.dim()
    m = x.shape[dim]
    outer, inner = x.shape[:dim], x.shape[dim + 1 :]
    b, n = math.prod(outer), math.prod(inner)
    parts, rows = _split(b, m)
    columns = min(n, _REDUCE_COLUMNS)
    x3 = x.contiguous().view(b, m, n)
    split = (hl.constexpr(parts), hl.constexpr(rows))
    block_sizes = (columns, 1, columns)
    if kind in _ARG_REDUCTIONS:
        better, unit = _ARG_REDUCTIONS[kind]
        kernel = _arg_middle_kernel(block_sizes)
        out = kernel(x3, *split, better, hl.constexpr(unit))
    else:
        over_parts, combine, unit = _REDUCTIONS[kind]
        divisor = float(m) if kind == "mean" else 1.0
        kernel = _reduce_middle_kernel(block_sizes)
        out = kernel(
            x3,
            *split,
            hl.constexpr(_REDUCE_GROUP),
            over_parts,
            combine,
            hl.constexpr(unit),
            hl.constexpr(divisor),
        )
    return out.view(*outer, *((1,) if keepdim else ()), *inner)


# Lanes of a running sum: 16 registers, enough to hide the latency of an add.
_MEAN_LANES = 256


@helion.kernel(backend="mlir", config=helion.Config(block_sizes=[_MEAN_LANES]))
def _pair_sum_kernel(
    a: Tensor,
    b: Tensor,
    term: Callable[[Tensor, Tensor], Tensor],
    chunks: hl.constexpr,
    size: hl.constexpr,
    divisor: hl.constexpr,
) -> Tensor:
    """The f32 sum of ``term(a, b)`` over two ``[N]``, over ``divisor``, as ``[1]``:
    a running sum per lane of a chunk of ``size`` elements, then the chunks in f64."""
    (n,) = a.shape
    hl.specialize(n)
    lanes = hl.register_block_size(size)
    partial = torch.empty([chunks], dtype=torch.float32, device=a.device)
    out = torch.empty([1], dtype=a.dtype, device=a.device)
    for chunk in hl.grid(chunks):
        acc = hl.zeros([lanes], dtype=torch.float32)
        end = min((chunk + 1) * size, n)
        for tile in hl.tile(chunk * size, end, block_size=lanes):
            acc = acc + term(a[tile].to(torch.float32), b[tile].to(torch.float32))
        partial[chunk] = acc.sum()
    hl.barrier()
    for i in hl.grid(1):
        total = partial[:].to(torch.float64).sum()
        out[i] = (total / divisor).to(a.dtype)
    return out


def supports_pair_sum(a: Tensor, b: Tensor) -> bool:
    """Whether :func:`pair_sum` can handle this pair: non-empty f32 or bf16 CPU
    tensors of one shape and dtype."""
    return (
        a.device.type == "cpu"
        and b.device.type == "cpu"
        and a.dtype == b.dtype
        and a.dtype in (torch.float32, torch.bfloat16)
        and a.shape == b.shape
        and a.numel() > 0
    )


def pair_sum(
    a: Tensor,
    b: Tensor,
    term: Callable[[Tensor, Tensor], Tensor],
    divisor: float = 1.0,
) -> Tensor:
    """``term(a, b).sum() / divisor`` as a 0-d tensor. ``term`` is elementwise and
    gets f32 tiles."""
    if not supports_pair_sum(a, b):
        raise ValueError(
            f"pair_sum() does not support {tuple(a.shape)} {a.dtype} and "
            f"{tuple(b.shape)} {b.dtype}; check supports_pair_sum() first"
        )
    n = a.numel()
    threads = int(os.environ.get("OMP_NUM_THREADS", torch.get_num_threads()))
    # Sixteen chunks per thread balance the load; at most 32K elements each keep
    # the running sums short.
    size = min(32768, max(_MEAN_LANES, -(-n // (16 * threads))))
    size = -(-size // _MEAN_LANES) * _MEAN_LANES
    return _pair_sum_kernel(
        a.contiguous().view(n),
        b.contiguous().view(n),
        term,
        hl.constexpr(-(-n // size)),
        hl.constexpr(size),
        hl.constexpr(float(divisor)),
    ).view(())

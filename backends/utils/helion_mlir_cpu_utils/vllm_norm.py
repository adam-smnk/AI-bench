"""Helion MLIR CPU kernels with the interfaces of vLLM's RMSNorm IR ops
(``vllm/ir/ops/layernorm.py``): ``rms_norm(x, weight, epsilon, variance_size)``
and ``fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size)``, and of
``GemmaRMSNorm.forward_native`` (weight used as ``1 + w``). On x86, vLLM runs
these as ``forward_native`` under Inductor; these kernels replace that region.

Math in f32 as vLLM's native: the row's mean square in f32, then
``x * rsqrt(ms + eps) * w`` rounded once to the input dtype (vLLM's eager native
rounds the normalized row to the weight's dtype before the multiply when the
weight is bf16; one rounding is closer to fp64). ``fused_add_rms_norm`` returns
the sum ``x + x_residual`` rounded to the input dtype, as vLLM's native, and new
tensors (the IR op's default overload is functional). Inputs: rank >= 1, the
last dim normalized; dtypes bf16, f16 and f32 (the weight in any of them);
other strides go through a dense copy.

Calls (``vllm_prepared``): one compile and one native prepared call per form
(op, dtype, hidden size, weight dtype, eps, Gemma), for any number of rows
(tokens): the row count is a runtime size of the kernels. Calls of the form
take it, with x, residual, weight and the outputs varying, and anything it
refuses takes the checked path. Outputs are fresh tensors per
call, so calls take no lock. A missing weight stands for ones (one kept
tensor per hidden size)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import constant

_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


# RMSNorm: the token count (rows) is a runtime size, so one compile serves
# every batch; the hidden size is fixed with hl.specialize (part of Helion's
# key). The output is the kernel's own, so x is the only tensor with the row
# count (a caller's out would be a size of its own: every tile's store
# clamped to it). Rows are chunks (the grid), each walked a row at a time.
@per_config(backend="mlir", static_shapes=False)
def _rms_norm_rows_kernel(
    x: Tensor, weight: Tensor, eps: hl.constexpr, plus_one: hl.constexpr
) -> Tensor:
    rows, hidden = x.shape
    hl.specialize(hidden)
    hl.specialize(weight.size(0))
    out = torch.empty_like(x)
    for chunk in hl.tile(rows):
        for tile in hl.tile(chunk.begin, chunk.end):
            v = x[tile, :].to(torch.float32)
            v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
            w = weight[:].to(torch.float32)
            if plus_one:
                w = w + 1.0
            out[tile, :] = (v * w).to(out.dtype)
    return out


# Fused add: x, residual and both outputs share the row count; the ties
# (torch._check in the loop) make it one size, so no tile is clamped or
# padded per tensor; every prepared call checks them.
@per_config(backend="mlir", static_shapes=False)
def _add_rms_norm_rows_kernel(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    out: Tensor,
    total: Tensor,
    eps: hl.constexpr,
    plus_one: hl.constexpr,
) -> None:
    rows, hidden = x.shape
    hl.specialize(hidden)
    hl.specialize(residual.size(1))
    hl.specialize(weight.size(0))
    hl.specialize(out.size(1))
    hl.specialize(total.size(1))
    for tile in hl.tile(rows):
        torch._check(residual.size(0) == rows)
        torch._check(out.size(0) == rows)
        torch._check(total.size(0) == rows)
        v = x[tile, :].to(torch.float32) + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(total.dtype)
        v = v * torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        w = weight[:].to(torch.float32)
        if plus_one:
            w = w + 1.0
        out[tile, :] = (v * w).to(out.dtype)


# Rows per chunk of the runtime-rows kernel: about this many elements (a
# call of one chunk runs on the calling thread: no parallel region, whose
# start and join cost more than such small work).
_CHUNK_ELEMENTS = 16384


def _chunk_rows(hidden: int) -> tuple[int, int]:
    """(rows per chunk, rows per tile): the same for every token count."""
    chunk = max(1, _CHUNK_ELEMENTS // max(hidden, 1))
    return 1 << (chunk.bit_length() - 1), 1


# Fused add: a flat grid of one-row tiles (its four tensors per row keep the
# threads busy at fewer rows than the chunks of RMSNorm alone would).
_ADD_TILES = (1,)

_CALLS = Prepared()


def _check(x: Tensor, weight: Tensor | None, variance_size: int | None) -> None:
    if variance_size is not None:
        raise NotImplementedError("variance_size is not supported")
    if not isinstance(x, Tensor) or x.device.type != "cpu" or x.dim() < 1:
        raise ArgumentError("x: a CPU tensor of rank >= 1")
    if x.dtype not in _DTYPES:
        raise TypeError(f"dtype {x.dtype} not supported ({_DTYPES})")
    if weight is not None:
        if (
            not isinstance(weight, Tensor)
            or weight.dim() != 1
            or weight.shape[0] != x.shape[-1]
        ):
            raise ArgumentError(
                f"weight shape {tuple(weight.shape)} vs hidden {x.shape[-1]}"
            )
        if weight.dtype not in _DTYPES or weight.device.type != "cpu":
            raise TypeError(f"weight dtype {weight.dtype} not supported")


def _supported(x, weight, variance_size) -> bool:
    try:
        _check(x, weight, variance_size)
    except (NotImplementedError, TypeError, ValueError):
        return False
    return True


def rms_norm_supports_args(x, weight, epsilon, variance_size=None) -> bool:
    """For ``ir.ops.rms_norm.register_impl(supports_args=...)``."""
    return _supported(x, weight, variance_size)


def fused_add_rms_norm_supports_args(
    x, x_residual, weight, epsilon, variance_size=None
) -> bool:
    """For ``ir.ops.fused_add_rms_norm.register_impl(supports_args=...)``."""
    return (
        _supported(x, weight, variance_size)
        and isinstance(x_residual, Tensor)
        and x_residual.shape == x.shape
        and x_residual.dtype == x.dtype
    )


# The last form each fast path used (one tuple, replaced whole): x dtype, width, weight
# dtype, epsilon, plus_one, entry.
_RMS_LAST: tuple = (None,) * 6
_ADD_LAST: tuple = (None,) * 6


def _ones(hidden: int) -> Tensor:
    """The weight a missing one stands for."""
    return constant(
        ("rms_norm_ones", hidden), lambda: torch.ones(hidden, dtype=torch.float32)
    )


def _weight(weight: Tensor | None, hidden: int) -> Tensor:
    return _ones(hidden) if weight is None else as_dense(weight)


def rms_norm_form(x_dtype, hidden: int, weight: Tensor, epsilon: float):
    """The :class:`~.vllm_prepared.Form` of :func:`rms_norm` of 2-D rows with
    ``weight``, any rows: args ``("x", weight)``, a new result. None before a
    first call."""
    from .vllm_prepared import Form

    entry = _CALLS.get(("rms", x_dtype, hidden, weight.dtype, epsilon, False))
    if entry is None or not entry.native:
        return None
    return Form(
        ("rms_norm", hidden, epsilon, id(entry)),
        entry.call,
        ("x", as_dense(weight)),
        (),
        lambda x, weight: rms_norm(x, weight, epsilon),
    )


def fused_add_rms_norm_form(x_dtype, hidden: int, weight: Tensor, epsilon: float):
    """The :class:`~.vllm_prepared.Form` of :func:`fused_add_rms_norm` of 2-D
    rows with ``weight``, any rows: args ``("x", "residual", weight, "out",
    "total")``, written into ``out`` and ``total``. None before a first call."""
    from .vllm_prepared import Form

    entry = _CALLS.get(("add", x_dtype, hidden, weight.dtype, epsilon, False))
    if entry is None or not entry.native:
        return None

    def fallback(x, residual, weight, out, total):
        made = fused_add_rms_norm(x, residual, weight, epsilon)
        out.copy_(made[0])
        total.copy_(made[1])

    return Form(
        ("fused_add_rms_norm", hidden, epsilon, id(entry)),
        entry.call,
        ("x", "residual", as_dense(weight), "out", "total"),
        ("out", "total"),
        fallback,
    )


def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    """vLLM's ``ir.ops.rms_norm`` (same signature, as its registration requires)."""
    return _rms(x, weight, epsilon, variance_size, False)


def _rms(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    if variance_size is None and isinstance(x, Tensor) and x.dim() and x.numel():
        global _RMS_LAST
        last = _RMS_LAST
        hidden = x.shape[-1]
        wdt = None if weight is None else weight.dtype
        if (
            x.dtype is last[0]
            and hidden == last[1]
            and wdt is last[2]
            and epsilon == last[3]
            and plus_one is last[4]
        ):
            entry = last[5]
        else:
            entry = _CALLS.get(("rms", x.dtype, hidden, wdt, epsilon, plus_one))
            if entry is not None:
                _RMS_LAST = (x.dtype, hidden, wdt, epsilon, plus_one, entry)
        if entry is not None:
            w = _ones(hidden) if weight is None else weight
            if x.dim() == 2:
                out = entry.call(x, w)
            else:  # the rows' 2-D view (a copy for other strides)
                out = entry.call(x.reshape(-1, hidden), w)
            if out is not REFUSED:
                return out if x.dim() == 2 else out.view(x.shape)
    return _rms_checked(x, weight, epsilon, variance_size, plus_one)


def _rms_checked(x, weight, epsilon, variance_size, plus_one) -> Tensor:
    _check(x, weight, variance_size)
    shape, hidden = x.shape, x.shape[-1]
    if x.numel() == 0:
        return torch.empty(shape, dtype=x.dtype)
    x2 = as_dense(x).view(-1, hidden)
    w = _weight(weight, hidden)
    kernel = _rms_norm_rows_kernel(_chunk_rows(hidden))
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    key = (
        "rms",
        x.dtype,
        hidden,
        weight.dtype if weight is not None else None,
        epsilon,
        plus_one,
    )
    # One entry per form (any row count), primed with rows of its own.
    prime = (torch.zeros(PRIME_ROWS, hidden, dtype=x.dtype), w)
    entry = _CALLS.prepare(key, kernel, prime, bound)
    return entry.run(x2, w).view(shape)


def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    """vLLM's ``ir.ops.fused_add_rms_norm`` (functional overload): returns
    ``(rms_norm(x + x_residual), x + x_residual)`` as new tensors."""
    return _add(x, x_residual, weight, epsilon, variance_size, False)


def _add_key(x, weight, epsilon, plus_one) -> tuple:
    """A form: the token count is not part of it."""
    w = None if weight is None else weight.dtype
    return ("add", x.dtype, x.shape[-1], w, epsilon, plus_one)


def _add(x, x_residual, weight, epsilon, variance_size, plus_one):
    if (
        variance_size is None
        and isinstance(x, Tensor)
        and isinstance(x_residual, Tensor)
        and x.dim()
        and x.numel()
        and x_residual.shape == x.shape
    ):
        # The layers call with one form: the last one's entry is found by comparisons
        # (dtype, width, weight dtype and the bound constants) instead of a key.
        global _ADD_LAST
        last = _ADD_LAST
        hidden = x.shape[-1]
        wdt = None if weight is None else weight.dtype
        if (
            x.dtype is last[0]
            and hidden == last[1]
            and wdt is last[2]
            and epsilon == last[3]
            and plus_one is last[4]
        ):
            entry = last[5]
        else:
            entry = _CALLS.get(_add_key(x, weight, epsilon, plus_one))
            if entry is not None:
                _ADD_LAST = (x.dtype, hidden, wdt, epsilon, plus_one, entry)
        if entry is not None:
            # (Cheaper per call than torch.empty(shape) or new_empty; dense, as the
            # rows' views below need, whatever x's layout.)
            out = torch.empty_like(x, memory_format=torch.contiguous_format)
            total = torch.empty_like(x, memory_format=torch.contiguous_format)
            w = _ones(hidden) if weight is None else weight
            if x.dim() == 2:
                done = entry.call(x, x_residual, w, out, total)
            else:  # the rows' 2-D views (copies for other strides)
                done = entry.call(
                    x.reshape(-1, hidden),
                    x_residual.reshape(-1, hidden),
                    w,
                    out.view(-1, hidden),
                    total.view(-1, hidden),
                )
            if done is not REFUSED:
                return out, total
    return _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one)


def _add_checked(x, x_residual, weight, epsilon, variance_size, plus_one):
    _check(x, weight, variance_size)
    if (
        not isinstance(x_residual, Tensor)
        or x_residual.shape != x.shape
        or x_residual.dtype != x.dtype
        or x_residual.device.type != "cpu"
    ):
        raise ArgumentError("x_residual must match x in shape, dtype and device")
    shape, hidden = x.shape, x.shape[-1]
    out = torch.empty(shape, dtype=x.dtype)
    total = torch.empty(shape, dtype=x.dtype)
    if out.numel() == 0:
        return out, total
    x2 = as_dense(x).view(-1, hidden)
    r2 = as_dense(x_residual).view(-1, hidden)
    if x2.untyped_storage().data_ptr() == r2.untyped_storage().data_ptr():
        r2 = r2.clone()  # the same memory twice: distinct tensors only
    w = _weight(weight, hidden)
    kernel = _add_rms_norm_rows_kernel(_ADD_TILES)
    bound = (hl.constexpr(float(epsilon)), hl.constexpr(bool(plus_one)))
    # One entry per form (any row count), primed with rows of its own.
    prime = (
        torch.zeros(PRIME_ROWS, hidden, dtype=x.dtype),
        torch.zeros(PRIME_ROWS, hidden, dtype=x.dtype),
        w,
        torch.empty(PRIME_ROWS, hidden, dtype=x.dtype),
        torch.empty(PRIME_ROWS, hidden, dtype=x.dtype),
    )
    entry = _CALLS.prepare(_add_key(x, weight, epsilon, plus_one), kernel, prime, bound)
    entry.run(x2, r2, w, out.view(-1, hidden), total.view(-1, hidden))
    return out, total


def gemma_rms_norm(x: Tensor, weight: Tensor, epsilon: float) -> Tensor:
    """``GemmaRMSNorm.forward_native(x)``: weight is the learned offset w."""
    return _rms(x, weight, epsilon, None, True)


def gemma_fused_add_rms_norm(
    x: Tensor, residual: Tensor, weight: Tensor, epsilon: float
) -> tuple[Tensor, Tensor]:
    """``GemmaRMSNorm.forward_native(x, residual)``."""
    return _add(x, residual, weight, epsilon, None, True)

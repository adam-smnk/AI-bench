"""Helion MLIR CPU kernel for vLLM's token embedding (``F.embedding(ids,
weight)``, ``VocabParallelEmbedding`` at tp=1) and Gemma's scaled form
(``embedding * normalizer``, the normalizer a scalar in the model dtype).
Rows of ``weight`` gathered at ``ids`` read from a tensor; the scale in f32,
one rounding. dtypes: bf16 and f32 tables (f16 is refused), int64 or int32
ids. Ids are checked to be in ``[0, vocab)`` on every call: vLLM's paths
raise for out-of-range ids (eager and Inductor alike)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import is_dense

_DTYPES = (torch.bfloat16, torch.float32)


@per_config(backend="mlir")
def _embed_kernel(
    ids: Tensor, weight: Tensor, scale: Tensor, out: Tensor, scaled: hl.constexpr
) -> None:
    tokens = ids.shape[0]
    hidden = weight.shape[1]
    for t, h in hl.tile([tokens, hidden]):
        row = weight[ids[t], h]
        if scaled:
            out[t, h] = (row.to(torch.float32) * scale[0].to(torch.float32)).to(
                out.dtype
            )
        else:
            out[t, h] = row


# Up to this many output elements, one tile: no parallel region, whose start
# costs more than such small work.
_ONE_TILE_ELEMENTS = 16384


def _tiles(tokens: int, hidden: int) -> tuple[int, int]:
    """Row slices of 512 elements; up to ``_ONE_TILE_ELEMENTS``, one tile."""
    if tokens * hidden <= _ONE_TILE_ELEMENTS:
        return (
            1 << max(0, tokens - 1).bit_length(),
            1 << max(0, hidden - 1).bit_length(),
        )
    return (1, 512)


_CALLS = Prepared()


def _one(dtype: torch.dtype) -> Tensor:
    """The scale's stand-in without one (not read)."""
    return constant(("embed_one", dtype), lambda: torch.ones(1, dtype=dtype))


def embedding(ids: Tensor, weight: Tensor, scale: Tensor | None = None) -> Tensor:
    """``F.embedding(ids, weight)`` (times ``scale``, one element of weight's
    dtype, if given) for 1-D ids. Ids out of ``[0, vocab)`` raise IndexError.
    The first call of a form (ids dtype and count, weight shape and dtype,
    scale shape) with dense tensors records a native prepared call; later
    calls take it (ids, weight, scale and the output vary; refusals take the
    checked path)."""
    if isinstance(ids, Tensor) and isinstance(weight, Tensor):
        key = (
            ids.dtype,
            tuple(ids.shape),
            weight.dtype,
            tuple(weight.shape),
            None if scale is None else tuple(scale.shape),
        )
        entry = _CALLS.get(key)
        if entry is not None:
            check_index_range("ids", ids, weight.shape[0])
            out = torch.empty((ids.shape[0], weight.shape[1]), dtype=weight.dtype)
            if (
                entry.call(
                    ids, weight, _one(weight.dtype) if scale is None else scale, out
                )
                is not REFUSED
            ):
                return out
    else:
        key = None
    return _embedding_checked(ids, weight, scale, key)


def _embedding_checked(ids, weight, scale, key):
    if (
        not isinstance(ids, Tensor)
        or ids.dim() != 1
        or ids.dtype not in (torch.int64, torch.int32)
    ):
        raise ArgumentError("ids: 1-D int64/int32")
    if (
        not isinstance(weight, Tensor)
        or weight.dim() != 2
        or weight.dtype not in _DTYPES
    ):
        raise ArgumentError("weight: 2-D bf16/f32")
    if ids.device.type != "cpu" or weight.device.type != "cpu":
        raise ArgumentError("CPU tensors only")
    if scale is not None and (
        not isinstance(scale, Tensor)
        or scale.numel() != 1
        or scale.dtype != weight.dtype
    ):
        raise ArgumentError("scale: one element of weight's dtype")
    tokens, hidden = ids.shape[0], weight.shape[1]
    out = torch.empty((tokens, hidden), dtype=weight.dtype)
    if tokens == 0 or hidden == 0:
        return out
    check_index_range("ids", ids, weight.shape[0])
    s = as_dense(scale).reshape(1) if scale is not None else _one(weight.dtype)
    args = (as_dense(ids), as_dense(weight), s, out)
    bound = (hl.constexpr(scale is not None),)
    plannable = (
        key is not None
        and is_dense(ids)
        and is_dense(weight)
        and (scale is None or is_dense(scale))
    )
    views = [None, None, tuple(scale.shape) if scale is not None else None, None]
    _CALLS.run(
        key,
        _embed_kernel(_tiles(tokens, hidden)),
        args,
        bound,
        plannable=plannable,
        views=views,
    )
    return out

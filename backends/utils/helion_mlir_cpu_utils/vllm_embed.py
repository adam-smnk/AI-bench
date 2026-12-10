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
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import ArgumentError
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import check_index_range
from .vllm_prepared import constant
from .vllm_prepared import is_dense

_DTYPES = (torch.bfloat16, torch.float32)


# The token count is a runtime size, so one compile serves every batch; the
# table's sizes are fixed with hl.specialize (part of Helion's key). The
# output is the kernel's own, so ids is the only tensor with the token count
# (a caller's out would be a size of its own: every store clamped to it).
# Tokens are chunks (the grid), each walked a token at a time.
@per_config(backend="mlir", static_shapes=False)
def _embed_kernel(
    ids: Tensor, weight: Tensor, scale: Tensor, scaled: hl.constexpr
) -> Tensor:
    tokens = ids.shape[0]
    hl.specialize(weight.size(0))
    hidden = hl.specialize(weight.size(1))
    hl.specialize(scale.size(0))
    out = torch.empty([tokens, hidden], dtype=weight.dtype, device=weight.device)
    for chunk in hl.tile(tokens):
        for t, h in hl.tile([chunk.begin, 0], [chunk.end, hidden]):
            row = weight[ids[t], h]
            if scaled:
                out[t, h] = (row.to(torch.float32) * scale[0].to(torch.float32)).to(
                    out.dtype
                )
            else:
                out[t, h] = row
    return out


# Tokens per chunk: about this many elements (a call of one chunk runs on the
# calling thread: no parallel region, whose start costs more than such small
# work).
_CHUNK_ELEMENTS = 16384


def _tiles(hidden: int) -> tuple[int, int, int]:
    """(tokens per chunk, tokens per tile, columns per tile): the same for
    every token count."""
    chunk = max(1, _CHUNK_ELEMENTS // max(hidden, 1))
    return 1 << (chunk.bit_length() - 1), 1, 1 << max(0, hidden - 1).bit_length()


_CALLS = Prepared()


def _one(dtype: torch.dtype) -> Tensor:
    """The scale's stand-in without one (not read)."""
    return constant(("embed_one", dtype), lambda: torch.ones(1, dtype=dtype))


def embedding(ids: Tensor, weight: Tensor, scale: Tensor | None = None) -> Tensor:
    """``F.embedding(ids, weight)`` (times ``scale``, one element of weight's
    dtype, if given) for 1-D ids. Ids out of ``[0, vocab)`` raise IndexError.
    One prepared native call per form (ids dtype, weight shape and dtype,
    scale shape), for any token count (ids, weight, scale vary; refusals
    take the checked path)."""
    if (
        isinstance(ids, Tensor)
        and isinstance(weight, Tensor)
        and ids.dim() == 1
        and ids.numel()
        and weight.dim() == 2
    ):
        entry = _CALLS.get(_key(ids, weight, scale))
        if entry is not None:
            check_index_range("ids", ids, weight.shape[0])
            out = entry.call(
                ids, weight, _one(weight.dtype) if scale is None else scale
            )
            if out is not REFUSED:
                return out
    return _embedding_checked(ids, weight, scale)


def _key(ids: Tensor, weight: Tensor, scale: Tensor | None) -> tuple:
    """A form: the token count is not part of it."""
    return (
        ids.dtype,
        weight.dtype,
        tuple(weight.shape),
        None if scale is None else tuple(scale.shape),
    )


def _embedding_checked(ids, weight, scale):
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
    if tokens == 0 or hidden == 0:
        return torch.empty((tokens, hidden), dtype=weight.dtype)
    check_index_range("ids", ids, weight.shape[0])
    s = as_dense(scale).reshape(1) if scale is not None else _one(weight.dtype)
    w = as_dense(weight)
    kernel = _embed_kernel(_tiles(hidden))
    bound = (hl.constexpr(scale is not None),)
    entry = _CALLS.get(_key(ids, weight, scale))
    if entry is None and is_dense(weight) and (scale is None or is_dense(scale)):
        # One entry per form (any token count), primed with ids of its own;
        # the caller's scale stands for its [1] view.
        prime = (torch.zeros(PRIME_ROWS, dtype=ids.dtype), w, s)
        views = [None, None, tuple(scale.shape) if scale is not None else None]
        entry = _CALLS.prepare(
            _key(ids, weight, scale), kernel, prime, bound, views=views
        )
    if entry is not None:
        out = entry.call(as_dense(ids), w, s if scale is None else scale)
        if out is not REFUSED:
            return out
    return kernel(as_dense(ids), w, s, *bound)

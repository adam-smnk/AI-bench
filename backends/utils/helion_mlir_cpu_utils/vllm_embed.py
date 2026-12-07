"""Helion MLIR CPU kernel for vLLM's token embedding (``F.embedding(ids,
weight)``, ``VocabParallelEmbedding`` at tp=1) and Gemma's scaled form
(``embedding * normalizer``, the normalizer a scalar in the model dtype).
Rows of ``weight`` gathered at ``ids`` read from a tensor; the scale in f32,
one rounding. Ids must be in ``[0, vocab)`` (not checked per call, as
``F.embedding`` under Inductor without asserts)."""

from __future__ import annotations

import threading

import helion.language as hl
import helion_mlir_backend
import torch
from torch import Tensor

from .kernels import per_config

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
            out[t, h] = (row.to(torch.float32) * scale[0].to(torch.float32)).to(out.dtype)
        else:
            out[t, h] = row


def _tiles(tokens: int, hidden: int) -> tuple[int, int]:
    """Row slices of 512 elements; few tokens: whole tiles small enough that
    threads get work."""
    if tokens * hidden <= 16384:
        return (1 << max(0, tokens - 1).bit_length(), 1 << max(0, hidden - 1).bit_length())
    return (1, 512)


class _Entry:
    __slots__ = ("call", "lock", "one")

    def __init__(self, call, one) -> None:
        self.call, self.lock, self.one = call, threading.Lock(), one


_REFUSED = object()
_PREPARED: dict[tuple, _Entry] = {}
_PREPARE_LOCK = threading.Lock()


def _refused(*_: object) -> object:
    return _REFUSED


def embedding(ids: Tensor, weight: Tensor, scale: Tensor | None = None) -> Tensor:
    """``F.embedding(ids, weight)`` (times ``scale``, one element, if given) for
    1-D ids. The first call of a form (ids dtype and count, weight shape and
    dtype, scaled) records a native prepared call; later calls take it (ids,
    weight, scale and the output vary; refusals take the checked path)."""
    key = (ids.dtype, tuple(ids.shape), weight.dtype, tuple(weight.shape),
           None if scale is None else tuple(scale.shape))
    entry = _PREPARED.get(key)
    if entry is not None and entry.call is not None:
        out = torch.empty((ids.shape[0], weight.shape[1]), dtype=weight.dtype)
        with entry.lock:
            if entry.call(ids, weight, scale if scale is not None else entry.one,
                          out) is not _REFUSED:
                return out
    return _embedding_checked(ids, weight, scale, key)


def _embedding_checked(ids, weight, scale, key):
    if ids.dim() != 1 or ids.dtype not in (torch.int64, torch.int32):
        raise ValueError("ids: 1-D int64/int32")
    if weight.dim() != 2 or weight.dtype not in _DTYPES:
        raise ValueError("weight: 2-D bf16/f32")
    if scale is not None and (scale.numel() != 1 or scale.dtype != weight.dtype):
        raise ValueError("scale: one element of weight's dtype")
    tokens, hidden = ids.shape[0], weight.shape[1]
    out = torch.empty((tokens, hidden), dtype=weight.dtype)
    if tokens == 0:
        return out
    one = torch.ones(1, dtype=weight.dtype)
    s = scale.reshape(1) if scale is not None else one
    plain = ids.is_contiguous() and weight.is_contiguous() and (
        scale is None or scale.is_contiguous())
    args = (ids.contiguous(), weight.contiguous(), s, out)
    bound = (hl.constexpr(scale is not None),)  # key[4]: the scale's shape, or None
    k = _embed_kernel(_tiles(tokens, hidden))
    with _PREPARE_LOCK:
        k(*args, *bound)
        if plain and key not in _PREPARED:
            everything = (*args, *bound)
            views = [None, None, tuple(scale.shape) if scale is not None else None, None]
            call = helion_mlir_backend.prepared_call(
                k.bind(everything), everything, range(len(args)), _refused, views=views)
            _PREPARED[key] = _Entry(call, one)
    return out

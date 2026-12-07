"""Helion MLIR CPU kernel for vLLM's token embedding (``F.embedding(ids,
weight)``, ``VocabParallelEmbedding`` at tp=1) and Gemma's scaled form
(``embedding * normalizer``, the normalizer a scalar in the model dtype).
Rows of ``weight`` gathered at ``ids`` read from a tensor; the scale in f32,
one rounding. Ids must be in ``[0, vocab)`` (not checked per call, as
``F.embedding`` under Inductor without asserts)."""

from __future__ import annotations

import helion.language as hl
import helion_mlir_backend  # noqa: F401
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


def embedding(ids: Tensor, weight: Tensor, scale: Tensor | None = None) -> Tensor:
    """``F.embedding(ids, weight)`` (times ``scale`` if given) for 1-D ids."""
    if ids.dim() != 1 or ids.dtype not in (torch.int64, torch.int32):
        raise ValueError("ids: 1-D int64/int32")
    if weight.dim() != 2 or weight.dtype not in _DTYPES:
        raise ValueError("weight: 2-D bf16/f32")
    tokens, hidden = ids.shape[0], weight.shape[1]
    out = torch.empty((tokens, hidden), dtype=weight.dtype)
    if tokens == 0:
        return out
    s = (scale if scale is not None else torch.ones((), dtype=weight.dtype)).reshape(1)
    k = _embed_kernel(_tiles(tokens, hidden))
    k(ids.contiguous(), weight.contiguous(), s, out, hl.constexpr(scale is not None))
    return out

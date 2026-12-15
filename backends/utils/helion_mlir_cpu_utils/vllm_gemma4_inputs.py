"""The per-layer inputs of vLLM's Gemma 4 (``get_per_layer_inputs`` and
``project_per_layer_inputs``) for all layers in one kernel: of each token and layer
the row of an embedding table and a projection of the token's embedding, normed,
added and scaled. f32 math, rounded to bf16 once."""

from __future__ import annotations

from collections.abc import Callable

import helion.language as hl
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_gemma4_layer import _normed
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import REFUSED
from .vllm_prepared import Entry
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import require


@per_config(backend="mlir", static_shapes=False)
def _inputs_kernel(
    ids: Tensor,
    projected: Tensor,
    table: Tensor,
    weight: Tensor,
    out: Tensor,
    vocab: hl.constexpr,
    table_scale: hl.constexpr,
    projection_scale: hl.constexpr,
    scale: hl.constexpr,
    eps: hl.constexpr,
) -> None:
    """``out`` ``[M, L, P]`` = (norm(``projected`` * a) * ``weight`` + ``table``'s row of
    the token * b) * c; ids outside ``[0, vocab)`` take row 0, as vLLM's do."""
    rows = ids.size(0)
    layers = hl.specialize(projected.size(1))
    width = hl.specialize(projected.size(2))
    hl.specialize(table.size(0))
    hl.specialize(table.size(1))
    hl.specialize(weight.size(0))
    hl.specialize(out.size(1))
    hl.specialize(out.size(2))
    # (Tiles of one row, and ``out`` indexed with the tile itself: through a loop over the
    # tile's rows the threads' parts wouldn't be known as such, and one would do it all.)
    for tile in hl.tile(rows, block_size=1):
        torch._check(projected.size(0) == rows)
        torch._check(out.size(0) == rows)
        row = tile.begin
        token = ids[row]
        token = torch.where((token >= 0) & (token < vocab), token, 0)
        for layer in hl.grid(layers):
            v = projected[row, layer, :].to(torch.float32) * projection_scale
            v = _normed(v, weight[:], eps)
            e = table[token, layer * width + hl.arange(width)]
            v = (v + e.to(torch.float32) * table_scale) * scale
            out[row, layer, :] = v.to(out.dtype)


_PREPARED = Prepared()


class LayerInputs:
    """``inputs(ids, embedded)`` -> ``[M, layers, P]`` (bf16, new) for the token ids
    ``[M]`` and their scaled embeddings ``[M, N]``.

    ``project``: ``[M, N]`` -> ``[M, layers * P]``; ``table`` ``[V, layers * P]`` and
    ``weight`` ``[P]``, the norm's, are kept as they are (bf16, dense)."""

    def __init__(
        self,
        project: Callable[[Tensor], Tensor],
        table: Tensor,
        weight: Tensor,
        layers: int,
        vocab: int,
        table_scale: float,
        projection_scale: float,
        scale: float,
        epsilon: float,
    ) -> None:
        width = weight.shape[0] if weight.dim() == 1 else 0
        require(
            table.dim() == 2
            and width > 0
            and table.shape[1] == layers * width
            and 0 < vocab <= table.shape[0]
            and table.dtype == weight.dtype == torch.bfloat16,
            "LayerInputs",
            f"takes a bf16 table [V, layers * P] and weight [P], got "
            f"{tuple(table.shape)}, {tuple(weight.shape)}, {layers} layers and a "
            f"vocabulary of {vocab}",
        )
        self.layers, self.width = layers, width
        self._project = project
        self._table, self._weight = as_dense(table), as_dense(weight)
        self._bound = (
            vocab,
            *map(float, (table_scale, projection_scale, scale, epsilon)),
        )

    def _entry(self, dtype: torch.dtype) -> Entry:
        key = (dtype, tuple(self._table.shape), self.width, *self._bound)
        entry = _PREPARED.get(key)
        if entry is None:
            with torch.inference_mode(False):
                shape = (PRIME_ROWS, self.layers, self.width)
                projected, out = (
                    torch.zeros(shape, dtype=torch.bfloat16) for _ in "po"
                )
                ids = torch.zeros(PRIME_ROWS, dtype=dtype)
                flat = (-1, self.layers * self.width)
                entry = _PREPARED.prepare(
                    key,
                    _inputs_kernel(()),
                    (ids, projected, self._table, self._weight, out),
                    tuple(hl.constexpr(c) for c in self._bound),
                    views=[None, flat, None, None, None],
                )
        return entry

    def __call__(self, ids: Tensor, embedded: Tensor) -> Tensor:
        rows = embedded.shape[0]
        require(
            ids.shape == (rows,) and ids.dtype in (torch.int32, torch.int64),
            "LayerInputs",
            f"takes int32 or int64 ids [{rows}], got {tuple(ids.shape)} of {ids.dtype}",
        )
        shape = (rows, self.layers, self.width)
        out = torch.empty(shape, dtype=torch.bfloat16)
        if rows:
            projected = as_dense(self._project(embedded))
            entry = self._entry(ids.dtype)
            args = [as_dense(ids), projected, self._table, self._weight, out]
            if entry.call(*args) is REFUSED:
                args[1] = projected.view(shape)
                entry.kernel(*args, *entry.bound)
        return out

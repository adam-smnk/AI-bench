"""What a decoder layer of vLLM's ``Gemma4DecoderLayer`` does around its
attention and its MLP, as two kernels (bf16, any number of tokens M):

- :func:`norm_add_norm`, between them: the post-attention norm, the residual
  add, the pre-feedforward norm;
- :class:`LayerTail`, after the MLP: the post-feedforward norm and the residual
  add, the per-layer input (gate, GELU times the token's input, projection,
  norm, add), the layer scalar, and on demand the next layer's input norm.

A value is rounded to bf16 only where it is stored, once: what follows in the
same region goes on with its f32 value, as in the loops that Inductor fuses of
vLLM's ops (a norm of a sum takes the unrounded sum). The products read bf16.
The per-layer gate's product isn't rounded before its GELU, as in
:mod:`.vllm_mlp`; vLLM's is, as its product writes bf16.
"""

from __future__ import annotations

import functools
import threading
from typing import NamedTuple

import helion
import helion.language as hl
import torch
from torch import Tensor
import torch.nn.functional as F

from .kernels import omp_threads
from .kernels import per_config
from .linear import row_bucket
from .matmul import _VNNI_PANEL
from .matmul import BLOCK_K
from .matmul import BLOCK_M
from .matmul import BLOCK_N
from .matmul import _panels_dot
from .matmul import pack_b_vnni_t
from .vllm_mlp import split_rows
from .vllm_paged_attention import ON_CLEAR
from .vllm_paged_attention import clears
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import Entry
from .vllm_prepared import Form
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import constant
from .vllm_prepared import require


def _normed(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm of f32 rows ``x``, as :mod:`.vllm_norm`'s kernels (the same order
    of the sum), unrounded."""
    v = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    return v * weight.to(torch.float32)


@per_config(backend="mlir", static_shapes=False)
def _norm_add_norm_kernel(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    next_weight: Tensor,
    total: Tensor,
    out: Tensor,
    eps: hl.constexpr,
) -> None:
    rows, hidden = x.shape
    hl.specialize(hidden)
    hl.specialize(residual.size(1))
    hl.specialize(weight.size(0))
    hl.specialize(next_weight.size(0))
    hl.specialize(total.size(1))
    hl.specialize(out.size(1))
    for tile in hl.tile(rows):
        torch._check(residual.size(0) == rows)
        torch._check(total.size(0) == rows)
        torch._check(out.size(0) == rows)
        v = _normed(x[tile, :].to(torch.float32), weight[:], eps)
        v = v + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(total.dtype)
        out[tile, :] = _normed(v, next_weight[:], eps).to(out.dtype)


def _layer_tail(
    x: Tensor,
    residual: Tensor,
    inputs: Tensor,
    layer: Tensor,
    weight: Tensor,
    gate: Tensor,
    projection: Tensor,
    input_weight: Tensor,
    scalar: Tensor,
    scales: Tensor,
    hidden: Tensor,
    parts: Tensor,
    gated: Tensor,
    stage: Tensor,
    out: Tensor,
    next_weight: Tensor,
    next_x: Tensor,
    more: hl.constexpr,
    eps: hl.constexpr,
) -> None:
    """``x`` (the MLP's output) and ``residual`` ``[M, N]``; ``inputs`` ``[M, L, P]``,
    read at ``layer[0]``; ``gate`` ``[P/32, N/2, 32, 2]`` and ``projection`` ``[N/Q,
    P/2, Q, 2]`` (:func:`~.matmul.pack_b_vnni_t`). The phases, a barrier after each:

    1. ``hidden`` = norm of ``x`` + ``residual``, and the norm's factor of each row
       into ``scales`` ``[M, 1]``;
    2. the gate product in ``parts.size(1)`` pieces of K, f32 sums into ``parts``
       ``[M, S, P/32, 32]``: few rows have too few panels for the threads;
    3. the pieces' sum, GELU times the token's input, into ``gated`` ``[M, P]``;
    4. its projection into ``stage`` ``[M, N/Q, Q]``;
    5. ``out`` = (norm of it + phase 1's sum, unrounded) * ``scalar``; with
       ``more`` also ``next_x``, the norm of that with ``next_weight`` (stand-ins
       otherwise: a branch on None in the host code keeps calls off the native
       path)."""
    rows, width = x.shape
    hl.specialize(width)
    hl.specialize(residual.size(1))
    hl.specialize(inputs.size(1))
    inputs_width = hl.specialize(inputs.size(2))
    hl.specialize(layer.size(0))
    hl.specialize(weight.size(0))
    gate_panels = hl.specialize(gate.size(0))
    k_pairs = hl.specialize(gate.size(1))
    gate_panel = hl.specialize(gate.size(2))
    hl.specialize(gate.size(3))
    panels = hl.specialize(projection.size(0))
    inputs_pairs = hl.specialize(projection.size(1))
    panel = hl.specialize(projection.size(2))
    hl.specialize(projection.size(3))
    hl.specialize(input_weight.size(0))
    hl.specialize(scalar.size(0))
    hl.specialize(scales.size(1))
    hl.specialize(hidden.size(1))
    splits = hl.specialize(parts.size(1))
    hl.specialize(parts.size(2))
    hl.specialize(parts.size(3))
    hl.specialize(gated.size(1))
    hl.specialize(stage.size(1))
    hl.specialize(stage.size(2))
    hl.specialize(out.size(1))
    hl.specialize(next_weight.size(0))
    hl.specialize(next_x.size(1))
    # Views of buffers the kernel writes: each is read only in a later phase.
    hidden3 = hidden.view(hidden.size(0), hidden.size(1) // 2, 2)
    gated3 = gated.view(gated.size(0), gated.size(1) // 2, 2)
    projected = stage.view(stage.size(0), stage.size(1) * stage.size(2))
    span = k_pairs // splits
    for tile in hl.tile(rows):
        torch._check(residual.size(0) == rows)
        torch._check(scales.size(0) == rows)
        torch._check(hidden.size(0) == rows)
        v = x[tile, :].to(torch.float32)
        scale = torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        scales[tile, :] = scale
        v = v * scale * weight[:].to(torch.float32)
        v = v + residual[tile, :].to(torch.float32)
        hidden[tile, :] = v.to(hidden.dtype)
    hl.barrier()
    for tp, ts, tm in hl.tile([gate_panels, splits, rows]):
        acc = hl.zeros([tp, tm, gate_panel], dtype=torch.float32)
        first = ts.begin * span
        for tk in hl.tile(first, first + span):
            acc = acc + _panels_dot(hidden3, gate, tp, tm, tk)
        parts[tm, ts, tp, :] = acc.permute(1, 0, 2).unsqueeze(1)
    hl.barrier()
    for tile in hl.tile(rows):
        torch._check(inputs.size(0) == rows)
        torch._check(parts.size(0) == rows)
        torch._check(gated.size(0) == rows)
        g = parts[tile, :, :, :].sum(1).reshape(tile, inputs_width)
        g = F.gelu(g, approximate="tanh")
        g = g * inputs[tile, layer[0], :].to(torch.float32)
        gated[tile, :] = g.to(gated.dtype)
    hl.barrier()
    for tq, tm in hl.tile([panels, rows]):
        acc = hl.zeros([tq, tm, panel], dtype=torch.float32)
        for tk in hl.tile(inputs_pairs):
            acc = acc + _panels_dot(gated3, projection, tq, tm, tk)
        stage[tm, tq, :] = acc.permute(1, 0, 2).to(stage.dtype)
    hl.barrier()
    for tile in hl.tile(rows):
        torch._check(residual.size(0) == rows)
        torch._check(scales.size(0) == rows)
        torch._check(projected.size(0) == rows)
        torch._check(out.size(0) == rows)
        v = x[tile, :].to(torch.float32) * scales[tile, :]
        v = v * weight[:].to(torch.float32)
        v = v + residual[tile, :].to(torch.float32)
        v = v + _normed(projected[tile, :].to(torch.float32), input_weight[:], eps)
        v = v * scalar[0].to(torch.float32)
        out[tile, :] = v.to(out.dtype)
        if more:
            torch._check(next_x.size(0) == rows)
            next_x[tile, :] = _normed(v, next_weight[:], eps).to(next_x.dtype)


class TailTiles(NamedTuple):
    """The gate product's pieces of K, its rows and K pairs per chunk, then the
    projection's rows and K pairs per chunk."""

    splits: int
    tile_m: int
    k_chunk: int
    out_tile_m: int
    out_k_chunk: int


@functools.cache
def _tail_kernel(tiles: TailTiles) -> helion.Kernel:
    return helion.kernel(
        _layer_tail,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(
            block_sizes=[
                *(1, 1, 1, tiles.tile_m, tiles.k_chunk),
                *(1, 1, tiles.out_tile_m, tiles.out_k_chunk, 1),
            ]
        ),
    )


def _halves(pairs: int, most: int) -> int:
    """K pairs per chunk: the largest divisor of ``pairs`` up to ``most`` in whole
    AMX steps that leaves two chunks at least (without a loop over K the
    product loses AMX)."""
    step = BLOCK_K // 2
    most = min(most, pairs // 2)
    return next(c for c in range(most // step * step, 0, -step) if pairs % c == 0)


def tail_tiles(rows: int, width: int, inputs_width: int) -> TailTiles:
    """The tiles for calls of up to ``rows`` (:func:`tail_rows`) tokens. K of the
    gate product is split while its tiles don't give every thread one; a
    piece keeps two AMX steps."""
    threads = omp_threads()
    panels = inputs_width // BLOCK_N
    few = rows <= BLOCK_M
    tile_m = rows if few else split_rows(rows, panels, threads)
    pairs, splits = width // 2, 1
    while (
        panels * -(-rows // tile_m) * splits * 2 <= threads
        and pairs % (splits * 2 * BLOCK_K) == 0
    ):
        splits *= 2
    out_panels = width // _out_panel(width)
    return TailTiles(
        splits,
        tile_m,
        _halves(pairs // splits, 256),
        rows if few else split_rows(rows, out_panels, threads),
        _halves(inputs_width // 2, 256),
    )


def tail_rows(rows: int) -> int:
    """The row count that a call of ``rows`` rows takes its tiles from."""
    return row_bucket(rows)


def _out_panel(n: int) -> int:
    """Columns of the projection's panels."""
    return _VNNI_PANEL if n % _VNNI_PANEL == 0 else BLOCK_N


_PREPARED = Prepared()


def _primed(*shapes: tuple[int, ...]) -> tuple[Tensor, ...]:
    return tuple(torch.zeros(s, dtype=torch.bfloat16) for s in shapes)


def _is_rows(x: object, width: int) -> bool:
    return (
        isinstance(x, Tensor)
        and x.dim() == 2
        and x.shape[1] == width
        and x.dtype == torch.bfloat16
        and x.device.type == "cpu"
    )


def _is_weight(w: object, width: int) -> bool:
    return (
        isinstance(w, Tensor)
        and tuple(w.shape) == (width,)
        and w.dtype == torch.bfloat16
        and w.device.type == "cpu"
    )


def norm_add_norm(
    x: Tensor, residual: Tensor, weight: Tensor, next_weight: Tensor, epsilon: float
) -> tuple[Tensor, Tensor]:
    """``total = rms_norm(x, weight) + residual`` and ``rms_norm(total,
    next_weight)`` of bf16 ``[M, N]``: ``(total, normed)``, new tensors."""
    width = x.shape[-1] if isinstance(x, Tensor) and x.dim() else 0
    require(
        _is_rows(x, width) and _is_rows(residual, width) and x.shape == residual.shape,
        "norm_add_norm",
        "x and residual must be bf16 [M, N] of one shape",
    )
    require(
        _is_weight(weight, width) and _is_weight(next_weight, width),
        "norm_add_norm",
        f"the weights must be bf16 [{width}]",
    )
    x, residual = as_dense(x), as_dense(residual)
    weight, next_weight = as_dense(weight), as_dense(next_weight)
    total = torch.empty(x.shape, dtype=x.dtype)
    out = torch.empty(x.shape, dtype=x.dtype)
    if x.numel() == 0:
        return total, out
    rows = (PRIME_ROWS, width)
    entry = _PREPARED.get(("norm_add_norm", width, epsilon)) or _PREPARED.prepare(
        ("norm_add_norm", width, epsilon),
        _norm_add_norm_kernel((1,)),
        _primed(rows, rows, (width,), (width,), rows, rows),
        (hl.constexpr(float(epsilon)),),
    )
    entry.run(x, residual, weight, next_weight, total, out)
    return total, out


def norm_add_norm_form(
    width: int, epsilon: float, weight: Tensor, next_weight: Tensor
) -> Form | None:
    """The :class:`~.vllm_prepared.Form` of :func:`norm_add_norm` with these
    weights, any rows: args ``("x", "residual", weight, next_weight, "total",
    "out")``, written into ``total`` and ``out``. None before a first call."""
    entry = _PREPARED.get(("norm_add_norm", width, epsilon))
    if entry is None or not entry.native:
        return None

    def fallback(x, residual, weight, next_weight, total, out):
        made = norm_add_norm(x, residual, weight, next_weight, epsilon)
        total.copy_(made[0])
        out.copy_(made[1])

    return Form(
        ("norm_add_norm", width, epsilon, id(entry)),
        entry.call,
        ("x", "residual", as_dense(weight), as_dense(next_weight), "total", "out"),
        ("total", "out"),
        fallback,
    )


def step_slots(
    plan,
    positions: Tensor,
    slots: Tensor | None,
    block_table: Tensor,
    query_start_loc: Tensor,
    seq_lens: Tensor,
    block: int,
    cache: Tensor,
    cos_sin: Tensor,
    heads: tuple[int, int, int],
) -> dict[str, object]:
    """The tensors of one step of one KV group for the attention blocks'
    :class:`~.vllm_prepared.Form` slots: ``positions``, ``cos_sin``, ``slots``,
    ``cache``, ``block_table``, ``step 0`` ... (the step's arrays of the plan),
    ``query_start_loc``, ``seq_lens``. ``cache`` is the rows view
    (:func:`~.vllm_attn_block.cache_rows`) of the cache the blocks read;
    ``slots`` None: blocks that store no keys and values (they get the
    kernel's stand-in). ``heads`` are the blocks' (query heads, KV heads,
    head size). Checks once per step, RoPE table and cache what the kernels
    don't look at: positions within the table's rows, slots within the
    cache, the plan's shape against the blocks'. Make it once per step and
    group; a layer binds its Form's arguments from it."""
    from . import vllm_attn_block as ab
    from .vllm_paged_attention import check_slots
    from .vllm_prepared import check_index_range

    m = int(positions.shape[0])
    q_heads, kv_heads, head_dim = heads
    require(
        positions.dtype == torch.int64
        and positions.shape == (m,)
        and (slots is None or (slots.dtype == torch.int64 and slots.shape == (m,)))
        and plan.qshape == (m, q_heads, head_dim)
        and plan.num_kv_heads == kv_heads
        and cos_sin.dim() == 2
        and cos_sin.shape[1] == head_dim,
        "step_slots",
        f"a step of {m} tokens with positions {tuple(positions.shape)}, a plan of "
        f"{plan.qshape} and {plan.num_kv_heads} KV heads, and a RoPE table "
        f"{tuple(cos_sin.shape)} for blocks of {heads}",
    )
    # By the bound each is checked against, and the tensor it was checked for
    # (held here, so its identity stays its own).
    checked = plan.buffers.setdefault("gemma4_checked", {})
    rows, slots_end = int(cos_sin.shape[0]), int(cache.shape[0]) // kv_heads * block
    if checked.get(("positions", rows)) is not positions:
        check_index_range("positions", positions, rows, "step_slots")
        checked["positions", rows] = positions
    if slots is not None and checked.get(("slots", slots_end)) is not slots:
        check_slots("slots", slots, slots_end, "step_slots")
        checked["slots", slots_end] = slots
    arrays = ab._step_arrays(plan, block)
    return {
        "positions": positions,
        "cos_sin": cos_sin,
        "slots": ab._unread_slots() if slots is None else slots,
        "cache": cache,
        "block_table": block_table,
        **{f"step {k}": t for k, t in enumerate(arrays)},
        "query_start_loc": query_start_loc,
        "seq_lens": seq_lens,
    }


class _Buffers:
    """The tail's tensors between its phases, for up to the most rows seen: every
    layer's call reuses them, one call at a time (``_LOCK``)."""

    def __init__(self) -> None:
        self._flat: dict[str, Tensor] = {}

    def get(self, name: str, rows: int, shape: tuple[int, ...], dtype) -> Tensor:
        size = rows * torch.Size(shape).numel()
        flat = self._flat.get(name)
        if flat is None or flat.numel() < size:
            with torch.inference_mode(False):  # written in and out of it
                flat = torch.zeros(1 << (size - 1).bit_length(), dtype=dtype)
            self._flat[name] = flat
        return flat[:size].view(rows, *shape)

    def clear(self) -> None:
        self._flat.clear()


_LOCK = threading.Lock()
_BUFFERS = _Buffers()


def _free_buffers() -> None:
    """Frees the tails' buffers; the next call allocates them again."""
    with _LOCK:
        _BUFFERS.clear()


ON_CLEAR.append(_free_buffers)


def _unused_weight(width: int) -> Tensor:
    """What the kernel gets for a missing next weight (never read)."""
    return constant(
        ("unused_weight", width), lambda: torch.zeros(width, dtype=torch.bfloat16)
    )


def _unused_rows(width: int) -> Tensor:
    """What the kernel gets for the missing next layer's input (never written):
    the priming run's shape, as a size the kernel doesn't read stays the one it
    was prepared with, and a native call refuses any other."""
    return constant(
        ("unused_rows", width),
        lambda: torch.zeros(PRIME_ROWS, width, dtype=torch.bfloat16),
    )


class LayerTail:
    """One layer's :func:`_layer_tail` (see the module docstring), called as
    ``h(x, residual, inputs, next_weight=None)`` for the layer's output ``[M, N]``,
    with ``next_weight`` (the next layer's input norm's) as ``(output, normed)``.

    ``gate`` is ``[P, N]`` and ``projection`` ``[N, P]``, as vLLM's linears hold them;
    both are kept packed. ``inputs`` is the per-layer inputs of all layers ``[M, L,
    P]``, read at ``layer``."""

    @staticmethod
    def supports(gate: Tensor, projection: Tensor) -> bool:
        """bf16 ``[P, N]`` and ``[N, P]``, both in multiples of 32, N of two K
        chunks at least."""
        if gate.dim() != 2 or projection.dim() != 2:
            return False
        p, n = gate.shape
        return (
            gate.dtype == projection.dtype == torch.bfloat16
            and tuple(projection.shape) == (n, p)
            and min(n, p) >= 2 * BLOCK_K
            and not (n % BLOCK_N or p % BLOCK_N or n % BLOCK_K or p % BLOCK_K)
        )

    def __init__(
        self,
        weight: Tensor,
        gate: Tensor,
        projection: Tensor,
        input_weight: Tensor,
        scalar: Tensor,
        layer: int,
        epsilon: float,
    ) -> None:
        require(
            self.supports(gate, projection),
            "LayerTail",
            f"gate {tuple(gate.shape)} and projection {tuple(projection.shape)} must be "
            "bf16 [P, N] and [N, P] of multiples of 32",
        )
        self.inputs_width, self.width = map(int, gate.shape)
        require(
            _is_weight(weight, self.width)
            and _is_weight(input_weight, self.width)
            and _is_weight(scalar, 1),
            "LayerTail",
            f"the norms' weights must be bf16 [{self.width}], the scalar [1]",
        )
        require(layer >= 0, "LayerTail", f"layer {layer}")
        self.layer, self.epsilon = int(layer), float(epsilon)
        with torch.inference_mode(False):
            self._weights = (
                as_dense(weight.detach()),
                pack_b_vnni_t(gate.detach(), BLOCK_N),
                pack_b_vnni_t(projection.detach(), _out_panel(self.width)),
                as_dense(input_weight.detach()),
                as_dense(scalar.detach()),
            )
            self._layer = torch.tensor([self.layer], dtype=torch.int64)

    def _shapes(self, tiles: TailTiles) -> tuple[tuple[str, tuple, torch.dtype], ...]:
        n, p = self.width, self.inputs_width
        panel = _out_panel(n)
        return (
            ("scales", (1,), torch.float32),
            ("hidden", (n,), torch.bfloat16),
            ("parts", (tiles.splits, p // BLOCK_N, BLOCK_N), torch.float32),
            ("gated", (p,), torch.bfloat16),
            ("stage", (n // panel, panel), torch.bfloat16),
        )

    def _entry(self, rows: int, layers: int, more: bool) -> tuple[Entry, TailTiles]:
        """The prepared call for ``rows`` (:func:`tail_rows`) rows, shared by all
        tails of these sizes; ``more``: with the next layer's input norm."""
        n, p = self.width, self.inputs_width
        tiles = tail_tiles(rows, n, p)
        key = ("tail", tiles, n, p, layers, self.epsilon, more)
        entry = _PREPARED.get(key)
        if entry is None:
            with torch.inference_mode(False):
                m = (PRIME_ROWS, n)
                x, residual, inputs, out, next_x = _primed(
                    m, m, (PRIME_ROWS, layers, p), m, m
                )
                between = tuple(
                    torch.zeros((PRIME_ROWS, *shape), dtype=dtype)
                    for _, shape, dtype in self._shapes(tiles)
                )
                weight, gate, projection, input_weight, scalar = self._weights
                entry = _PREPARED.prepare(
                    key,
                    _tail_kernel(tiles),
                    (
                        *(x, residual, inputs, self._layer.new_zeros(1)),
                        *(weight, gate, projection, input_weight, scalar),
                        *(*between, out),
                        *(torch.ones_like(weight), next_x),
                    ),
                    (hl.constexpr(more), hl.constexpr(self.epsilon)),
                )
        return entry, tiles

    def form(
        self, rows: int, layers: int, next_weight: Tensor | None = None
    ) -> Form | None:
        """The :class:`~.vllm_prepared.Form` of calls of ``rows`` rows with
        per-layer inputs of ``layers`` layers: args ``("x", "residual",
        "inputs", ...the layer's tensors and buffers..., "out", next_weight,
        "next_x")``, written into ``out`` (and with ``next_weight`` the next
        layer's normed input ``next_x``). Without ``next_weight`` the last two
        are the kernel's stand-ins, never read or written. None before a call
        of these rows compiled it."""
        n, p = self.width, self.inputs_width
        require(
            self.layer < layers,
            "LayerTail",
            f"per-layer inputs of {layers} layers have no layer {self.layer}",
        )
        more = next_weight is not None
        tiles = tail_tiles(tail_rows(rows), n, p)
        entry = _PREPARED.get(("tail", tiles, n, p, layers, self.epsilon, more))
        if entry is None or not entry.native:
            return None
        with _LOCK:
            between = tuple(
                _BUFFERS.get(name, rows, shape, dtype)
                for name, shape, dtype in self._shapes(tiles)
            )
        return Form(
            ("tail", rows, layers, more, id(entry), clears()),
            entry.call,
            (
                *("x", "residual", "inputs", self._layer, *self._weights),
                *(*between, "out"),
                as_dense(next_weight) if more else _unused_weight(n),
                "next_x" if more else _unused_rows(n),
            ),
            ("out", "next_x") if more else ("out",),
            self._fallback,
        )

    def _fallback(self, x, residual, inputs, *args) -> None:
        """A form's call through the checked path, written into its ``out`` (and
        ``next_x``)."""
        out, next_weight, next_x = args[-3:]
        more = next_x is not _unused_rows(self.width)
        made = self(x, residual, inputs, next_weight if more else None)
        if more:
            out.copy_(made[0])
            next_x.copy_(made[1])
        else:
            out.copy_(made)

    def __call__(
        self,
        x: Tensor,
        residual: Tensor,
        inputs: Tensor,
        next_weight: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        n, p = self.width, self.inputs_width
        require(
            _is_rows(x, n) and _is_rows(residual, n) and x.shape == residual.shape,
            "LayerTail",
            f"x and residual must be bf16 [M, {n}] of one shape",
        )
        m = int(x.shape[0])
        require(
            isinstance(inputs, Tensor)
            and inputs.dim() == 3
            and inputs.dtype == torch.bfloat16
            and inputs.shape[0] == m
            and inputs.shape[1] > self.layer
            and inputs.shape[2] == p,
            "LayerTail",
            f"inputs must be bf16 [{m}, layers > {self.layer}, {p}]",
        )
        more = next_weight is not None
        require(
            not more or _is_weight(next_weight, n),
            "LayerTail",
            f"next_weight must be bf16 [{n}]",
        )
        out = torch.empty((m, n), dtype=x.dtype)
        next_x = torch.empty((m, n), dtype=x.dtype) if more else None
        if m:
            entry, tiles = self._entry(tail_rows(m), int(inputs.shape[1]), more)
            with _LOCK:
                between = (
                    _BUFFERS.get(name, m, shape, dtype)
                    for name, shape, dtype in self._shapes(tiles)
                )
                entry.run(
                    *(as_dense(x), as_dense(residual), as_dense(inputs), self._layer),
                    *self._weights,
                    *between,
                    out,
                    as_dense(next_weight) if more else _unused_weight(n),
                    next_x if more else _unused_rows(n),
                )
        return (out, next_x) if more else out

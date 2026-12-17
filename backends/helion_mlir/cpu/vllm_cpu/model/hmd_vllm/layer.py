"""Family ``layer``: one function of ours per decoder layer.

The decoder layer's forward (:func:`_architectures`: Llama's, Qwen3's; Gemma 4's is in
:mod:`.gemma4`) becomes one op, ``hmd::decoder_layer``, in vLLM's compiled graph. Its
body, :class:`Layer`, has vLLM's cut: it takes the last block's output and the residual
before its add, and returns the same pair::

    x, residual = add_norm(hidden, residual)  # the last MLP's residual add
    h = attention(x, step, kv)  # slot 1: an attention block
    x, residual = add_norm(h, residual)
    hidden = mlp(x)  # slot 2: an MLP block
    return hidden, residual

so each block's residual add folds into the next norm, across layers too, and
the model's final norm adds the last one. vLLM keeps the engine, scheduler, KV
memory and sampling; what the attention needs of a step comes from its forward
context (:class:`Step`).

A block is a callable made once per layer from the layer's weights:

- attention: ``block(x, step, kv) -> h``; ``x`` ``[T, K]`` and ``h`` ``[T, N]``
  dense, of the model's dtype; it writes the step's keys and values into ``kv``;
- MLP: ``block(x) -> h``, the same shapes.

``SLOTS`` names them; ``HMD_VLLM_LAYER_ATTN`` and ``HMD_VLLM_LAYER_MLP`` choose
(default ``separate``: today's kernels one by one). A block that can't take a
layer raises :class:`UnsupportedError`: that layer runs the separate ones. A layer
the hook itself can't take keeps vLLM's forward and the per-op families. Both
are counted with their reason (``NOT_TAKEN``, shown with the op counts).
"""

from __future__ import annotations

from collections import Counter
import functools
import inspect
import os
from typing import TYPE_CHECKING
from typing import Callable
from typing import NamedTuple

import torch

from . import ops
from . import stack
from . import stats
from . import switches

if TYPE_CHECKING:
    from torch import Tensor

REFUSED: object = None
"""A prepared native call's answer to tensors it can't take (``vllm_prepared``'s,
set by :func:`install`)."""
LAYERS: list[Layer] = []
NOT_TAKEN: Counter = Counter()
"""Layers, or blocks of a layer, not taken: by reason."""


class UnsupportedError(Exception):
    """A layer or a block that can't be taken, and why."""


class Step(NamedTuple):
    """One engine step as the layers see it (shared by those of a KV group)."""

    metadata: object
    """vLLM's ``CPUAttentionMetadata``, None in a warm-up without requests."""
    positions: Tensor
    """``[T]``"""
    slots: Tensor | None
    """``[T]`` int64: each token's slot in the KV cache, negative for none."""
    plan: object
    """Our ``AttentionPlan`` of the step."""
    block_table: Tensor | None
    query_start_loc: Tensor | None
    seq_lens: Tensor | None
    shared: list
    """The layers' :class:`StepArgs`, once made."""


class KV(NamedTuple):
    """A layer's KV cache: both ``[blocks, KV heads, block size, head dim]``."""

    whole: Tensor
    key: Tensor
    value: Tensor
    block_size: int
    isa: str


class AttentionSpec(NamedTuple):
    """What an attention block is made from. The linears are the layer's
    ``PrepackedLinear``; ``unpacked_weight()`` gives the ``[N, K]`` weight."""

    qkv: object
    qkv_bias: Tensor | None
    o: object
    o_bias: Tensor | None
    q_heads: int
    kv_heads: int
    head_dim: int
    scale: float
    sliding_window: int
    softcap: float
    rotary: torch.nn.Module
    q_norm: Tensor | None
    """The weight ``[D]`` of the queries' per-head RMSNorm before RoPE (Qwen3),
    None without one. A block that can't apply it must refuse the layer."""
    k_norm: Tensor | None
    norm_eps: float
    norm_v: bool = False
    """v gets that norm too, without a weight (Gemma 4)."""
    stores_kv: bool = True
    """False: ``qkv`` is q's projection alone, and the layer reads the keys and
    values another one stored in this step. Only the fused block takes these two."""

    def cos_sin(self, dtype: torch.dtype) -> Tensor:
        """RoPE's ``[positions, ..., head_dim]`` cos and sin in ``dtype``."""
        cache = self.rotary.cos_sin_cache
        if cache.dtype != dtype:  # converted once, and kept by vLLM's module
            cache = self.rotary._match_cos_sin_cache_dtype(torch.empty(0, dtype=dtype))
        return cache


class MLPSpec(NamedTuple):
    gate_up: object
    gate_up_bias: Tensor | None
    down: object
    down_bias: Tensor | None


class MoESpec(NamedTuple):
    """A sparse MoE block without shared experts: the gate's PrepackedLinear,
    the top-k (``MoERouter`` without its gate) and the experts
    (``PrepackedMoE``)."""

    gate: object
    topk: object
    experts: object


class MoEMLP:
    """The MLP slot of a sparse MoE layer: the gate linear, the router's top-k
    and the experts, a kernel each."""

    def __init__(self, spec: MoESpec) -> None:
        from .moe_calls import MoECalls

        self.spec = spec
        self._moe_calls = MoECalls(spec.gate, spec.topk, spec.experts)

    def __call__(self, x: Tensor) -> Tensor:
        s = self.spec
        tw, tid = s.topk.topk(_dense(s.gate(x, None)))
        out = torch.empty_like(x)
        return s.experts(out, x, tw, tid)

    def calls(self, rows: int, x: str, out: str, width: int):
        """The slot's calls on the shared stack (:mod:`.moe_calls`): input the
        kept buffer ``x``, written into ``out``."""
        return self._moe_calls.calls(rows, x, x, out, width)

    def buffers(self, rows: int) -> dict:
        return self._moe_calls.buffers()

    def stamps(self) -> tuple:
        return self._moe_calls.stamps()

    def locks(self) -> tuple:
        return self._moe_calls.locks()

    def rows_limit(self) -> int | None:
        return self._moe_calls.rows_limit()


# -- the separate kernels ------------------------------------------------------


def _dense(x: Tensor) -> Tensor:
    return x if x.is_contiguous() else x.contiguous()


def _values(qkv: Tensor, tokens: int, kv_heads: int, head_dim: int) -> Tensor:
    """The values' ``[T, HK, D]`` in dense ``qkv``: its last columns."""
    row = qkv.shape[1]
    first = qkv.storage_offset() + row - kv_heads * head_dim
    return qkv.as_strided((tokens, kv_heads, head_dim), (row, head_dim, 1), first)


class SeparateAttention:
    """qkv, RoPE, the KV write, attention and o, a kernel each."""

    def __init__(self, spec: AttentionSpec) -> None:
        from helion_mlir_cpu_utils import vllm_paged_attention as pa
        from helion_mlir_cpu_utils import vllm_rope

        if spec.norm_v or not spec.stores_kv:
            raise UnsupportedError("v norm or no k and v with the separate kernels")
        self.spec = spec
        self._rope = vllm_rope.qk_norm_rope
        self._write = pa.reshape_and_cache
        self._attention = pa.attention_with_kv_cache

    def __call__(self, x: Tensor, step: Step, kv: KV) -> Tensor:
        s = self.spec
        tokens = x.shape[0]
        hq, hk, d = s.q_heads, s.kv_heads, s.head_dim
        qkv = _dense(s.qkv(x, s.qkv_bias))
        q, k = self._rope(
            *(qkv, step.positions, s.cos_sin(x.dtype), hq, hk, d),
            *(s.q_norm, s.k_norm, s.norm_eps),
        )
        if step.slots is not None:
            v = _values(qkv, tokens, hk, d)
            self._write(k.view(tokens, hk, d), v, kv.key, kv.value, step.slots, kv.isa)
        out = x.new_empty((tokens, hq, d))
        meta = step.metadata
        if meta is not None:
            self._attention(
                q.view(tokens, hq, d),
                kv.key,
                kv.value,
                out,
                step.query_start_loc,
                step.seq_lens,
                s.scale,
                meta.causal,
                None,
                s.sliding_window,
                step.block_table,
                s.softcap,
                step.plan,
                None,
                meta.dynamic_causal,
            )
        return _dense(s.o(out.view(tokens, hq * d), s.o_bias))


class SeparateMLP:
    """gate_up, SiluAndMul and down, a kernel each."""

    def __init__(self, spec: MLPSpec) -> None:
        from helion_mlir_cpu_utils import vllm_ops

        self.spec = spec
        self._act = vllm_ops.activation

    def __call__(self, x: Tensor) -> Tensor:
        s = self.spec
        gu = _dense(s.gate_up(x, s.gate_up_bias))
        h = gu.new_empty((gu.shape[0], gu.shape[1] // 2))
        self._act("silu_and_mul", h, gu)
        return _dense(s.down(h, s.down_bias))


# -- the same through their prepared native calls --------------------------------

# Token counts up to which the prepared blocks keep their intermediates (decode
# steps): allocating them costs about as much per call as a short kernel's host work.
_KEPT_ROWS = 64
_KEPT: dict[tuple, tuple] = {}
# HMD_VLLM_LAYER_KEEP=0: new ones on every call (to measure what keeping them does).
_KEEP = os.environ.get("HMD_VLLM_LAYER_KEEP", "1") == "1"


def _kept(key: tuple, make) -> tuple:
    """``make()``'s tensors, kept for ``key``: what a block writes and reads
    before it returns, so every layer of every step shares them."""
    if not _KEEP:
        return make()
    found = _KEPT.get(key)
    if found is None:
        with torch.inference_mode(False):
            found = _KEPT[key] = make()
    return found


def _linear_call(linear, bias, tokens: int):
    """The native call of a ``PrepackedLinear`` for ``tokens`` rows, else None."""
    from helion_mlir_cpu_utils.linear import tile_rows

    plain = linear._plain.get(tile_rows(tokens))
    if plain is None or bias is not None or linear.k % 2 or linear.n % 32:
        return None
    return plain[0].call


class PreparedAttention(SeparateAttention):
    """:class:`SeparateAttention`, calls after a token count's first straight to
    the kernels' native calls where one launch does the KV write (decode steps).
    A step's first layer goes the whole way: it makes the plan's items and checks
    the positions."""

    def __init__(self, spec: AttentionSpec) -> None:
        super().__init__(spec)
        self._calls: dict[int, tuple] = {}

    def _tensors(self, tokens: int, dtype: torch.dtype) -> tuple:
        """q, k and the attention's output, flat and by heads."""
        s = self.spec
        hq, hk, d = s.q_heads, s.kv_heads, s.head_dim

        def make():
            flat = [torch.empty(tokens, h * d, dtype=dtype) for h in (hq, hk, hq)]
            return (*flat, *(t.view(tokens, -1, d) for t in flat))

        return _kept(("attn", tokens, hq, hk, d, dtype), make)

    def _prepare(self, x: Tensor, step: Step, kv: KV) -> None:
        from helion_mlir_cpu_utils import vllm_paged_attention as pa
        from helion_mlir_cpu_utils import vllm_rope

        tokens, s = x.shape[0], self.spec
        if tokens > _KEPT_ROWS or step.metadata is None or step.slots is None:
            return
        qkv = _linear_call(s.qkv, s.qkv_bias, tokens)
        o = _linear_call(s.o, s.o_bias, tokens)
        cos_sin = s.cos_sin(x.dtype)
        rope = vllm_rope._LAST
        write = pa._WRITE_LAYERS.get(id(kv.key))
        attention = pa._ATTN_LAYERS.get(id(kv.key))
        if not (qkv and o and write and attention) or rope[0] is not cos_sin:
            return
        if (
            write[0] is not kv.key
            or attention[0] is not kv.key
            or rope[4:8]
            != (
                s.q_heads,
                s.kv_heads,
                s.head_dim,
                s.q_norm is not None,
            )
            or rope[8] != s.norm_eps
        ):
            return
        weights = (rope[10],) * 2 if s.q_norm is None else (s.q_norm, s.k_norm)
        k3 = self._tensors(tokens, x.dtype)[4]
        width = (s.q_heads + 2 * s.kv_heads) * s.head_dim
        v = _values(x.new_empty((tokens, width)), tokens, s.kv_heads, s.head_dim)
        launch = write[3].get(pa._write_layout(k3, v, step.slots))
        if launch is not None:
            self._calls[tokens] = (
                *(kv.key, qkv, rope[9].call, cos_sin, weights),
                *(*launch, attention[2], attention[4], o),
            )

    def __call__(self, x: Tensor, step: Step, kv: KV) -> Tensor:
        tokens = x.shape[0]
        calls = self._calls.get(tokens)
        if calls is not None and kv is not None and calls[0] is kv.key:
            out = self._run(calls, x, step, tokens)
            if out is not REFUSED:
                return out
        out = super().__call__(x, step, kv)
        if kv is not None:
            self._prepare(x, step, kv)
        return out

    def _run(self, calls: tuple, x: Tensor, step: Step, tokens: int) -> object:
        _, qkv_call, rope, cos_sin, weights, write, cache, form, fixed, o = calls
        plan = step.plan
        items = plan.buffers.get(form)
        if items is None or step.slots is None:  # the step's first layer
            return REFUSED
        qkv = qkv_call(x)
        if qkv is REFUSED:
            return REFUSED
        q, k, h, q3, k3, h3 = self._tensors(tokens, x.dtype)
        if rope(qkv, step.positions, cos_sin, *weights, q, k) is REFUSED:
            return REFUSED
        v = _values(qkv, tokens, k3.shape[1], k3.shape[2])
        write(k3, v, cache, step.slots)
        entry, kc, vc, slopes, sinks = fixed
        work, tok2, order, obuf, mbuf, lbuf = items
        with plan.lock:
            done = entry.call(
                q3, kc, vc, step.block_table, work, tok2, order, slopes, sinks,
                h3, obuf, mbuf, lbuf, step.query_start_loc, step.seq_lens,
            )  # fmt: skip
        return REFUSED if done is REFUSED else o(h)


class PreparedMLP(SeparateMLP):
    """:class:`SeparateMLP`, calls after a token count's first straight to the
    kernels' native calls (they check their tensors; refused: the whole way)."""

    def __init__(self, spec: MLPSpec) -> None:
        super().__init__(spec)
        self._calls: dict[int, tuple] = {}

    def _prepare(self, x: Tensor) -> None:
        from helion_mlir_cpu_utils import vllm_ops

        tokens, s = x.shape[0], self.spec
        up = _linear_call(s.gate_up, s.gate_up_bias, tokens)
        down = _linear_call(s.down, s.down_bias, tokens)
        width = s.gate_up.n
        small = tokens * (width // 2) <= vllm_ops._ONE_TILE_ELEMENTS
        act = vllm_ops._PREPARED.get(("silu_and_mul", x.dtype, width, small))
        if up and down and act:
            if len(self._calls) >= 256:
                self._calls.clear()
            self._calls[tokens] = (up, act.call, down)

    def __call__(self, x: Tensor) -> Tensor:
        tokens = x.shape[0]
        calls = self._calls.get(tokens)
        if calls is not None:
            from_up, act, down = calls
            gu = from_up(x)
            if gu is not REFUSED:
                cols = gu.shape[1] // 2
                if tokens <= _KEPT_ROWS:
                    (h,) = _kept(
                        ("act", tokens, cols, x.dtype),
                        lambda: (torch.empty(tokens, cols, dtype=x.dtype),),
                    )
                else:
                    h = gu.new_empty((tokens, cols))
                if act(gu, h) is not REFUSED:
                    out = down(h)
                    if out is not REFUSED:
                        return out
        out = super().__call__(x)
        self._prepare(x)
        return out


# -- the fused blocks ----------------------------------------------------------


class FusedMLP:
    """The fused MLP kernel (``PrepackedGatedMLP``)."""

    def __init__(self, spec: MLPSpec) -> None:
        try:
            from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP
        except ImportError as e:
            raise UnsupportedError("no fused MLP in this kernel tree") from e
        if spec.gate_up_bias is not None or spec.down_bias is not None:
            raise UnsupportedError("bias")
        weights = spec.gate_up.unpacked_weight(), spec.down.unpacked_weight()
        if not PrepackedGatedMLP.supports(*weights):
            raise UnsupportedError("sizes")
        self._call = PrepackedGatedMLP(*weights)

    def __call__(self, x: Tensor) -> Tensor:
        return self._call(x)

    def calls(self, rows: int, x: str, out: str, width: int) -> list | None:
        """The slot's :class:`~.stack.Call` for ``rows`` rows of input ``x``,
        writing ``out`` (the shared stack); None before a first call."""
        form = stack.mlp_form(self._call, rows)
        return None if form is None else [stack.Call(form, {"x": x}, out, "MLP")]

    def buffers(self, rows: int) -> dict:
        return {}

    def stamps(self) -> tuple:
        return ()

    def locks(self) -> tuple:
        return ()


class FusedAttention:
    """The fused attention block kernel (``FusedAttention``). ``windows``: the
    caller's layers may have a sliding window (Gemma 4's, whose blocks were tested
    with them); other layers with one are refused."""

    def __init__(self, spec: AttentionSpec, windows: bool = False) -> None:
        try:
            from helion_mlir_cpu_utils import vllm_attn_block as ab
        except ImportError as e:
            raise UnsupportedError("no fused attention in this kernel tree") from e
        norms = {}
        # (A kernel tree without an option takes such a layer's weights and would skip
        # it without a word.)
        known = inspect.signature(ab.FusedAttention).parameters
        if spec.norm_v or not spec.stores_kv:
            if "norm_v" not in known:
                raise UnsupportedError("v norm or no k and v")
            norms = {"norm_v": spec.norm_v, "stores_kv": spec.stores_kv}
        if spec.q_norm is not None or spec.k_norm is not None:
            if "q_norm" not in known:
                raise UnsupportedError("q/k norm")
            norms |= {
                "q_norm": spec.q_norm,
                "k_norm": spec.k_norm,
                "norm_eps": spec.norm_eps,
            }
        if spec.qkv_bias is not None or spec.o_bias is not None:
            raise UnsupportedError("bias")
        if spec.softcap:
            raise UnsupportedError("softcap")
        if spec.sliding_window > 0 and (not windows or "norm_v" not in known):
            # (Only Gemma 4's layers ask; older trees' blocks weren't tested with them.)
            raise UnsupportedError("sliding window")
        self.spec = spec._replace(qkv=None, o=None)  # (not the packs)
        self._cache_rows = ab.cache_rows
        self._rows: tuple | None = None  # (the cache's tensor, its rows' view)
        try:
            self._call = ab.FusedAttention(
                spec.qkv.unpacked_weight(),
                spec.o.unpacked_weight(),
                spec.q_heads,
                spec.kv_heads,
                spec.head_dim,
                **norms,
            )
        except ValueError as e:
            raise UnsupportedError(str(e)) from e

    def rows_of(self, kv: KV) -> tuple[Tensor, int, int]:
        """``cache_rows`` of the layer's cache."""
        rows = self._rows
        if rows is None or rows[0] is not kv.whole:
            view = self._cache_rows(kv.key, kv.value)
            if view is None:
                raise RuntimeError("the fused attention can't take this KV cache")
            rows = self._rows = (kv.whole, view)
        return rows[1]

    def __call__(self, x: Tensor, step: Step, kv: KV) -> Tensor:
        s = self.spec
        if step.metadata is None or (s.stores_kv and step.slots is None):
            # A warm-up without requests.
            return torch.zeros(x.shape[0], self._call.n_out, dtype=x.dtype)
        cache, k_row, v_row = self.rows_of(kv)
        return self._call(
            x,
            step.positions,
            s.cos_sin(x.dtype),
            step.slots if s.stores_kv else None,
            cache,
            kv.block_size,
            k_row,
            v_row,
            step.block_table,
            step.query_start_loc,
            step.seq_lens,
            step.plan,
            s.scale,
        )


SLOTS = {
    "attn": {
        "separate": SeparateAttention,
        "prepared": PreparedAttention,
        "fused": FusedAttention,
    },
    "mlp": {"separate": SeparateMLP, "prepared": PreparedMLP, "fused": FusedMLP},
}


def _block(slot: str, spec: NamedTuple):
    name = os.environ.get(f"HMD_VLLM_LAYER_{slot.upper()}", "separate")
    try:
        block = SLOTS[slot][name](spec)
    except UnsupportedError as e:
        NOT_TAKEN[f"{name} {slot} block: {e}"] += 1
        name, block = (
            "separate",
            SeparateAttention(spec) if slot == "attn" else SeparateMLP(spec),
        )
    stats.event(f"layer_{slot}:{name}")
    return block


# -- the norms ------------------------------------------------------------------


class AddNorm:
    """``norm(x + residual), x + residual`` of one RMSNorm (``residual`` None:
    the first layer's, whose residual is ``x`` itself)."""

    def __init__(self, norm: torch.nn.Module) -> None:
        from helion_mlir_cpu_utils import vllm_norm

        self._vn = vllm_norm
        self.weight = norm.weight.data if norm.has_weight else None
        self.eps = norm.variance_epsilon
        self._call = None  # the native call for ``_dtype``
        self._dtype = None

    def __call__(self, x: Tensor, residual: Tensor | None) -> tuple[Tensor, Tensor]:
        if residual is None:
            return self._vn.rms_norm(x, self.weight, self.eps), x
        if x.dtype is self._dtype:
            out, total = torch.empty_like(x), torch.empty_like(x)
            if self._call(x, residual, self.weight, out, total) is not REFUSED:
                return out, total
        done = self._vn.fused_add_rms_norm(x, residual, self.weight, self.eps)
        if self.weight is not None and PREPARED_NORM:
            key = self._vn._add_key(x, self.weight, self.eps, False)
            entry = self._vn._CALLS.get(key)
            if entry is not None:
                self._call, self._dtype = entry.call, x.dtype
        return done


PREPARED_NORM = os.environ.get("HMD_VLLM_LAYER_NORM", "prepared") == "prepared"


# -- a layer with both fused blocks, its four native calls bound -----------------


# Token counts up to which the tensors between a layer's blocks are kept: decode steps
# and short prompts, whose new tensors would come from the allocator's page heap in
# every layer and fault on their first touch. Larger ones are new per layer: a kept
# one that every thread has just read is slower to rewrite.
_LAYER_ROWS = [256 if switches.KEPT_ROWS is None else switches.KEPT_ROWS]


@functools.cache
def _between(width: int) -> tuple[Tensor, ...]:
    """The kept tensors of ``_LAYER_ROWS`` rows: normed, total, residual."""
    with torch.inference_mode(False):
        return tuple(
            torch.empty(_LAYER_ROWS[0], width, dtype=torch.bfloat16) for _ in range(3)
        )


class StepArgs(NamedTuple):
    """What the bound calls of a step's layers share."""

    form: tuple
    """(tokens, query tile): what picks the kernels of every layer."""
    stage: Tensor
    reads: tuple
    """RoPE positions, its table, the KV slots."""
    items: tuple
    """The query buffer, block table, attention items, request bounds, the
    attention's output buffer: the attention block's arguments after the cache."""
    sums: tuple
    """The q/k norm's buffer, or nothing without the norm."""
    activation: Tensor | None
    """The MLP's buffer; None: the MLP is called through its wrapper."""
    normed: Tensor | None
    total: Tensor | None
    residual: Tensor | None
    """Kept outputs of the add + norms that stay inside a layer, and the residual
    between layers for a stack that runs as one sequence (few rows)."""


class Bound(NamedTuple):
    """A layer's own arguments for a step form."""

    cache: Tensor
    pre: Callable | None
    """None: the first layer, whose norm adds nothing."""
    pre_weight: Tensor
    attention: Callable
    qkv: tuple
    o: Tensor
    norm: tuple
    """The q/k norm's other tensors, the attention block's last arguments."""
    post: Callable
    post_weight: Tensor
    mlp: Callable | None
    mlp_weights: tuple


def _norm_of(fa: object) -> tuple:
    """The tensors of a fused block's q/k norm, () without one or in a tree whose
    block takes none (the slot refuses layers with the norm there)."""
    return getattr(fa, "_norm", None) or ()


def _step_args(block: FusedAttention, mlp: FusedMLP, step: Step, kv: KV) -> StepArgs:
    """The shared arguments of ``step``, made by its first layer: the checks that
    the attention block makes once per step are made here."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab
    from helion_mlir_cpu_utils import vllm_mlp as vm
    from helion_mlir_cpu_utils.vllm_prepared import check_index_range

    fa, plan = block._call, step.plan
    tokens = step.positions.shape[0]
    cos_sin = block.spec.cos_sin(torch.bfloat16)
    cache = block.rows_of(kv)[0]
    check_index_range("positions", step.positions, cos_sin.shape[0], "decoder layer")
    slots_end = cache.shape[0] // fa.kv_heads * kv.block_size
    ab.check_slots("slots", step.slots, slots_end, "decoder layer")
    arrays = ab._step_arrays(plan, kv.block_size)
    few = tokens <= _LAYER_ROWS[0]
    width = fa.k
    normed = total = residual = None
    if few:
        normed, total, residual = (t[:tokens] for t in _between(width))
    whole = few and vm.run_rows(tokens) == tokens
    return StepArgs(
        (tokens, plan.q_tile),
        ab._STAGE.get(tokens, fa.n),
        (step.positions, cos_sin, step.slots),
        (
            ab._QUERIES.get(tokens * fa.q_heads, fa.head_dim),
            step.block_table,
            *arrays,
            step.query_start_loc,
            step.seq_lens,
            ab._OUTPUTS.get(tokens, fa.k_out),
        ),
        (ab._SUMS.get(tokens, fa.n // 32),) if _norm_of(fa) else (),
        vm._HS.get(tokens, mlp._call.inter) if whole else None,
        normed,
        total,
        residual,
    )


def _bind(layer: Layer, args: StepArgs, kv: KV) -> Bound | None:
    """``layer``'s :class:`Bound` for ``args.form``, once its calls of the form
    exist (a first step runs through the blocks and compiles them)."""
    from helion_mlir_cpu_utils import vllm_mlp as vm

    tokens, q_tile = args.form
    fa, mlp = layer._attention._call, layer._mlp._call
    cache, k_row, v_row = layer._attention.rows_of(kv)
    key = (
        *(fa.row_tiles(tokens), cache.shape, args.reads[1].shape),
        *(kv.block_size, k_row, v_row, q_tile, layer._attention.spec.scale),
    )
    entry = fa._entries.get(key)
    made = mlp._entries.get(vm.tiled_rows(tokens))
    if entry is None or made is None:
        return None
    if layer._post._call is None:
        return None
    if not (entry.native and made[0].native):
        NOT_TAKEN["bound layer: a kernel without a native call"] += 1
        return None
    return Bound(
        cache,
        layer._pre._call,
        layer._pre.weight,
        entry.call,
        (fa._weight, fa._dest),
        fa._o_weight,
        _norm_of(fa),
        layer._post._call,
        layer._post.weight,
        made[0].call if args.activation is not None else None,
        made[1],
    )


_BIND = os.environ.get("HMD_VLLM_LAYER_BIND", "1") == "1"


# -- a layer -------------------------------------------------------------------


_STEPS: list[Step] = []


def _step_of(metadata, slots: Tensor | None, positions: Tensor) -> Step:
    """The step's :class:`Step` of a KV group, made by the group's first layer. The
    last step's are kept: their tensors are held, so identity tells steps apart."""
    for step in _STEPS:
        if (
            step.metadata is metadata
            and step.slots is slots
            and step.positions is positions
        ):
            return step
    if _STEPS and (_STEPS[0].positions is not positions or len(_STEPS) >= 64):
        _STEPS.clear()
    m = metadata
    if m is None:
        step = Step(None, positions, slots, None, None, None, None, [])
    else:
        step = Step(
            m,
            positions,
            slots,
            m.scheduler_metadata,
            m.block_table,
            m.query_start_loc,
            m.seq_lens,
            [],
        )
    _STEPS.append(step)
    return step


def kv_of(whole: Tensor, isa: str) -> KV:
    """The cache's K and V as vLLM's CPU attention views them."""
    blocks, heads, size, _ = whole.shape
    key, value = whole.view(blocks, heads, 2 * size, -1).chunk(2, dim=2)
    return KV(whole, key, value, size, isa)


def linear_of(module: torch.nn.Module) -> object:
    """The packed weight of one of vLLM's linears."""
    return ops.LINEARS[module._hmd_linear]


class Layer:
    """A decoder layer's computation (see the module docstring)."""

    def __init__(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        linear = linear_of
        attn, mlp = layer.self_attn, layer.mlp
        impl = attn.attn.impl
        qn, kn = (getattr(attn, name, None) for name in _QK_NORMS)
        self._context = get_attention_context
        self._name = attn.attn.layer_name
        self._kv: KV | None = None
        self._pre = AddNorm(layer.input_layernorm)
        self._post = AddNorm(layer.post_attention_layernorm)
        self._attention = _block(
            "attn",
            AttentionSpec(
                linear(attn.qkv_proj),
                attn.qkv_proj.bias,
                linear(attn.o_proj),
                attn.o_proj.bias,
                attn.num_heads,
                attn.num_kv_heads,
                attn.head_dim,
                impl.scale,
                impl.sliding_window,
                impl.logits_soft_cap,
                attn.rotary_emb,
                None if qn is None else qn.weight.data,
                None if kn is None else kn.weight.data,
                # (Without the norm: the rope kernel's default, part of its form.)
                1e-6 if qn is None else qn.variance_epsilon,
            ),
        )
        moe = _moe_of(mlp)
        if moe is not None:
            experts, router = moe
            self._mlp = MoEMLP(
                MoESpec(
                    linear(mlp.gate),
                    ops._topk_of(
                        # (the gate's own weight is gone after packing)
                        ops.MOES[experts._hmd_moe].experts,
                        router.top_k,
                        "renormalize" if router.renormalize else "logsumexp",
                    ),
                    ops.MOES[experts._hmd_moe],
                )
            )
            stats.event("layer_mlp:moe")
        else:
            self._mlp = _block(
                "mlp",
                MLPSpec(
                    linear(mlp.gate_up_proj),
                    mlp.gate_up_proj.bias,
                    linear(mlp.down_proj),
                    mlp.down_proj.bias,
                ),
            )

        self._fused = (
            _BIND
            and type(self._attention) is FusedAttention
            and type(self._mlp) is FusedMLP
            and self._pre.weight is not None
            and self._post.weight is not None
        )
        self._bound: dict[tuple, Bound] = {}
        self.stackable = (
            type(self._attention) is FusedAttention
            and hasattr(self._mlp, "calls")
            and self._pre.weight is not None
            and self._post.weight is not None
        )
        """Whether :meth:`calls` can give the layer's calls (the shared stack)."""

    def _kv_of(self, whole: Tensor, isa: str) -> KV:
        self._kv = kv_of(whole, isa)
        return self._kv

    def context(self) -> tuple:
        """The step's (metadata, slots, KV) of this layer's attention."""
        metadata, attn, whole, slots = self._context(self._name)
        kv = self._kv
        if kv is None or kv.whole is not whole:
            kv = self._kv_of(whole, attn.isa) if whole.dim() == 4 else None
        return metadata, slots, kv

    def calls(
        self, rows: int, step: Step, kv: KV, absent: tuple, model: dict
    ) -> list | None:
        """The :class:`~.stack.Call` of each of the layer's calls for ``rows``
        rows and ``step``'s plan (the generic stack, :mod:`.stack`), or None
        while one has no form, or for blocks without them (the separate and
        prepared ones). The MLP slot gives its own calls, buffers, stamps and
        locks."""
        from helion_mlir_cpu_utils.vllm_norm import fused_add_rms_norm_form
        from helion_mlir_cpu_utils.vllm_norm import rms_norm_form

        from .stack import STEP_NAMES
        from .stack import Call

        fa, mlp = self._attention, self._mlp
        pre, post = self._pre.weight, self._post.weight
        if type(fa) is not FusedAttention or pre is None or post is None:
            return None
        bf16, width = torch.bfloat16, int(pre.shape[0])
        spec = fa.spec
        cache, k_row, v_row = fa.rows_of(kv)
        first = "residual" in absent
        made = [
            rms_norm_form(bf16, width, pre, self._pre.eps)
            if first
            else fused_add_rms_norm_form(bf16, width, pre, self._pre.eps),
            fa._call.form(
                rows,
                spec.cos_sin(bf16),
                cache,
                kv.block_size,
                k_row,
                v_row,
                step.plan.q_tile,
                spec.scale,
            ),
            fused_add_rms_norm_form(bf16, width, post, self._post.eps),
        ]
        if any(f is None for f in made):
            return None
        norm, attention, between = made
        steps = {name: f"step:{name}" for name in STEP_NAMES}
        if first:  # vLLM's first layer: the residual is x itself
            out = [Call(norm, {"x": "in:x"}, "n", "add + norm")]
            normed, total = "n", "in:x"
        else:
            names = {
                "x": "in:x",
                "residual": "in:residual",
                "out": "buf:normed",
                "total": "buf:total",
            }
            out = [Call(norm, names, None, "add + norm")]
            normed, total = "buf:normed", "buf:total"
        out.append(
            Call(
                attention,
                {"x": normed, **steps, "cache": cache},
                "h",
                "attention block",
            )
        )
        names = {
            "x": "h",
            "residual": total,
            "out": "buf:normed",
            "total": "out:residual",
        }
        out.append(Call(between, names, None, "add + norm"))
        if not hasattr(mlp, "calls"):
            return None
        slot = mlp.calls(rows, "buf:normed", "out:x", width)
        if not isinstance(slot, list):  # None, or a Never
            return slot
        return out + slot

    def buffers(self, rows: int) -> dict:
        width = int(self._pre.weight.shape[0])
        out = {name: (width, torch.bfloat16) for name in ("normed", "total")}
        return out | self._mlp.buffers(rows)

    def stamps(self) -> tuple:
        from helion_mlir_cpu_utils.vllm_paged_attention import clears

        return (clears, *self._mlp.stamps())

    def locks(self) -> tuple:
        return self._mlp.locks()

    def rows_limit(self) -> int | None:
        limit = getattr(self._mlp, "rows_limit", None)
        return None if limit is None else limit()

    def __call__(
        self, positions: Tensor, x: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        metadata, attn, whole, slots = self._context(self._name)
        kv = self._kv
        if kv is None or kv.whole is not whole:
            kv = self._kv_of(whole, attn.isa) if whole.dim() == 4 else None
        step = _step_of(metadata, slots, positions)
        return self.run(step, kv, x, residual)

    def run(
        self,
        step: Step,
        kv: KV | None,
        x: Tensor,
        residual: Tensor | None,
        inner: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """``inner``: another layer of ours reads the results next, so the residual
        may be a kept buffer."""
        args = None
        if self._fused and step.metadata is not None and step.slots is not None:
            shared = step.shared
            if not shared:
                shared.append(_step_args(self._attention, self._mlp, step, kv))
            args = shared[0]
            bound = self._bound.get(args.form)
            if bound is not None and bound.cache is self._attention.rows_of(kv)[0]:
                return self._run_bound(bound, args, step, kv, x, residual, inner)
        x, residual = self._pre(x, residual)
        x, residual = self._post(self._attention(x, step, kv), residual)
        x = self._mlp(x)
        if args is not None:
            bound = _bind(self, args, kv)
            if bound is not None:
                if len(self._bound) >= 256:
                    self._bound.clear()
                self._bound[args.form] = bound
        return x, residual

    def _run_bound(
        self,
        b: Bound,
        args: StepArgs,
        step: Step,
        kv: KV,
        x: Tensor,
        residual: Tensor | None,
        inner: bool,
    ) -> tuple[Tensor, Tensor]:
        """:meth:`run` with the bound calls. One that refuses its tensors is
        counted, and its block runs the whole way. No locks: the engine runs its
        model from one thread."""
        normed, total = args.normed, args.total
        if normed is None:
            normed, total = torch.empty_like(x), torch.empty_like(x)
        if residual is None or b.pre is None:
            normed, total = self._pre(x, residual)
        elif b.pre(x, residual, b.pre_weight, normed, total) is REFUSED:
            NOT_TAKEN["bound call refused: add + norm"] += 1
            normed, total = self._pre(x, residual)
        h = b.attention(
            *(normed, args.stage, *b.qkv, *args.reads, b.cache, *args.items, b.o),
            *(*args.sums, *b.norm),
        )
        if h is REFUSED:
            NOT_TAKEN["bound call refused: attention block"] += 1
            h = self._attention(normed, step, kv)
        # (``normed`` is free again for kept rows; more rows get a new one, see
        # ``_LAYER_ROWS``.)
        if inner and args.residual is not None:  # (read into ``total`` by now)
            residual = args.residual
        else:
            residual = torch.empty_like(x)
        if args.normed is None:
            normed = torch.empty_like(x)
        else:
            normed = args.normed
        if b.post(h, total, b.post_weight, normed, residual) is REFUSED:
            NOT_TAKEN["bound call refused: add + norm"] += 1
            normed, residual = self._post(h, total)
        if b.mlp is None:
            return self._mlp(normed), residual
        out = b.mlp(normed, args.activation, *b.mlp_weights)
        if out is REFUSED:
            NOT_TAKEN["bound call refused: MLP"] += 1
            out = self._mlp(normed)
        return out, residual


def _or(call: Callable, fallback: Callable) -> tuple[Callable, Callable | None]:
    """``call`` and the fallback of a sequence's call. A timed call (Python, for the
    host split) answers REFUSED instead of taking a sequence's fallback."""
    if type(call).__name__ == "PreparedRun":
        return call, fallback

    def either(*args):
        out = call(*args)
        return fallback(*args) if out is REFUSED else out

    return either, None


def _sequence(layers: list[Layer], args: StepArgs, running: list) -> Callable | None:
    """The bound calls of all layers for ``args.form`` as one prepared sequence;
    None while a layer has none, and for many rows, whose intermediates are new
    tensors per layer. The first layer's pre-norm stays outside: it may have no
    residual. A refused attention call runs on ``running[0]``, the step the
    sequence runs for."""
    from helion_mlir_backend import prepared_sequence

    bounds = [layer._bound.get(args.form) for layer in layers]
    if args.normed is None or any(b is None or b.mlp is None for b in bounds):
        return None
    if any(b.pre is None for b in bounds[1:]):
        return None
    reads = ("positions", "cos_sin", "slots")
    items = tuple(f"item {k}" for k in range(len(args.items)))
    sums = tuple(f"sums {k}" for k in range(len(args.sums)))
    held, calls = {}, []

    def hold(i: int, **tensors) -> list[tuple]:
        held.update({(name, i): t for name, t in tensors.items()})
        return [(name, i) for name in tensors]

    def add(call, names, result, fallback):
        function, other = _or(call, fallback)
        calls.append((function, names, result, other))

    for i, (layer, b) in enumerate(zip(layers, bounds)):

        def norm(block, *args):
            NOT_TAKEN["bound call refused: add + norm"] += 1
            for kept, new in zip(args[3:], block(args[0], args[1])):
                kept.copy_(new)

        def attention(normed, *_, layer=layer):
            NOT_TAKEN["bound call refused: attention block"] += 1
            return layer._attention(normed, running[0], layer._kv)

        def mlp(normed, *_, layer=layer):
            NOT_TAKEN["bound call refused: MLP"] += 1
            return layer._mlp(normed)

        pre, post, cache, o = hold(
            i, pre=b.pre_weight, post=b.post_weight, cache=b.cache, o=b.o
        )
        qkv = hold(i, **{f"qkv {k}": t for k, t in enumerate(b.qkv)})
        qk_norm = hold(i, **{f"norm {k}": t for k, t in enumerate(b.norm)})
        weights = hold(i, **{f"mlp {k}": t for k, t in enumerate(b.mlp_weights)})
        normed, total = ("first normed", "first total") if i == 0 else ("n", "total")
        if i:
            names = ("x", "residual", pre, normed, total)
            add(b.pre, names, None, functools.partial(norm, layer._pre))
        names = (normed, "stage", *qkv, *reads, cache, *items, o, *sums, *qk_norm)
        add(b.attention, names, "h", attention)
        residual = "residual" if i + 1 < len(layers) else "last residual"
        names = ("h", total, post, "n", residual)
        add(b.post, names, None, functools.partial(norm, layer._post))
        add(b.mlp, ("n", "activation", *weights), "x", mlp)
    varying = (
        *("first normed", "first total", "stage", *reads, *items, *sums),
        "activation",
        *("n", "total", "residual", "last residual"),
    )
    stats.event("layer_sequence")
    return prepared_sequence(calls, held, varying, ("x", "last residual"))


_SEQUENCE = switches.SEQUENCE


class Stack:
    """All layers of a model as one op (``HMD_VLLM_LAYER_STACK=1``): the first
    layer's op runs them all, the others' forwards pass their inputs on."""

    def __init__(self, layers: list[Layer]) -> None:
        self.layers = layers
        self._attention_modules: list | None = None
        """vLLM's attention modules, which hold the KV caches, once the layers are
        known to share one step (one KV cache group)."""
        self._sequences: dict[tuple, tuple] = {}
        """By form: the layers' KV caches and the prepared sequence on them."""
        self._running: list = [None]
        """The step a sequence runs for (its refused calls run on it)."""

    def _run_sequence(
        self, step: Step, x: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor] | None:
        """All layers in one native call; None: not for this step."""
        args, modules = step.shared[0], self._attention_modules
        caches, run = self._sequences.get(args.form, ((), None))
        if run is None or any(m.kv_cache is not c for m, c in zip(modules, caches)):
            for layer, m in zip(self.layers, modules):
                bound, kv = layer._bound.get(args.form), layer._kv
                if kv is None or kv.whole is not m.kv_cache or bound is None:
                    return None
                if bound.cache is not layer._attention.rows_of(kv)[0]:
                    return None
            run = _sequence(self.layers, args, self._running)
            if run is None:
                return None
            if len(self._sequences) >= 256:
                self._sequences.clear()
            caches = tuple(m.kv_cache for m in modules)
            self._sequences[args.form] = (caches, run)
        normed, total = self.layers[0]._pre(x, residual)
        self._running[0] = step
        return run(
            *(normed, total, args.stage, *args.reads, *args.items, *args.sums),
            args.activation,
            *(args.normed, args.total, args.residual, torch.empty_like(x)),
        )

    def __call__(
        self, positions: Tensor, x: Tensor, residual: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        layers, modules = self.layers, self._attention_modules
        if modules is None:
            contexts = [layer._context(layer._name) for layer in layers]
            meta, _, _, slots = contexts[0]
            if meta is not None and all(
                c[0] is meta and c[3] is slots for c in contexts
            ):
                self._attention_modules = [c[1] for c in contexts]
            for layer in layers:
                x, residual = layer(positions, x, residual)
            return x, residual
        meta, _, _, slots = layers[0]._context(layers[0]._name)
        step = _step_of(meta, slots, positions)
        if _SEQUENCE and layers[0]._fused and meta is not None and slots is not None:
            first = layers[0]
            if first._kv is not None and first._kv.whole is modules[0].kv_cache:
                if not step.shared:
                    step.shared.append(
                        _step_args(first._attention, first._mlp, step, first._kv)
                    )
                done = self._run_sequence(step, x, residual)
                if done is not None:
                    return done
        last = layers[-1]
        for layer, module in zip(layers, modules):
            kv, whole = layer._kv, module.kv_cache
            if kv is None or kv.whole is not whole:
                kv = layer._kv_of(whole, module.isa) if whole.dim() == 4 else None
            x, residual = layer.run(step, kv, x, residual, layer is not last)
        return x, residual


# -- vLLM's side ---------------------------------------------------------------


class Architecture(NamedTuple):
    """vLLM's classes of a model whose layers have :class:`Layer`'s form."""

    layer: type
    attention: type
    mlp: type
    model: type


def _architectures() -> tuple[Architecture, ...]:
    from vllm.model_executor.models import llama
    from vllm.model_executor.models import qwen2
    from vllm.model_executor.models import qwen3
    from vllm.model_executor.models import qwen3_moe

    return (
        Architecture(
            llama.LlamaDecoderLayer,
            llama.LlamaAttention,
            llama.LlamaMLP,
            llama.LlamaModel,
        ),
        Architecture(
            qwen3.Qwen3DecoderLayer,
            qwen3.Qwen3Attention,
            qwen2.Qwen2MLP,
            qwen3.Qwen3Model,
        ),
        Architecture(
            qwen3_moe.Qwen3MoeDecoderLayer,
            qwen3_moe.Qwen3MoeAttention,
            qwen3_moe.Qwen3MoeSparseMoeBlock,
            qwen3_moe.Qwen3MoeModel,
        ),
    )


def _moe_of(mlp: torch.nn.Module) -> tuple | None:
    """A sparse MoE block's experts module of ours and its CPU router, or None
    (not a MoE block)."""
    if not hasattr(mlp, "experts") or not hasattr(mlp, "gate"):
        return None
    from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter

    experts = next(
        (m for m in mlp.modules() if getattr(m, "_hmd_moe", None) is not None), None
    )
    routers = {
        id(v): v
        for m in mlp.modules()
        for v in vars(m).values()
        if isinstance(v, CPURouter)
    }
    router = next(iter(routers.values())) if len(routers) == 1 else None
    return experts, router


def _why_not_moe(mlp: torch.nn.Module) -> str | None:
    """Why a sparse MoE block can't be taken, or None."""
    from vllm.model_executor.layers.linear import ReplicatedLinear

    experts, router = _moe_of(mlp)
    if experts is None:
        return "MoE experts not ours"
    if router is None:
        return "MoE without one CPU router"
    if (
        router.use_grouped_topk
        or router.scoring_func != "softmax"
        or router.custom_routing_function is not None
        or router.routed_scaling_factor != 1.0
        or router.e_score_correction_bias is not None
    ):
        return "MoE routing other than softmax top-k"
    if getattr(mlp, "shared_expert", None) is not None:
        return "MoE with shared experts"
    gate = mlp.gate
    if (
        not isinstance(gate, ReplicatedLinear)
        or getattr(gate, "_hmd_linear", None) is None
    ):
        return "MoE gate without our packed weight"
    if gate.bias is not None:
        return "MoE gate with a bias"
    if getattr(mlp, "tp_size", 1) != 1 or getattr(mlp, "ep_size", 1) != 1:
        return "MoE of a tensor or expert-parallel group"
    if getattr(mlp, "is_sequence_parallel", False):
        return "sequence-parallel MoE"
    return None


_QK_NORMS = ("q_norm", "k_norm")
# What an attention's forward may consist of. Anything else would be skipped
# without a word, with wrong results: such a layer is refused by name.
_ATTENTION_PARTS = {"qkv_proj", "o_proj", "rotary_emb", "attn", *_QK_NORMS}


def _why_not_norms(attn: torch.nn.Module) -> str | None:
    """Why the attention's parts beside the projections can't be taken, or None."""
    from vllm.model_executor.layers.layernorm import RMSNorm

    unknown = sorted({name for name, _ in attn.named_children()} - _ATTENTION_PARTS)
    if unknown:
        return f"attention with {', '.join(unknown)}"
    norms = [getattr(attn, name, None) for name in _QK_NORMS]
    if norms == [None, None]:
        return None
    for norm in norms:
        if type(norm) is not RMSNorm or norm.variance_size_override is not None:
            return f"q/k norm {type(norm).__name__}"
        if not norm.has_weight or norm.weight.shape != (attn.head_dim,):
            return "q/k norm without a weight per head element"
    if norms[0].variance_epsilon != norms[1].variance_epsilon:
        return "q and k norms of different eps"
    return None


def _why_not(layer: torch.nn.Module, vllm_config, arch: Architecture) -> str | None:
    """Why ``layer`` (of a forward we replace) can't be taken, or None."""
    from vllm.model_executor.layers.activation import SiluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.llama3_rope import (
        Llama3RotaryEmbedding,
    )

    why = _why_not_config(vllm_config)
    if why is not None:
        return why
    attn, mlp = layer.self_attn, layer.mlp
    if type(attn).forward is not arch.attention.forward:
        return f"attention {type(attn).__name__}"
    if type(mlp).forward is not arch.mlp.forward:
        return f"MLP {type(mlp).__name__}"
    why = _why_not_norms(attn)
    if why is not None:
        return why
    moe = _moe_of(mlp) is not None
    if moe:
        why = _why_not_moe(mlp)
        if why is not None:
            return why
    for linear, cls in (
        (attn.qkv_proj, QKVParallelLinear),
        (attn.o_proj, RowParallelLinear),
        *(
            ()
            if moe
            else (
                (mlp.gate_up_proj, MergedColumnParallelLinear),
                (mlp.down_proj, RowParallelLinear),
            )
        ),
    ):
        why = _why_not_linear(linear, cls)
        if why is not None:
            return why
    for norm in (layer.input_layernorm, layer.post_attention_layernorm):
        if type(norm) is not RMSNorm or norm.variance_size_override is not None:
            return f"norm {type(norm).__name__}"
    if not moe and not isinstance(mlp.act_fn, SiluAndMul):
        return f"activation {type(mlp.act_fn).__name__}"
    rope = attn.rotary_emb
    plain = (RotaryEmbedding, Llama3RotaryEmbedding)
    if type(rope) not in plain and type(rope).__base__ not in plain:
        return f"RoPE {type(rope).__name__}"
    if rope.rotary_dim != attn.head_dim or not rope.is_neox_style:
        return "partial or GPT-J RoPE"
    a = attn.attn
    if a.kv_sharing_target_layer_name is not None:
        return "shared KV cache"
    return _why_not_attention(a)


def _why_not_config(vllm_config) -> str | None:
    if vllm_config.lora_config is not None:
        return "LoRA"
    if vllm_config.kv_transfer_config is not None:
        return "KV transfer"
    return None


def _why_not_linear(linear: torch.nn.Module, cls: type) -> str | None:
    what = cls.__name__
    if type(linear) is not cls:
        return f"{what} is {type(linear).__name__}"
    if getattr(linear, "tp_size", 1) != 1:
        return f"{what} of a tensor-parallel group"
    if linear.skip_bias_add:
        return f"{what} with a separate bias"
    if getattr(linear, "_hmd_linear", None) is None:
        return f"{what} without our packed weight"
    return None


def _why_not_attention(a: torch.nn.Module) -> str | None:
    """Why vLLM's ``Attention`` can't be taken, or None."""
    from vllm.v1.attention.backend import AttentionType
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackendImpl

    impl = a.impl
    if type(impl) is not CPUAttentionBackendImpl:
        return f"attention backend {type(impl).__name__}"
    if a.attn_type != AttentionType.DECODER:
        return f"attention type {a.attn_type}"
    if a.kv_cache_update_bypass:
        return "KV cache update bypassed"
    if impl.kv_cache_dtype != "auto" or a.query_quant is not None:
        return f"KV cache dtype {impl.kv_cache_dtype}"
    if impl.alibi_slopes is not None or impl.sinks is not None:
        return "ALiBi or attention sinks"
    return None


def build(model: torch.nn.Module, vllm_config) -> None:
    """Our :class:`Layer` for every decoder layer of ``model`` we can take."""
    from . import gemma4

    by_forward = {a.layer.forward: a for a in _architectures()}
    found = 0
    for module in model.modules():
        arch = by_forward.get(type(module).forward)
        if arch is None:
            continue
        found += 1
        why = _why_not(module, vllm_config, arch)
        if why is not None:
            NOT_TAKEN[f"layer: {why}"] += 1
            stats.event(f"layer_fallback:{why}")
            continue
        with torch.inference_mode(False):
            LAYERS.append(Layer(module))
        module._hmd_layer = len(LAYERS) - 1
        # The blocks hold the packs they use; the modules' own linears are gone.
        mlp = module.mlp
        for linear in (
            module.self_attn.qkv_proj,
            module.self_attn.o_proj,
            *(
                (mlp.gate,)
                if _moe_of(mlp) is not None
                else (mlp.gate_up_proj, mlp.down_proj)
            ),
        ):
            ops.LINEARS[linear._hmd_linear] = None
        stats.event("layer_hmd")
    if found and switches.STACK:
        _stack(model, found, vllm_config)
    if not found and not gemma4.build(model, vllm_config):
        NOT_TAKEN[
            f"model: {type(model).__name__} has no layers of a known forward"
        ] += 1


def _stack(model: torch.nn.Module, found: int, vllm_config) -> None:
    """One op for all layers, if every layer is ours and nothing reads the states
    between them (pipeline stages, draft models)."""
    models = tuple(a.model for a in _architectures())
    taken = [m for m in model.modules() if getattr(m, "_hmd_layer", None) is not None]
    several = sum(isinstance(m, models) for m in model.modules()) != 1
    why = stack.why_not(len(taken), found, vllm_config, (("several models", several),))
    if why is not None:
        NOT_TAKEN[f"stack: {why}"] += 1
        return
    layers = [LAYERS[m._hmd_layer] for m in taken]
    kind = stack_of(layers)
    if kind is stack.PairStack:
        stats.event("layer_stack_generic")
    stack.take(taken, "_hmd_layer", kind(layers), LAYERS)


def stack_of(layers: list[Layer]) -> type:
    """The stack of ``layers``: the shared one (:mod:`.stack`) where every
    layer can give its calls and one has a MoE block (the bound calls take
    none) or with ``HMD_VLLM_LAYER_GENERIC=1``, else the bound calls'
    (:class:`Stack`)."""
    moe = any(type(layer._mlp) is MoEMLP for layer in layers)
    if (moe or switches.GENERIC) and all(layer.stackable for layer in layers):
        return stack.PairStack
    return Stack


def _forward(original):
    """A decoder layer's forward: our op where the layer is taken."""

    def forward(self, positions, hidden_states, residual):
        layer = getattr(self, "_hmd_layer", None)
        if layer is None:
            return original(self, positions, hidden_states, residual)
        if layer < 0:  # its stack has run
            return hidden_states, residual
        return torch.ops.hmd.decoder_layer(positions, hidden_states, residual, layer)

    return forward


def install() -> None:
    """At plugin load: the op, the layers' forward, and :func:`build` after a
    model is loaded (its weights packed, nothing traced yet)."""
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    from helion_mlir_cpu_utils import vllm_prepared

    from . import gemma4

    global _LIB, REFUSED
    REFUSED = vllm_prepared.REFUSED
    lib = _LIB = torch.library.Library("hmd", "FRAGMENT")
    lib.define(
        "decoder_layer(Tensor positions, Tensor x, Tensor? residual, int layer)"
        " -> (Tensor, Tensor)"
    )

    def decoder_layer(positions, x, residual, layer):
        return LAYERS[layer](positions, x, residual)

    lib.impl("decoder_layer", decoder_layer, "CPU")

    @torch.library.register_fake("hmd::decoder_layer", lib=lib)
    def _(positions, x, residual, layer):
        return torch.empty_like(x), torch.empty_like(x)

    for arch in _architectures():
        arch.layer.forward = _forward(arch.layer.forward)
    gemma4.install(lib)
    load = BaseModelLoader.load_model

    def load_model(self, vllm_config, *args, **kwargs):
        model = load(self, vllm_config, *args, **kwargs)
        build(model, vllm_config)
        return model

    BaseModelLoader.load_model = load_model

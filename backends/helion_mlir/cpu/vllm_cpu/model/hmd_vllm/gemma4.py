"""Family ``layer`` for Gemma 4's text decoder layers: one op of ours per layer.

``Gemma4DecoderLayer``'s forward becomes ``hmd::gemma4_layer``, whose body,
:class:`Gemma4Layer`, is::

    x = norm(h)
    a = attention(x, step, kv)
    r, x = norm_add_norm(a, h)  # post-attention norm, + h, pre-feedforward norm
    h = tail(mlp(x), r, per-layer inputs)  # norm, + r, per-layer input, scalar

and the model's scaled token embedding and per-layer inputs (``[T, layers, P]``) are
``hmd::scaled_embedding`` and ``hmd::gemma4_inputs`` (:class:`Inputs`).

Layers differ in head size, window and KV group, and some project only q and read
the cache an earlier layer wrote in the same step. There are no separate kernels to
fall back to: a layer we can't take keeps vLLM's forward, counted with its reason
(``layer.NOT_TAKEN``). Layers with a mixture of experts next to the MLP (e.g.
gemma-4-26B-A4B) are :mod:`.gemma4_moe`'s.
"""

from __future__ import annotations

import functools
import os
from typing import TYPE_CHECKING

import torch

from . import gemma4_moe
from . import ops
from . import stats
from .layer import KV
from .layer import NOT_TAKEN
from .layer import AttentionSpec
from .layer import FusedAttention
from .layer import Step
from .layer import UnsupportedError
from .layer import _step_of
from .layer import _why_not_attention
from .layer import _why_not_config
from .layer import _why_not_linear
from .layer import kv_of
from .layer import linear_of

if TYPE_CHECKING:
    from torch import Tensor

LAYERS: list = []
"""Our :class:`Gemma4Layer` of each layer taken, and a :class:`Stack` of them."""
INPUTS: list[Inputs] = []
_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "post_feedforward_layernorm",
    "post_per_layer_input_norm",
)


class Inputs:
    """The per-layer inputs of one model's layers, and their last result."""

    def __init__(self, model: torch.nn.Module) -> None:
        """``model``: vLLM's ``Gemma4SelfDecoderLayers``."""
        from helion_mlir_cpu_utils.vllm_gemma4_inputs import LayerInputs

        config = model.config
        self._call = LayerInputs(
            linear_of(model.per_layer_model_projection),
            model.embed_tokens_per_layer.weight.data,
            model.per_layer_projection_norm.weight.data,
            config.num_hidden_layers,
            model.vocab_size_per_layer_input,
            float(model.embed_scale_per_layer),
            float(model.per_layer_projection_scale),
            float(model.per_layer_input_scale),
            model.per_layer_projection_norm.variance_epsilon,
        )
        self.layers = config.num_hidden_layers
        self.last: Tensor | None = None

    def __call__(self, ids: Tensor, embedded: Tensor) -> Tensor:
        self.last = self._call(ids, embedded)
        return self.last


def every_layers_inputs(
    one: Tensor, layer: int, layers: int, alone: bool = False
) -> Tensor:
    """The ``[T, layers, P]`` that has layer ``layer``'s inputs ``one`` ``[T, P]`` at its
    place (``layers``: the model's layer count). The compiled graph passes a slice by
    its address only: if that's the one in the last result of :class:`Inputs` (kept,
    so nothing else can be there), that result. Else, for a layer that runs ``alone``
    and reads only its own, a new tensor with the other layers' inputs zero; for
    several layers (the stack) an error, as the later ones would read zeros."""
    tokens, width = one.shape
    for made in INPUTS:
        whole = made.last
        if (
            whole is not None
            and whole.shape == (tokens, made.layers, width)
            and one.data_ptr()
            == whole.data_ptr() + layer * width * whole.element_size()
            and (tokens == 1 or one.stride(0) == made.layers * width)
            and one.stride(1) == 1
        ):
            return whole
    if not alone:
        raise RuntimeError(
            "gemma4: the per-layer inputs are not the last result of ours, and the "
            "layers after the first one would read zeros"
        )
    stats.event("gemma4_inputs_copied")
    whole = one.new_zeros((tokens, layers, width))
    whole[:, layer] = one
    return whole


class Gemma4Layer:
    """A layer's computation (see the module docstring)."""

    def __init__(self, layer: torch.nn.Module) -> None:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        try:
            from helion_mlir_cpu_utils import vllm_gemma4_layer as kernels
            from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP
            from helion_mlir_cpu_utils.vllm_norm import rms_norm
        except ImportError as e:
            raise UnsupportedError(f"no {e.name} in this kernel tree") from e
        attn, mlp = layer.self_attn, layer.mlp
        shared = attn.is_kv_shared_layer
        self._context = get_attention_context
        self._name = attn.attn.layer_name
        self._kv: KV | None = None
        self.index = layer.layer_idx
        self.layers = 0
        """The model's layer count (set by :func:`build`)."""
        self._norm, self._between = rms_norm, kernels.norm_add_norm
        weights = [getattr(layer, name).weight.data for name in _NORMS]
        self._input_weight, self._post_attention, self._pre_mlp = weights[:3]
        self._eps = layer.input_layernorm.variance_epsilon
        self._width = layer.hidden_size
        self._attention = FusedAttention(
            AttentionSpec(
                linear_of(attn.q_proj if shared else attn.qkv_proj),
                None,
                linear_of(attn.o_proj),
                None,
                attn.num_heads,
                attn.num_kv_heads,
                attn.head_dim,
                attn.attn.impl.scale,
                attn.attn.impl.sliding_window,
                attn.attn.impl.logits_soft_cap,
                attn.rotary_emb,
                attn.q_norm.weight.data,
                None if shared else attn.k_norm.weight.data,
                attn.q_norm.variance_epsilon,
                norm_v=not shared,
                stores_kv=not shared,
            ),
            windows=True,
        )
        try:
            self._mlp = PrepackedGatedMLP(
                linear_of(mlp.gate_up_proj).unpacked_weight(),
                linear_of(mlp.down_proj).unpacked_weight(),
                "gelu_tanh_and_mul",
            )
            self._tail = kernels.LayerTail(
                weights[3],
                linear_of(layer.per_layer_input_gate).unpacked_weight(),
                linear_of(layer.per_layer_projection).unpacked_weight(),
                weights[4],
                layer.layer_scalar.data,
                self.index,
                self._eps,
            )
        except ValueError as e:
            raise UnsupportedError(str(e)) from e

    def __call__(self, positions: Tensor, h: Tensor, inputs: Tensor) -> Tensor:
        return self.run(
            positions,
            h,
            every_layers_inputs(inputs, self.index, self.layers, alone=True),
        )

    def context(self) -> tuple:
        """The step's (metadata, slots, KV) of this layer's attention."""
        metadata, attn, whole, slots = self._context(self._name)
        kv = self._kv
        if kv is None or kv.whole is not whole:
            kv = self._kv = kv_of(whole, attn.isa) if whole.dim() == 4 else None
        return metadata, slots, kv

    def run(self, positions: Tensor, h: Tensor, inputs: Tensor) -> Tensor:
        """The layer with every layer's inputs ``[T, layers, P]``."""
        metadata, slots, kv = self.context()
        step = _step_of(metadata, slots, positions)
        x = self._norm(h, self._input_weight, self._eps)
        a = self._attention(x, step, kv)
        r, x = self._between(a, h, self._post_attention, self._pre_mlp, self._eps)
        return self._tail(self._mlp(x), r, inputs)

    def forms(self, rows: int, step: Step, kv: KV, layers: int) -> tuple | None:
        """The :class:`Form` of each of the layer's five calls for ``rows`` rows
        and ``step``'s plan, or None while one has none (not compiled yet). Where
        the MLP stages its input, its form is the MLP's own (Python) call."""
        from helion_mlir_cpu_utils import vllm_gemma4_layer as kernels
        from helion_mlir_cpu_utils.vllm_mlp import run_rows
        from helion_mlir_cpu_utils.vllm_norm import rms_norm_form
        from helion_mlir_cpu_utils.vllm_prepared import Form

        spec = self._attention.spec
        mlp = self._mlp.form(rows)
        if mlp is None and run_rows(rows) != rows:
            # Rows whose MLP stages its input: its own call, in Python.
            mlp = Form(("staged mlp", rows, id(self._mlp)), self._mlp, ("x",), (), None)
        cache, k_row, v_row = self._attention.rows_of(kv)
        made = (
            rms_norm_form(torch.bfloat16, self._width, self._input_weight, self._eps),
            self._attention._call.form(
                rows,
                spec.cos_sin(torch.bfloat16),
                cache,
                kv.block_size,
                k_row,
                v_row,
                step.plan.q_tile,
                spec.scale,
            ),
            kernels.norm_add_norm_form(
                self._width, self._eps, self._post_attention, self._pre_mlp
            ),
            mlp,
            self._tail.form(rows, layers),
        )
        return None if any(f is None for f in made) else made


# -- all layers as one op, their calls as one native sequence ---------------------

_STACK = os.environ.get("HMD_VLLM_LAYER_STACK", "0") == "1"
_SEQUENCE = os.environ.get("HMD_VLLM_LAYER_SEQUENCE", "0") == "1"
# Token counts up to which the tensors between the calls are kept (default: the
# scheduler's limit, set by :func:`build`). New ones would come from the allocator in
# every layer.
_KEPT_ROWS = [int(os.environ.get("HMD_VLLM_LAYER_KEPT_ROWS", "0"))]
# Sets of the norm's total and output that the layers take in turn: a set is
# rewritten _KEPT_SETS layers after the threads of the next calls read it
# (rewriting memory that many threads just read is slow).
_KEPT_SETS = int(os.environ.get("HMD_VLLM_LAYER_KEPT_SETS", "3"))


@functools.cache
def _kept(width: int) -> tuple[Tensor, ...]:
    """The kept tensors of ``_KEPT_ROWS`` rows: the norm's totals and outputs
    (``_KEPT_SETS`` each), and two layers' outputs taking turns."""
    with torch.inference_mode(False):
        return tuple(
            torch.empty(_KEPT_ROWS[0], width, dtype=torch.bfloat16)
            for _ in range(2 * _KEPT_SETS + 2)
        )


def _or(call, fallback, what: str) -> tuple:
    """``call`` and the sequence's fallback for it: a refusal is counted, then the
    form's checked path runs. A call that isn't a prepared native one (timed for a
    host split) answers REFUSED itself."""
    from . import layer as hook

    def counted(*args):
        NOT_TAKEN[f"bound call refused: {what}"] += 1
        return fallback(*args)

    if type(call).__name__ == "PreparedRun":
        return call, counted

    def either(*args):
        out = call(*args)
        return counted(*args) if out is hook.REFUSED else out

    return either, None


class Stack:
    """All Gemma 4 layers of a model as one op (``HMD_VLLM_LAYER_STACK=1``): the
    first layer's op runs them all, the others' forwards pass their input on. With
    ``HMD_VLLM_LAYER_SEQUENCE=1`` a step's calls of every layer run as one native
    sequence where each call has a :class:`Form` for the step's rows."""

    def __init__(self, layers: list[Gemma4Layer]) -> None:
        self.layers = layers
        self._sequences: dict[tuple, tuple] = {}
        """By (rows, each attention set's q_tile): the layers' KV caches when made,
        the step tensors' sets and the sequence."""

    def __call__(self, positions: Tensor, h: Tensor, inputs: Tensor) -> Tensor:
        first = self.layers[0]
        inputs = every_layers_inputs(inputs, first.index, first.layers)
        if _SEQUENCE:
            done = self._run_sequence(positions, h, inputs)
            if done is not None:
                return done
        for layer in self.layers:
            h = layer.run(positions, h, inputs)
        return h

    def _contexts(self, positions: Tensor) -> list | None:
        """Per layer: (step, KV); None in a warm-up without requests. Each
        step's plan has its work items, so its ``q_tile`` is the step's (a
        prefill's plan gets them at its first call otherwise)."""
        from helion_mlir_cpu_utils.vllm_attn_block import _step_arrays

        out = []
        for layer in self.layers:
            metadata, slots, kv = layer.context()
            if metadata is None or kv is None:
                return None
            step = _step_of(metadata, slots, positions)
            _step_arrays(step.plan, kv.block_size)
            out.append((step, kv))
        return out

    def _run_sequence(self, positions: Tensor, h: Tensor, inputs: Tensor):
        rows = int(h.shape[0])
        if rows > _KEPT_ROWS[0] or h.dtype != torch.bfloat16:
            return None
        contexts = self._contexts(positions)
        if contexts is None:
            return None
        key = (rows, *(step.plan.q_tile for step, _ in contexts))
        made = self._sequences.get(key)
        caches = tuple(kv.whole for _, kv in contexts)
        if made is None or any(a is not b for a, b in zip(made[0], caches)):
            made = self._sequence(rows, contexts, inputs.shape[1])
            if made is None:
                return None
            if len(self._sequences) >= 256:
                self._sequences.clear()
            self._sequences[key] = made = (caches, *made)
        _, sets, run = made
        from helion_mlir_cpu_utils.vllm_gemma4_layer import step_slots

        values = []
        for at, (layer, cos_sin) in sets:
            step, kv = contexts[at]
            spec = layer._attention.spec
            slots = step_slots(
                step.plan,
                step.positions,
                step.slots if spec.stores_kv else None,
                step.block_table,
                step.query_start_loc,
                step.seq_lens,
                kv.block_size,
                layer._attention.rows_of(kv)[0],
                cos_sin,
                (spec.q_heads, spec.kv_heads, spec.head_dim),
            )
            values.extend(slots[name] for name in _STEP_NAMES)
        kept = [t[:rows] for t in _kept(int(h.shape[1]))]
        return run(h, inputs, *kept, torch.empty_like(h), *values)[0]

    def _sequence(self, rows: int, contexts: list, layers: int) -> tuple | None:
        """The step tensors' sets and the prepared sequence of every layer's five
        calls for ``rows`` rows; None while a call has no form."""
        from helion_mlir_backend import prepared_sequence

        forms = [
            layer.forms(rows, step, kv, layers)
            for layer, (step, kv) in zip(self.layers, contexts)
        ]
        if any(f is None for f in forms):
            return None
        # One set of step tensors per KV group (same plan), RoPE table and heads; the
        # slots set by the group's first layer that stores keys and values.
        sets, set_of = [], []
        by = {}
        for at, (layer, (step, kv)) in enumerate(zip(self.layers, contexts)):
            spec = layer._attention.spec
            table = spec.cos_sin(torch.bfloat16)
            k = (
                id(step),
                id(table),
                spec.q_heads,
                spec.kv_heads,
                spec.head_dim,
                spec.stores_kv,
            )
            if k not in by:
                by[k] = len(sets)
                sets.append((at, (layer, table)))
            set_of.append(by[k])
        held, calls = {}, []
        n = len(self.layers)
        for i, (layer, made) in enumerate(zip(self.layers, forms)):
            norm, attention, between, mlp, tail = made
            h_in = "h" if i == 0 else f"h {(i - 1) % 2}"
            h_out = "h out" if i == n - 1 else f"h {i % 2}"
            total, normed = f"total {i % _KEPT_SETS}", f"normed {i % _KEPT_SETS}"
            step_names = {name: f"set {set_of[i]} {name}" for name in _STEP_NAMES}
            cache = layer._attention.rows_of(contexts[i][1])[0]
            names = [
                ({"x": h_in}, norm, "x", "input norm"),
                (
                    {"x": "x", **step_names, "cache": ("cache", i, cache)},
                    attention,
                    "a",
                    "attention block",
                ),
                (
                    {"x": "a", "residual": h_in, "total": total, "out": normed},
                    between,
                    None,
                    "norm, add, norm",
                ),
                ({"x": normed}, mlp, "m", "MLP"),
                (
                    {"x": "m", "residual": total, "inputs": "inputs", "out": h_out},
                    tail,
                    None,
                    "tail",
                ),
            ]
            for mapping, form, result, what in names:
                args = []
                for k, arg in enumerate(form.args):
                    if isinstance(arg, str):
                        bound = mapping.get(arg)
                        if bound is None:
                            return None  # (a slot this hook doesn't know)
                        if isinstance(bound, tuple):  # a tensor held per layer
                            held[bound[:2]] = bound[2]
                            bound = bound[:2]
                        args.append(bound)
                    else:
                        held[("held", i, what, k)] = arg
                        args.append(("held", i, what, k))
                call, fallback = _or(form.call, form.fallback, what)
                if form.results and result is not None:
                    return None
                calls.append(
                    (call, tuple(args), result if not form.results else None, fallback)
                )
        varying = (
            "h",
            "inputs",
            *(f"total {k}" for k in range(_KEPT_SETS)),
            *(f"normed {k}" for k in range(_KEPT_SETS)),
            "h 0",
            "h 1",
            "h out",
            *(f"set {k} {name}" for k in range(len(sets)) for name in _STEP_NAMES),
        )
        stats.event("layer_sequence")
        return sets, prepared_sequence(calls, held, varying, ("h out",))


_STEP_NAMES = (
    "positions",
    "cos_sin",
    "slots",
    "block_table",
    *(f"step {i}" for i in range(6)),
    "query_start_loc",
    "seq_lens",
)


_PARTS = {"self_attn", "mlp", *_NORMS, "per_layer_input_gate", "per_layer_projection"}
_ATTENTION = {"o_proj", "q_norm", "rotary_emb", "attn"}


def _parts_of(module: torch.nn.Module) -> set[str]:
    return {name for name, _ in module.named_children()}


def _why_not(layer: torch.nn.Module, vllm_config) -> str | None:
    """Why ``layer`` can't be taken, or None."""
    from vllm.model_executor.layers.activation import GeluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
        Gemma4RotaryEmbedding,
    )
    from vllm.model_executor.models.gemma4 import Gemma4Attention
    from vllm.model_executor.models.gemma4 import Gemma4MLP

    why = _why_not_config(vllm_config)
    if why is not None:
        return why
    attn, mlp = layer.self_attn, layer.mlp
    if type(attn) is not Gemma4Attention or type(mlp) is not Gemma4MLP:
        return f"{type(attn).__name__} and {type(mlp).__name__}"
    shared = attn.is_kv_shared_layer
    own = {"q_proj"} if shared else {"qkv_proj", "k_norm", "v_norm"}
    # (Mixtures of experts and layers without per-layer inputs end here.)
    for module, parts in ((layer, _PARTS), (attn, _ATTENTION | own)):
        unknown = _parts_of(module) ^ parts
        if unknown:
            return f"{type(module).__name__} with or without {sorted(unknown)}"
    for linear, cls in (
        (attn.q_proj, ColumnParallelLinear)
        if shared
        else (attn.qkv_proj, QKVParallelLinear),
        (attn.o_proj, RowParallelLinear),
        (mlp.gate_up_proj, MergedColumnParallelLinear),
        (mlp.down_proj, RowParallelLinear),
        (layer.per_layer_input_gate, ReplicatedLinear),
        (layer.per_layer_projection, ReplicatedLinear),
    ):
        why = _why_not_linear(linear, cls)
        if why is not None:
            return why
        if linear.bias is not None:
            return f"{cls.__name__} with a bias"
    width, eps = layer.hidden_size, layer.input_layernorm.variance_epsilon
    norms = [(getattr(layer, name), width, True) for name in _NORMS]
    norms.append((attn.q_norm, attn.head_dim, True))
    if not shared:
        norms.append((attn.k_norm, attn.head_dim, True))
        norms.append((attn.v_norm, attn.head_dim, False))
    for norm, size, has_weight in norms:
        if type(norm) is not RMSNorm or norm.variance_size_override is not None:
            return f"norm {type(norm).__name__}"
        if norm.has_weight is not has_weight or norm.weight.shape != (size,):
            return "a norm with another weight"
        if norm.variance_epsilon != eps:
            return "norms of different eps"
    if type(mlp.act_fn) is not GeluAndMul or mlp.act_fn.approximate != "tanh":
        return f"activation {type(mlp.act_fn).__name__}"
    # Layers with a window have the plain one; both rotate the whole head. (The rope
    # family's replacement is a subclass.)
    rope, ropes = attn.rotary_emb, (RotaryEmbedding, Gemma4RotaryEmbedding)
    known = type(rope) in ropes or type(rope).__base__ in ropes
    if not known or not rope.is_neox_style:
        return f"RoPE {type(rope).__name__}"
    if rope.rotary_dim != attn.head_dim:
        return "partial RoPE"
    if (attn.attn.kv_sharing_target_layer_name is not None) is not shared:
        return "shared KV cache"
    return _why_not_attention(attn.attn)


def build(model: torch.nn.Module, vllm_config) -> int:
    """Our :class:`Gemma4Layer` for every layer of ``model`` we can take; returns how
    many there are of vLLM's."""
    from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer

    found = [m for m in model.modules() if type(m) is Gemma4DecoderLayer]
    if found and all(gemma4_moe.is_moe(m) for m in found):
        gemma4_moe.build(found, vllm_config)
        _build_embedding(model)
        return len(found)
    # (Weights kept at load for MoE layers that no MoE layer op takes.)
    gemma4_moe.drop_kept(model.modules())
    if not _KEPT_ROWS[0]:
        _KEPT_ROWS[0] = vllm_config.scheduler_config.max_num_batched_tokens
    for module in found:
        why = _why_not(module, vllm_config)
        if why is None:
            try:
                with torch.inference_mode(False):
                    LAYERS.append(Gemma4Layer(module))
            except UnsupportedError as e:
                why = str(e)
        if why is not None:
            NOT_TAKEN[f"layer: {why}"] += 1
            stats.event(f"layer_fallback:{why}")
            continue
        LAYERS[-1].layers = vllm_config.model_config.hf_text_config.num_hidden_layers
        module._hmd_layer = len(LAYERS) - 1
        # The kernels hold the packs they use; the modules' own linears are gone.
        attn, mlp = module.self_attn, module.mlp
        for linear in (
            attn.q_proj if attn.is_kv_shared_layer else attn.qkv_proj,
            attn.o_proj,
            mlp.gate_up_proj,
            mlp.down_proj,
            module.per_layer_input_gate,
            module.per_layer_projection,
        ):
            ops.LINEARS[linear._hmd_linear] = None
        stats.event("layer_hmd")
    if found:
        inputs = _build_inputs(model, vllm_config)
        if _STACK:
            _stack(found, vllm_config, inputs)
    return len(found)


def _build_embedding(model: torch.nn.Module) -> None:
    """The scaled token embedding on our kernel for a model without per-layer
    inputs (e.g. gemma-4-26B-A4B)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

    # (In the multimodal wrapper, its language model.)
    model = next((m for m in model.modules() if type(m) is Gemma4ForCausalLM), model)
    decoder = model.model.self_decoder if type(model) is Gemma4ForCausalLM else None
    table = None if decoder is None else decoder.embed_tokens
    why = (
        f"model {type(model).__name__}"
        if decoder is None
        else f"embedding {type(table).__name__}"
        if type(table) is not VocabParallelEmbedding or table.tp_size != 1
        else f"embedding of {table.weight.dtype}"
        if table.weight.dtype != torch.bfloat16
        else None
    )
    if why is not None:
        NOT_TAKEN[f"embedding: {why}"] += 1
        return
    model.model._hmd_embed = True


def _stack(found: list, vllm_config, inputs: bool) -> None:
    """One op for all layers, if every layer is ours, the per-layer inputs are ours
    (the stack reads every layer's from the first layer's input) and the layers run
    one after another on the same tokens (no pipeline stages, draft model or YOCO
    fast prefill)."""
    taken = [m for m in found if getattr(m, "_hmd_layer", None) is not None]
    why = (
        "a layer not taken"
        if len(taken) != len(found)
        else "per-layer inputs not ours"
        if not inputs
        else "a speculative config"
        if vllm_config.speculative_config is not None
        else "pipeline stages"
        if vllm_config.parallel_config.pipeline_parallel_size != 1
        else "fast prefill of shared KV"
        if vllm_config.cache_config.kv_sharing_fast_prefill
        else None
    )
    if why is not None:
        NOT_TAKEN[f"stack: {why}"] += 1
        return
    LAYERS.append(Stack([LAYERS[m._hmd_layer] for m in taken]))
    for m in taken:
        m._hmd_layer = -1
    taken[0]._hmd_layer = len(LAYERS) - 1
    stats.event("layer_stack")


def _why_not_inputs(model: torch.nn.Module) -> str | None:
    """Why the inputs of vLLM's ``Gemma4SelfDecoderLayers`` can't be taken, or None."""
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import ColumnParallelLinear
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    if model.embed_tokens_per_layer is None or model.per_layer_model_projection is None:
        return "no per-layer inputs"
    for table in (model.embed_tokens, model.embed_tokens_per_layer):
        if type(table) is not VocabParallelEmbedding or table.tp_size != 1:
            return f"embedding {type(table).__name__}"
        if table.weight.dtype != torch.bfloat16:
            return f"embedding of {table.weight.dtype}"
    why = _why_not_linear(model.per_layer_model_projection, ColumnParallelLinear)
    if why is not None:
        return why
    if model.per_layer_model_projection.bias is not None:
        return "projection with a bias"
    norm = model.per_layer_projection_norm
    if type(norm) is not RMSNorm or norm.variance_size_override is not None:
        return f"norm {type(norm).__name__}"
    if norm.weight.shape != (model.hidden_size_per_layer_input,):
        return "norm of another size"
    return None


def _build_inputs(model: torch.nn.Module, vllm_config) -> bool:
    """Our :class:`Inputs` where the text model makes them itself (in a multimodal
    wrapper other code reads what its methods return, and YOCO's fast prefill
    gathers them by rows); whether they were taken."""
    from vllm.model_executor.models.gemma4 import Gemma4ForCausalLM

    decoder = model.model.self_decoder if type(model) is Gemma4ForCausalLM else None
    why = (
        f"model {type(model).__name__}"
        if decoder is None
        else "fast prefill of shared KV"
        if vllm_config.cache_config.kv_sharing_fast_prefill
        else _why_not_inputs(decoder)
    )
    if why is None:
        try:
            with torch.inference_mode(False):
                INPUTS.append(Inputs(decoder))
        except (ImportError, ValueError) as e:
            why = str(e)
    if why is not None:
        NOT_TAKEN[f"per-layer inputs: {why}"] += 1
        return False
    model.model._hmd_inputs = len(INPUTS) - 1
    ops.LINEARS[decoder.per_layer_model_projection._hmd_linear] = None
    return True


def install(lib: torch.library.Library) -> None:
    """The op in ``lib`` and the layers' forward; :func:`build` follows once a model
    is loaded."""
    from vllm.model_executor.models.gemma4 import Gemma4DecoderLayer
    from vllm.model_executor.models.gemma4 import Gemma4Model

    _install_inputs(lib, Gemma4Model)
    gemma4_moe.install(lib)
    lib.define(
        "gemma4_layer(Tensor positions, Tensor x, Tensor inputs, int layer) -> Tensor"
    )

    def gemma4_layer(positions, x, inputs, layer):
        return LAYERS[layer](positions, x, inputs)

    lib.impl("gemma4_layer", gemma4_layer, "CPU")

    @torch.library.register_fake("hmd::gemma4_layer", lib=lib)
    def _(positions, x, inputs, layer):
        return torch.empty_like(x)

    original = Gemma4DecoderLayer.forward

    def forward(
        self, positions, hidden_states, residual, per_layer_input=None, **kwargs
    ):
        moe = getattr(self, "_hmd_moe_layer", None)
        if moe is not None:
            h = torch.ops.hmd.gemma4_moe_layer(positions, hidden_states, moe)
            return h, None
        layer = getattr(self, "_hmd_layer", None)
        if layer is None:
            return original(
                self, positions, hidden_states, residual, per_layer_input, **kwargs
            )
        if per_layer_input is None:
            # (vLLM's forward would skip the per-layer input, and our kernels hold
            # the layer's weights now: neither can run it.)
            raise UnsupportedError(
                f"Gemma 4 layer {self.layer_idx} is ours but got no per-layer input"
            )
        if layer < 0:  # its stack has run
            return hidden_states, None
        h = torch.ops.hmd.gemma4_layer(positions, hidden_states, per_layer_input, layer)
        return h, None

    Gemma4DecoderLayer.forward = forward


def _install_inputs(lib: torch.library.Library, model: type) -> None:
    """The embeddings' ops, and ``Gemma4Model``'s methods that make the embeddings."""
    from helion_mlir_cpu_utils.vllm_embed import embedding

    lib.define("scaled_embedding(Tensor ids, Tensor weight, Tensor scale) -> Tensor")
    lib.define("gemma4_inputs(Tensor ids, Tensor embedded, int model) -> Tensor")
    lib.impl("scaled_embedding", embedding, "CPU")
    lib.impl("gemma4_inputs", lambda ids, x, model: INPUTS[model](ids, x), "CPU")

    @torch.library.register_fake("hmd::scaled_embedding", lib=lib)
    def _(ids, weight, scale):
        return weight.new_empty((ids.shape[0], weight.shape[1]))

    @torch.library.register_fake("hmd::gemma4_inputs", lib=lib)
    def _(ids, embedded, model):
        made = INPUTS[model]._call
        return embedded.new_empty((ids.shape[0], made.layers, made.width))

    embed, get, project = (
        model.embed_input_ids,
        model.get_per_layer_inputs,
        model.project_per_layer_inputs,
    )

    def embed_input_ids(self, input_ids):
        ours = getattr(self, "_hmd_inputs", None) is not None or getattr(
            self, "_hmd_embed", False
        )
        if not ours or input_ids.dim() != 1:
            return embed(self, input_ids)
        decoder = self.self_decoder
        return torch.ops.hmd.scaled_embedding(
            input_ids, decoder.embed_tokens.weight, decoder.normalizer
        )

    def get_per_layer_inputs(self, input_ids):
        if getattr(self, "_hmd_inputs", None) is None or input_ids.dim() != 1:
            return get(self, input_ids)
        return input_ids  # for project_per_layer_inputs, which reads the table itself

    def project_per_layer_inputs(self, inputs_embeds, per_layer_inputs):
        made = getattr(self, "_hmd_inputs", None)
        if made is None or per_layer_inputs is None or per_layer_inputs.dim() != 1:
            return project(self, inputs_embeds, per_layer_inputs)
        return torch.ops.hmd.gemma4_inputs(per_layer_inputs, inputs_embeds, made)

    model.embed_input_ids = embed_input_ids
    model.get_per_layer_inputs = get_per_layer_inputs
    model.project_per_layer_inputs = project_per_layer_inputs

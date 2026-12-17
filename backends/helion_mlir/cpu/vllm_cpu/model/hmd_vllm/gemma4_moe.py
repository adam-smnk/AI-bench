"""Family ``layer`` for Gemma 4's decoder layers with a mixture of experts next
to the MLP (gemma-4-26B-A4B): one op of ours per layer, ``hmd::gemma4_moe_layer``
(with ``HMD_VLLM_LAYER_STACK=1``, all layers as one op on the shared layer stack,
:mod:`.stack`), whose body, :class:`Gemma4MoELayer`, is::

    x = norm(h)
    a = attention(x, step, kv)  # CellGemma's fused block
    r, x1, x2, xr = norm_add_norms(a, h)  # + h; the MLP's, experts', router's norms
    m = mlp(x1)
    w, ids = router(xr)  # softmax, top k, renormalized, scaled
    e = experts(x2, w, ids)
    h = moe_tail(m, e, r)  # two norms, sum, norm, + r, scalar

The experts' weights are taken before vLLM packs them for its own kernel
(:func:`install`). A layer we can't take keeps vLLM's forward, counted with its
reason (``layer.NOT_TAKEN``).
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch

from . import ops
from . import stack
from . import stats
from . import switches
from .layer import NOT_TAKEN
from .layer import AttentionSpec
from .layer import FusedAttention
from .layer import UnsupportedError
from .layer import _step_of
from .layer import _why_not_attention
from .layer import _why_not_config
from .layer import _why_not_linear
from .layer import kv_of
from .layer import linear_of

if TYPE_CHECKING:
    from torch import Tensor

_NORMS = (
    "input_layernorm",
    "post_attention_layernorm",
    "pre_feedforward_layernorm",
    "pre_feedforward_layernorm_2",
    "post_feedforward_layernorm_1",
    "post_feedforward_layernorm_2",
    "post_feedforward_layernorm",
)
_PARTS = {"self_attn", "mlp", "router", "experts", *_NORMS}
_ATTENTION = {"qkv_proj", "o_proj", "q_norm", "k_norm", "v_norm", "rotary_emb", "attn"}


class Gemma4MoELayer:
    """A layer's computation (see the module docstring)."""

    def __init__(self, layer: torch.nn.Module, top_k: int) -> None:
        from vllm.model_executor.layers.attention.attention import get_attention_context

        try:
            from helion_mlir_cpu_utils import vllm_gemma4_moe as kernels
            from helion_mlir_cpu_utils.vllm_mlp import PrepackedGatedMLP
            from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE
            from helion_mlir_cpu_utils.vllm_norm import rms_norm
        except ImportError as e:
            raise UnsupportedError(f"no {e.name} in this kernel tree") from e
        attn, mlp, router, experts = (
            layer.self_attn,
            layer.mlp,
            layer.router,
            layer.experts,
        )
        experts = routed(experts)
        if experts is None:
            raise UnsupportedError("the experts' weights weren't kept")
        packed = getattr(experts, "_hmd_moe", None)
        self._context = get_attention_context
        self._name = attn.attn.layer_name
        self._kv = None
        self.index = layer.layer_idx
        self._norm, self._kernels = rms_norm, kernels
        w = {name: getattr(layer, name).weight.data for name in _NORMS}
        self._input_weight = w["input_layernorm"]
        self._post_attention = w["post_attention_layernorm"]
        self._eps = layer.input_layernorm.variance_epsilon
        with torch.inference_mode(False):
            # The router's input: a norm without weight, times the root size (a
            # bf16 constant in vLLM's forward), times the learned scale.
            root = float(router.root_size.to(torch.bfloat16))
            self._next = (
                w["pre_feedforward_layernorm"].float(),
                w["pre_feedforward_layernorm_2"].float(),
                router.scale.data.float() * root,
            )
        self._tail_weights = (
            w["post_feedforward_layernorm_1"],
            w["post_feedforward_layernorm_2"],
            w["post_feedforward_layernorm"],
        )
        self._scalar = layer.layer_scalar.data.to(torch.bfloat16)
        self._attention = FusedAttention(
            AttentionSpec(
                linear_of(attn.qkv_proj),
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
                attn.k_norm.weight.data,
                attn.q_norm.variance_epsilon,
                norm_v=True,
                stores_kv=True,
            ),
            windows=True,
        )
        try:
            self._mlp = PrepackedGatedMLP(
                linear_of(mlp.gate_up_proj).unpacked_weight(),
                linear_of(mlp.down_proj).unpacked_weight(),
                "gelu_tanh_and_mul",
            )
            self._router = kernels.ScaledRouter(
                linear_of(router.proj).unpacked_weight(),
                top_k,
                router.per_expert_scale.data,
            )
            # The MoE family's experts where it packed them, else ours of the
            # kept weights.
            act = activation_of(experts)
            self._experts = (
                PrepackedMoE(*experts._hmd_weights, act=act)
                if packed is None
                else ops.MOES[packed]
            )
            if self._experts.act != act:
                raise UnsupportedError(f"experts packed for {self._experts.act}")
        except ValueError as e:
            raise UnsupportedError(str(e)) from e
        from .moe_calls import MoECalls

        self._moe_calls = MoECalls(self._router.gate, self._router, self._experts)

    def context(self) -> tuple:
        metadata, attn, whole, slots = self._context(self._name)
        kv = self._kv
        if kv is None or kv.whole is not whole:
            kv = self._kv = kv_of(whole, attn.isa) if whole.dim() == 4 else None
        return metadata, slots, kv

    def __call__(self, positions: Tensor, h: Tensor) -> Tensor:
        k = self._kernels
        metadata, slots, kv = self.context()
        step = _step_of(metadata, slots, positions)
        x = self._norm(h, self._input_weight, self._eps)
        a = self._attention(x, step, kv)
        r, x1, x2, xr = k.norm_add_norms(
            a, h, self._post_attention, self._next, self._eps
        )
        m = self._mlp(x1)
        tw, tid = self._router(xr)
        e = self._experts(torch.empty_like(x2), x2, tw, tid)
        return k.moe_tail(m, e, r, self._tail_weights, self._scalar, self._eps)

    def calls(self, rows: int, step, kv, absent: tuple, model: dict):
        """The :class:`~.stack.Call` of each of the layer's calls for ``rows``
        rows and ``step``'s plan, or None while one has no form (not compiled
        yet), a ``Never`` where one never has. The gate, the router and the
        experts are :mod:`.moe_calls`'s: the experts' calls read the routing from
        kept buffers."""
        from helion_mlir_cpu_utils.vllm_norm import rms_norm_form

        from .stack import STEP_NAMES
        from .stack import Call

        k, width = self._kernels, int(self._input_weight.shape[0])
        spec = self._attention.spec
        cache, k_row, v_row = self._attention.rows_of(kv)
        made = (
            rms_norm_form(torch.bfloat16, width, self._input_weight, self._eps),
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
            k.norm_add_norms_form(width, self._eps, self._post_attention, self._next),
            stack.mlp_form(self._mlp, rows),
            k.moe_tail_form(width, self._eps, self._tail_weights, self._scalar),
        )
        moe = self._moe_calls.calls(rows, "buf:xr", "buf:x2", "buf:e", width)
        if not isinstance(moe, list):  # None, or a Never
            return moe
        if any(f is None for f in made):
            return None
        norm, attention, norms, mlp, tail = made
        steps = {name: f"step:{name}" for name in STEP_NAMES}
        return [
            Call(norm, {"x": "in:h"}, "x", "input norm"),
            Call(
                attention, {"x": "x", **steps, "cache": cache}, "a", "attention block"
            ),
            Call(
                norms,
                {
                    "x": "a",
                    "residual": "in:h",
                    "total": "buf:total",
                    "out1": "buf:x1",
                    "out2": "buf:x2",
                    "out3": "buf:xr",
                },
                None,
                "norm, add, norms",
            ),
            Call(mlp, {"x": "buf:x1"}, "m", "MLP"),
            *moe,
            Call(
                tail,
                {
                    "mlp": "m",
                    "experts": "buf:e",
                    "residual": "buf:total",
                    "out": "out:h",
                },
                None,
                "MoE tail",
            ),
        ]

    def buffers(self, rows: int) -> dict:
        width, bf16 = int(self._input_weight.shape[0]), torch.bfloat16
        names = ("total", "x1", "x2", "xr", "e")
        return {name: (width, bf16) for name in names} | self._moe_calls.buffers()

    def stamps(self) -> tuple:
        from helion_mlir_cpu_utils.vllm_paged_attention import clears

        return (clears, *self._moe_calls.stamps())

    def locks(self) -> tuple:
        return self._moe_calls.locks()

    def rows_limit(self) -> int | None:
        return self._moe_calls.rows_limit()


class Stack(stack.Stack):
    """All Gemma 4 MoE layers of a model as one op (``HMD_VLLM_LAYER_STACK=1``):
    the first layer's op runs them all, the others' forwards pass their input
    on; with ``HMD_VLLM_LAYER_SEQUENCE=1`` as one native sequence (:mod:`.stack`)."""

    carries = ("h",)

    def __init__(self, layers: list[Gemma4MoELayer]) -> None:
        super().__init__(layers, _KEPT_ROWS)

    def __call__(self, positions: Tensor, h: Tensor) -> Tensor:
        if switches.SEQUENCE:
            done = self.run_sequence(positions, (h,), {})
            if done is not None:
                return done[0]
        for layer in self.layers:
            h = layer(positions, h)
        return h


_STACK = switches.STACK
# Token counts up to which a step's layers run as one sequence (default: the
# scheduler's limit, set by :func:`build`).
_KEPT_ROWS = [switches.KEPT_ROWS or 0]


# HMD_VLLM_KEEP_VLLM_EXPERTS=1 keeps vLLM's packed expert weights after ours are
# packed (they are freed otherwise: nothing of vLLM's reads them then).
_KEEP_VLLM_EXPERTS = os.environ.get("HMD_VLLM_KEEP_VLLM_EXPERTS", "0") == "1"


LAYERS: list[Gemma4MoELayer] = []


def routed(experts: torch.nn.Module) -> torch.nn.Module | None:
    """The module of vLLM's MoE runner ``experts`` whose weights were kept, or
    that the MoE family packed (``plugin._moe``)."""
    return next(
        (
            m
            for m in experts.modules()
            if getattr(m, "_hmd_weights", None) is not None
            or getattr(m, "_hmd_moe", None) is not None
        ),
        None,
    )


def activation_of(experts: torch.nn.Module) -> str:
    """The activation of vLLM's experts module (its MoE config's)."""
    act = getattr(experts, "activation", None)
    return str(getattr(act, "value", act)).lower()


def _why_not_experts(experts: torch.nn.Module, top_k: int) -> str | None:
    """Why the experts module of a layer can't be taken, or None."""
    from helion_mlir_cpu_utils import vllm_moe

    act = activation_of(experts)
    if act not in vllm_moe.ACTIVATIONS:
        return f"experts' activation {act}"
    if getattr(experts, "top_k", top_k) != top_k:
        return f"experts' top-k {experts.top_k}, not the model's {top_k}"
    if any(getattr(experts, b, None) is not None for b in ("w13_bias", "w2_bias")):
        return "experts with a bias"
    config = getattr(experts, "moe_config", None)
    if config is None:
        return "experts without a MoE config"
    from .plugin import moe_parallel_refusal

    return moe_parallel_refusal(config, experts)


def drop_kept(modules) -> None:
    """Free the weights kept at load in ``modules`` (those no layer op of ours
    packed)."""
    for m in modules:
        if getattr(m, "_hmd_weights", None) is not None:
            m._hmd_weights = None


def _is_gemma4(layer: torch.nn.Module) -> bool:
    """Whether vLLM's experts module ``layer`` is a Gemma 4 layer's (routed
    by its router)."""
    route = getattr(layer, "custom_routing_function", None)
    if route is None:
        return False
    try:
        from vllm.model_executor.models.gemma4 import Gemma4Router
    except Exception:  # noqa: BLE001  (no Gemma 4 here: not one of its layers)
        return False
    return isinstance(getattr(route, "__self__", None), Gemma4Router)


def keep_weights(layer: torch.nn.Module) -> None:
    """Copies of the bf16 expert weights of vLLM's experts module ``layer``
    before vLLM packs them, for a Gemma 4 MoE layer only (other models'
    experts are the MoE family's or vLLM's)."""
    w13, w2 = getattr(layer, "w13_weight", None), getattr(layer, "w2_weight", None)
    if (
        _is_gemma4(layer)
        and isinstance(w13, torch.Tensor)
        and isinstance(w2, torch.Tensor)
        and w13.dtype == w2.dtype == torch.bfloat16
        and w13.dim() == w2.dim() == 3
        and getattr(layer, "w13_bias", None) is None
    ):
        # Copies: vLLM's replace_parameter copies its packed weights into the
        # loaded storage when they fit, so an alias would read vLLM's layout.
        with torch.inference_mode(False):
            layer._hmd_weights = (w13.data.clone(), w2.data.clone())


def is_moe(layer: torch.nn.Module) -> bool:
    return bool(getattr(layer, "enable_moe_block", False))


def _why_not(layer: torch.nn.Module, vllm_config) -> str | None:
    """Why ``layer`` can't be taken, or None."""
    from vllm.model_executor.layers.activation import GeluAndMul
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.gemma4_rope import (
        Gemma4RotaryEmbedding,
    )
    from vllm.model_executor.models.gemma4 import Gemma4Attention
    from vllm.model_executor.models.gemma4 import Gemma4MLP
    from vllm.model_executor.models.gemma4 import Gemma4Router

    why = _why_not_config(vllm_config)
    if why is not None:
        return why
    attn, mlp, router = layer.self_attn, layer.mlp, layer.router
    if (
        type(attn) is not Gemma4Attention
        or type(mlp) is not Gemma4MLP
        or type(router) is not Gemma4Router
    ):
        return f"{type(attn).__name__}, {type(mlp).__name__}, {type(router).__name__}"
    if attn.is_kv_shared_layer:
        return "shared KV cache"
    for module, parts in ((layer, _PARTS), (attn, _ATTENTION)):
        unknown = {n for n, _ in module.named_children()} ^ parts
        if unknown:
            return f"{type(module).__name__} with or without {sorted(unknown)}"
    if getattr(layer, "per_layer_input_gate", None) is not None:
        return "per-layer inputs"
    for linear, cls in (
        (attn.qkv_proj, QKVParallelLinear),
        (attn.o_proj, RowParallelLinear),
        (mlp.gate_up_proj, MergedColumnParallelLinear),
        (mlp.down_proj, RowParallelLinear),
    ):
        why = _why_not_linear(linear, cls)
        if why is not None:
            return why
        if linear.bias is not None:
            return f"{cls.__name__} with a bias"
    if getattr(router.proj, "_hmd_linear", None) is None:
        return "the router's gate isn't ours"
    if router.proj.bias is not None:
        return "a router with a bias"
    width, eps = layer.hidden_size, layer.input_layernorm.variance_epsilon
    norms = [(getattr(layer, name), width, True) for name in _NORMS]
    norms += [
        (attn.q_norm, attn.head_dim, True),
        (attn.k_norm, attn.head_dim, True),
        (attn.v_norm, attn.head_dim, False),
        (router.norm, width, False),
    ]
    for norm, size, has_weight in norms:
        if type(norm) is not RMSNorm or norm.variance_size_override is not None:
            return f"norm {type(norm).__name__}"
        if norm.has_weight is not has_weight or (
            has_weight and norm.weight.shape != (size,)
        ):
            return "a norm with another weight"
        if norm.variance_epsilon != eps:
            return "norms of different eps"
    if type(mlp.act_fn) is not GeluAndMul or mlp.act_fn.approximate != "tanh":
        return f"activation {type(mlp.act_fn).__name__}"
    experts = routed(layer.experts)
    if experts is None:
        return "the experts' weights weren't kept"
    why = _why_not_experts(
        experts, vllm_config.model_config.hf_text_config.top_k_experts
    )
    if why is not None:
        return why
    rope, ropes = attn.rotary_emb, (RotaryEmbedding, Gemma4RotaryEmbedding)
    known = type(rope) in ropes or type(rope).__base__ in ropes
    if not known or not rope.is_neox_style:
        return f"RoPE {type(rope).__name__}"
    if rope.rotary_dim != attn.head_dim:
        return "partial RoPE"
    if attn.attn.kv_sharing_target_layer_name is not None:
        return "shared KV cache"
    return _why_not_attention(attn.attn)


def build(found: list, vllm_config) -> None:
    """Our :class:`Gemma4MoELayer` for every layer of ``found`` we can take."""
    top_k = vllm_config.model_config.hf_text_config.top_k_experts
    for module in found:
        why = _why_not(module, vllm_config)
        if why is None:
            try:
                with torch.inference_mode(False):
                    LAYERS.append(Gemma4MoELayer(module, top_k))
            except UnsupportedError as e:
                why = str(e)
        if why is not None:
            NOT_TAKEN[f"layer: {why}"] += 1
            stats.event(f"layer_fallback:{why}")
            drop_kept(module.experts.modules())  # (vLLM's forward runs it)
            continue
        module._hmd_moe_layer = len(LAYERS) - 1
        kept = routed(module.experts)
        # vLLM's packed expert weights are no longer read (our layer op runs
        # the experts), so they go, as the linear family drops a weight after
        # packing. (The MoE family's experts dropped them already.)
        if getattr(kept, "_hmd_weights", None) is not None and not _KEEP_VLLM_EXPERTS:
            for name in ("w13_weight", "w2_weight"):
                w = getattr(kept, name, None)
                if isinstance(w, torch.Tensor):
                    setattr(
                        kept,
                        name,
                        torch.nn.Parameter(
                            torch.empty(0, dtype=w.dtype, device=w.device),
                            requires_grad=False,
                        ),
                    )
        kept._hmd_weights = None  # ours are packed now
        attn, mlp = module.self_attn, module.mlp
        for linear in (
            attn.qkv_proj,
            attn.o_proj,
            mlp.gate_up_proj,
            mlp.down_proj,
            module.router.proj,
        ):
            ops.LINEARS[linear._hmd_linear] = None
        stats.event("layer_hmd")
    if found and _STACK:
        _stack(found, vllm_config)


def _stack(found: list, vllm_config) -> None:
    """One op for all layers, if every layer is ours and the layers run one
    after another on the same tokens (:func:`.stack.why_not`)."""
    taken = [m for m in found if getattr(m, "_hmd_moe_layer", None) is not None]
    why = stack.why_not(len(taken), len(found), vllm_config)
    if why is not None:
        NOT_TAKEN[f"stack: {why}"] += 1
        return
    if not _KEPT_ROWS[0]:
        _KEPT_ROWS[0] = vllm_config.scheduler_config.max_num_batched_tokens
    made = Stack([LAYERS[m._hmd_moe_layer] for m in taken])
    stack.take(taken, "_hmd_moe_layer", made, LAYERS)


def install(lib: torch.library.Library) -> None:
    """The op in ``lib``, and the experts' weights kept before vLLM packs them."""
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe

    lib.define("gemma4_moe_layer(Tensor positions, Tensor x, int layer) -> Tensor")
    lib.impl(
        "gemma4_moe_layer",
        lambda positions, x, layer: LAYERS[layer](positions, x),
        "CPU",
    )

    @torch.library.register_fake("hmd::gemma4_moe_layer", lib=lib)
    def _(positions, x, layer):
        return torch.empty_like(x)

    cls = cpu_moe.CPUUnquantizedExperts
    original = cls.process_weights_after_loading

    def process_weights_after_loading(self, layer):
        keep_weights(layer)
        return original(self, layer)

    cls.process_weights_after_loading = process_weights_after_loading

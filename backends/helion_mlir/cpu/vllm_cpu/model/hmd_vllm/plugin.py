"""vLLM general plugin (entry point ``vllm.general_plugins: hmd``): swaps
Helion-MLIR kernels into vLLM v0.34.0 CPU, one switch per op family, without
editing vLLM. ``HMD_VLLM_OPS``: comma list of families, or ``all``:

  norm    RMSNorm and fused add RMSNorm: vLLM IR provider ``hmd`` (needs
          ``kernel_config.ir_op_priority`` = ["hmd"] for both ops)
  act     SiluAndMul: out-of-tree CustomOp (``CustomOp.register_oot``)
  rope    Llama3RotaryEmbedding, RotaryEmbedding (NeoX, full rotary):
          out-of-tree CustomOps; others stay vLLM's
  linear  every 2-D bf16 LinearBase weight: ``layer.cpu_linear`` set to a
          PrepackedLinear in place of vLLM's CPU GEMM dispatch
  lm_head ParallelLMHead's ``cpu_linear``, the same way; a logits processor's
          final logit softcap (Gemma's) goes into that call (see _softcap)
  embed   UnquantizedEmbeddingMethod.embedding (the token embedding gather)
  attn    vllm._cpu_ops' three CPU attention entry points (scheduler
          metadata, KV-cache write, paged attention) set to ours
  qknorm  Qwen3Attention.forward (and Qwen3MoeAttention's): per-head q/k
          RMSNorm and NeoX RoPE as one qk_norm_rope call (a model-level
          hook; vLLM runs q_norm, k_norm and rotary_emb separately); other
          models are untouched
  moe     the CPU MoE: CPURouter's softmax top-k (our router's top-k) and
          the bf16 x86 experts (PrepackedMoE, packed at load in place of
          vLLM's prepack); other routings and experts stay vLLM's
  layer   the decoder layer's forward (Llama, Qwen3, Gemma 4): one op of ours
          per layer (layer.py, gemma4.py), not part of ``all``: ``all,layer``.
          Layers it can't take keep the families above

Hooks used: the IR provider and CustomOp OOT are vLLM's plugin hooks; linear,
lm_head, embed and attn replace module attributes at plugin load (vLLM's own
files are untouched). Unset or empty: nothing is registered."""

import os

import torch
from torch import Tensor

_KV_DENSE = os.environ.get("HMD_VLLM_KV_DENSE", "1") == "1"
FAMILIES = (
    "norm",
    "act",
    "rope",
    "linear",
    "lm_head",
    "embed",
    "attn",
    "qknorm",
    "moe",
)
_DONE = False


def enabled() -> set[str]:
    raw = os.environ.get("HMD_VLLM_OPS", "").strip()
    fams = {f.strip() for f in raw.split(",") if f.strip()}
    if "all" in fams:
        fams = (fams - {"all"}) | set(FAMILIES)
    unknown = fams - set(FAMILIES) - {"layer"}
    if unknown:
        raise ValueError(f"HMD_VLLM_OPS: unknown families {sorted(unknown)}")
    return fams


def register() -> None:
    global _DONE
    if _DONE:
        return
    _DONE = True
    fams = enabled()
    if os.environ.get("HMD_VLLM_TRACE") == "1":
        _trace_steps()
    if os.environ.get("HMD_VLLM_TIME_VLLM_ATTN") == "1" and "attn" not in fams:
        _time_vllm_attn()
    if os.environ.get("HMD_VLLM_TIME_INDUCTOR") == "1":
        _time_inductor()
    if os.environ.get("HMD_VLLM_TIME_DISPATCH") == "1":
        _time_dispatch()
    if os.environ.get("HMD_VLLM_COUNT_POS_CHECKS") == "1":
        _count_pos_checks()
    from . import famtimer
    from . import opcount
    from . import tcmalloc

    if tcmalloc.enabled():  # both sides (see tcmalloc.py)
        tcmalloc.install()
    if not fams:
        opcount.install_early()  # bench.py's counts: our kernels, fallbacks
        famtimer.install_early()  # HMD_VLLM_FAMTIME=1: vLLM's side
        return
    from . import arena_cache
    from . import stats

    stats.install_compile_hooks()
    if arena_cache.enabled():
        stats.event("arena_cache:" + arena_cache.install())
    stats.event("plugin_registered:" + ",".join(sorted(fams)))
    if "norm" in fams:
        _norm()
    if "act" in fams:
        _act()
    if "rope" in fams:
        _rope()
    if fams & {"linear", "lm_head"}:
        _linear(fams)
    if "embed" in fams:
        _embed()
    if "attn" in fams:
        _attn()
    if "qknorm" in fams:
        _qknorm()
    if "moe" in fams:
        _moe()
    if "layer" in fams:
        from . import layer

        layer.install()
    if os.environ.get("HMD_VLLM_DIAG") == "1":
        _diag()
    opcount.install_early()  # after our replacements, as the next
    famtimer.install_early()  # after our replacements, so it wraps them (HMD_VLLM_FAMTIME=1)
    if (
        os.environ.get("HMD_VLLM_PERFMAP") == "1"
    ):  # probe: perf map of our JIT'd kernels
        from . import perfmap

        perfmap.install()


def _norm() -> None:
    from vllm import ir

    from helion_mlir_cpu_utils import vllm_norm

    from . import ops  # noqa: F401  registers torch.ops.hmd.*

    def rms_norm(
        x: Tensor,
        weight: Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> Tensor:
        return torch.ops.hmd.rms_norm(x, weight, epsilon, variance_size)

    def fused_add_rms_norm(
        x: Tensor,
        x_residual: Tensor,
        weight: Tensor | None,
        epsilon: float,
        variance_size: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        return torch.ops.hmd.fused_add_rms_norm(
            x, x_residual, weight, epsilon, variance_size
        )

    ir.ops.rms_norm.register_impl(
        "hmd", supports_args=vllm_norm.rms_norm_supports_args
    )(rms_norm)
    ir.ops.fused_add_rms_norm.register_impl(
        "hmd", supports_args=vllm_norm.fused_add_rms_norm_supports_args
    )(fused_add_rms_norm)


def _act() -> None:
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.activation import SiluAndMul

    from . import ops  # noqa: F401
    from . import stats  # noqa: F401

    @CustomOp.register_oot(name="SiluAndMul")
    class HmdSiluAndMul(SiluAndMul):
        def forward_native(self, x: torch.Tensor) -> torch.Tensor:
            if x.dtype not in (torch.bfloat16, torch.float32, torch.float16):
                stats.event("act_fallback_vllm")
                return super().forward_native(x)
            return torch.ops.hmd.silu_and_mul(x)

        def forward_cpu(self, x: torch.Tensor) -> torch.Tensor:
            return self.forward_native(x)


def _rope_forward(base):
    from . import stats

    def forward_native(self, positions, query, key=None):
        if (
            key is None
            or self.rotary_dim != self.head_size
            or not self.is_neox_style
            or query.dtype not in (torch.bfloat16, torch.float32)
            or query.dim() not in (2, 3)
        ):
            stats.event("rope_fallback_vllm")
            return base.forward_native(self, positions, query, key)
        cache = self._match_cos_sin_cache_dtype(query)
        hs = self.head_size
        qh = query.shape[-1] // hs if query.dim() == 2 else query.shape[-2]
        kh = key.shape[-1] // hs if key.dim() == 2 else key.shape[-2]
        return torch.ops.hmd.rope_neox(positions, query, key, cache, qh, kh, hs)

    return forward_native


def _rope() -> None:
    from vllm.model_executor.custom_op import CustomOp
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
    from vllm.model_executor.layers.rotary_embedding.llama3_rope import (
        Llama3RotaryEmbedding,
    )

    from . import ops  # noqa: F401

    for base in (RotaryEmbedding, Llama3RotaryEmbedding):
        fwd = _rope_forward(base)
        cls = type(
            "Hmd" + base.__name__,
            (base,),
            {"forward_native": fwd, "forward_cpu": fwd},
        )
        CustomOp.register_oot(name=base.__name__)(cls)


def _linear(fams: set[str]) -> None:
    from vllm.model_executor.layers import utils
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        VocabParallelEmbedding,
    )

    from . import ops
    from . import stats

    original = utils.dispatch_cpu_unquantized_gemm

    def dispatch_cpu_unquantized_gemm(
        layer: torch.nn.Module, remove_weight: bool
    ) -> None:
        if isinstance(layer, ParallelLMHead):
            kind = "lm_head"
        elif isinstance(layer, VocabParallelEmbedding):
            kind = None  # the input embedding: its cpu_linear is not called
        else:
            kind = "linear"
        w = layer.weight
        if kind not in fams or w.is_meta or w.ndim != 2 or w.dtype != torch.bfloat16:
            stats.event(f"gemm_dispatch_vllm:{type(layer).__name__}")
            return original(layer, remove_weight)
        handle = ops.new_linear(w.data, kind)
        layer._hmd_linear = handle  # (for the layer family)
        layer.cpu_linear = lambda x, weight, bias, _h=handle: torch.ops.hmd.linear(
            x, bias, _h
        )
        stats.event(f"gemm_dispatch_hmd:{kind}")
        if remove_weight:
            layer.weight = torch.nn.Parameter(
                torch.empty(0, dtype=w.dtype, device=w.device), requires_grad=False
            )

    utils.dispatch_cpu_unquantized_gemm = dispatch_cpu_unquantized_gemm
    if "lm_head" in fams:
        _softcap()


def _softcap() -> None:
    """vLLM's logits processor applies a final logit softcap as three torch ops
    after the LM head. At its first call with an LM head of ours the cap goes
    into that head's handle (the GEMM caps its f32 result before the one
    rounding) and the processor's own is cleared. A processor whose logits
    don't come from our handle alone (logits as input, another head dtype, an
    LM head of vLLM's, a processor that isn't vLLM's own, e.g. LoRA's, which
    adds its delta after the head) keeps its softcap. A second processor on a
    capped head with the same cap has its own cleared; with another cap it is
    refused, as its logits would be capped twice or by the wrong cap."""
    import weakref

    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    from . import ops
    from . import stats

    original = LogitsProcessor.forward

    def forward(self, lm_head, hidden_states, *args, **kwargs):
        # (cap, the processors whose cap the head applies), once taken
        taken = lm_head.__dict__.get("_hmd_softcap")
        if taken is not None and self not in taken[1]:
            if self.soft_cap != taken[0]:
                raise RuntimeError(
                    f"hmd lm_head: softcap {taken[0]} was taken into this LM head, "
                    f"this logits processor caps by {self.soft_cap}"
                )
            self.soft_cap = None  # (the head caps already)
            taken[1].add(self)
        handle = getattr(lm_head, "_hmd_linear", None)
        if (
            taken is None
            and self.soft_cap is not None
            and type(self)._get_logits is LogitsProcessor._get_logits
            and handle is not None
            and ops.LINEARS[handle] is not None
            and ops.LINEAR_KIND[handle] == "lm_head"
            and not self.logits_as_input
            and self.head_dtype in (None, hidden_states.dtype)
        ):
            cap = self.soft_cap
            # Cleared first: where that fails, nothing is half done.
            self.soft_cap = None
            ops.LINEARS[handle] = ops.LINEARS[handle].with_softcap(cap)
            # (Set past Module's __setattr__: the processor isn't the head's
            # submodule, and the set holds it weakly.)
            object.__setattr__(lm_head, "_hmd_softcap", (cap, weakref.WeakSet({self})))
            stats.event(f"lm_head_softcap_hmd:{cap}")
        return original(self, lm_head, hidden_states, *args, **kwargs)

    LogitsProcessor.forward = forward


def _embed() -> None:
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
    )

    from . import ops  # noqa: F401
    from . import stats  # noqa: F401

    original = UnquantizedEmbeddingMethod.embedding

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if layer.weight.dtype not in (torch.bfloat16, torch.float32):
            stats.event("embed_fallback_vllm")
            return original(self, layer, input_)
        return torch.ops.hmd.embedding(input_, layer.weight)

    UnquantizedEmbeddingMethod.embedding = embedding


def _attn() -> None:
    import time

    from vllm import _cpu_ops

    from helion_mlir_cpu_utils import vllm_paged_attention as pa

    from . import stats

    def get_scheduler_metadata(*args, **kwargs):
        stats.call("attn_metadata")
        with stats.OpScope("attn"):
            return pa.get_scheduler_metadata(*args, **kwargs)

    diag = os.environ.get("HMD_VLLM_DIAG") == "1"

    def reshape_and_cache(key, *args, **kwargs):
        t0 = time.perf_counter()
        if diag:
            _kv_signature(key, *args, **kwargs)
            t1 = time.perf_counter()
            stats.sub("kv.signature", key.shape[0], t1 - t0)
        if diag:
            te = time.perf_counter()
            with stats.OpScope("empty"):
                pass
            stats.sub("plugin.empty_scope", key.shape[0], time.perf_counter() - te)
        stats.call("kv_cache_write", key.shape[0])
        with stats.OpScope("kv_cache_write"):
            if _KV_DENSE:
                # vLLM passes value (and key without our rope) as a strided view of
                # qkv; the prepared native write refuses non-dense rows and the
                # kernel then runs on its bound path. A copy of T rows is cheap.
                tc = time.perf_counter()
                key = key.contiguous()
                if args and not args[0].is_contiguous():
                    args = (args[0].contiguous(), *args[1:])
                if diag:
                    stats.sub("kv.dense_copy", key.shape[0], time.perf_counter() - tc)
            tr = time.perf_counter()
            c0 = stats._COMPILE_SECONDS[0]
            out = pa.reshape_and_cache(key, *args, **kwargs)
            if diag:
                stats.sub(
                    "kv.reshape_and_cache", key.shape[0], time.perf_counter() - tr
                )
                if stats._COMPILE_SECONDS[0] == c0:
                    stats.sub(
                        "kv.reshape_and_cache_nocompile",
                        key.shape[0],
                        time.perf_counter() - tr,
                    )
        if diag:
            stats.sub("kv.wrapper_total", key.shape[0], time.perf_counter() - t0)
            if stats._COMPILE_SECONDS[0] == c0:
                stats.sub(
                    "kv.wrapper_total_nocompile", key.shape[0], time.perf_counter() - t0
                )
        return out

    def attention_with_kv_cache(*args, **kwargs):
        t0 = time.perf_counter()
        q = kwargs.get("query", args[0] if args else None)
        if diag:
            _attn_signature(*args, **kwargs)
            _attn_shape(*args, **kwargs)
        stats.call("attention", q.shape[0])
        with stats.OpScope("attention"):
            tr = time.perf_counter()
            if diag:
                plan = kwargs.get(
                    "scheduler_metadata", args[12] if len(args) > 12 else None
                )
                # the fast-path cache: module-wide (_ATTN_FAST, attn-rt) or per plan (older)
                fast = getattr(pa, "_ATTN_FAST", None)
                if fast is None:
                    fast = getattr(plan, "buffers", {}).get("fast")
                before = len(fast) if fast is not None else 0
                c0 = stats._COMPILE_SECONDS[0]
            out = pa.attention_with_kv_cache(*args, **kwargs)
            if diag:
                fast2 = getattr(pa, "_ATTN_FAST", None)
                if fast2 is None:
                    fast2 = getattr(plan, "buffers", {}).get("fast")
                after = len(fast2) if fast2 is not None else 0
                # a new fast-path entry = this call missed the fast path (took the full path)
                stats.event(
                    "attn.fast_path_"
                    + ("miss_stored" if after > before else "hit_or_not_stored")
                )
                if stats._COMPILE_SECONDS[0] == c0:
                    stats.sub(
                        "attn.pa_call_nocompile", q.shape[0], time.perf_counter() - tr
                    )
                stats.sub("attn.pa_call", q.shape[0], time.perf_counter() - tr)
        if diag:
            stats.sub("attn.wrapper_total", q.shape[0], time.perf_counter() - t0)
            if stats._COMPILE_SECONDS[0] == c0:
                stats.sub(
                    "attn.wrapper_total_nocompile", q.shape[0], time.perf_counter() - t0
                )
        return out

    _cpu_ops.cpu_attn_get_scheduler_metadata = get_scheduler_metadata
    _cpu_ops.cpu_attn_reshape_and_cache = reshape_and_cache
    _cpu_ops.cpu_attention_with_kv_cache = attention_with_kv_cache


def _qknorm() -> None:
    from vllm.model_executor.models import qwen3
    from vllm.model_executor.models import qwen3_moe

    from . import ops  # noqa: F401
    from . import stats  # noqa: F401

    def hook(cls: type) -> None:
        original = cls.forward

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            re, qn, kn = self.rotary_emb, self.q_norm, self.k_norm
            if (
                type(re).__name__ not in ("RotaryEmbedding", "HmdRotaryEmbedding")
                or re.rotary_dim != self.head_dim
                or not re.is_neox_style
                or not (qn.has_weight and kn.has_weight)
                or qn.variance_epsilon != kn.variance_epsilon
                or hidden_states.dtype not in (torch.bfloat16, torch.float32)
            ):
                stats.event("qknorm_fallback_vllm")
                return original(self, positions, hidden_states)
            qkv, _ = self.qkv_proj(hidden_states)
            q, k = torch.ops.hmd.qk_norm_rope(
                qkv,
                positions,
                re._match_cos_sin_cache_dtype(qkv),
                qn.weight,
                kn.weight,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                qn.variance_epsilon,
            )
            v = qkv[..., self.q_size + self.kv_size :]
            attn_output = self.attn(q, k, v)
            output, _ = self.o_proj(attn_output)
            return output

        cls.forward = forward

    hook(qwen3.Qwen3Attention)
    hook(qwen3_moe.Qwen3MoeAttention)


def moe_refusal(experts, layer: torch.nn.Module) -> str | None:
    """Why the MoE family can't take the experts ``experts`` (vLLM's experts
    object) of ``layer`` at load, or None. What ``apply`` would refuse is
    refused here, before vLLM's weights are dropped."""
    from helion_mlir_cpu_utils import vllm_moe

    config = experts.moe_config
    act = str(config.activation.value).lower()
    w13, w2 = layer.w13_weight, layer.w2_weight
    if act not in vllm_moe.ACTIVATIONS:
        return f"activation {act}"
    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        return f"weights of {w13.dtype}"
    if w13.dim() != 3 or w13.shape[2] % 32:
        return f"weights {tuple(w13.shape)}"
    return moe_parallel_refusal(config, layer)


def moe_parallel_refusal(config, layer: torch.nn.Module) -> str | None:
    """Why the experts of vLLM's MoE config ``config`` (``layer``: its experts
    module) aren't all in this process as one set, so our kernels can't run
    them, or None: expert parallelism or EPLB, redundant experts, an expert
    map."""
    parallel = getattr(config, "moe_parallel_config", None)
    if parallel is not None and (parallel.ep_size > 1 or parallel.enable_eplb):
        return "expert parallelism or EPLB"
    if not (
        config.num_experts == config.num_local_experts == config.num_logical_experts
    ):
        return "an expert map or redundant experts"
    if getattr(layer, "expert_map", None) is not None:
        return "an expert map"
    return None


def _moe() -> None:
    """vLLM's CPU MoE is traced by Dynamo (no opaque op on CPU): the gate
    linear (``cpu_linear``, the linear family), ``CPURouter``'s routing (torch
    ops, Inductor), then the experts' ``apply`` (``_C::cpu_fused_moe``). The
    plain softmax top-k becomes ``hmd::moe_topk`` (our router's top-k); the
    bf16 x86 experts pack their weights at load for ``hmd::moe_experts``
    (``PrepackedMoE``; vLLM's own prepack is skipped and its weight
    parameters keep their shapes over one element of storage)."""
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.router import cpu_router

    from . import ops
    from . import stats

    compute = cpu_router.CPURouter._compute_routing

    def _compute_routing(
        self, hidden_states, router_logits, indices_type, *, input_ids=None
    ):
        if (
            self.use_grouped_topk
            or self.scoring_func != "softmax"
            or self.custom_routing_function is not None
            or router_logits.dim() != 2
            or router_logits.dtype not in (torch.bfloat16, torch.float32)
        ):
            return compute(
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        routing = ops.MOE_ROUTINGS.index(
            "renormalize" if self.renormalize else "logsumexp"
        )
        return torch.ops.hmd.moe_topk(router_logits, self.top_k, routing)

    cpu_router.CPURouter._compute_routing = _compute_routing

    cls = cpu_moe.X86CPUUnquantizedExperts
    load, apply = cls.process_weights_after_loading, cls.apply

    def is_zentorch(layer) -> bool:
        try:
            return bool(cpu_moe.is_zentorch_moe_supported(layer))
        except Exception:
            return False

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        act = str(self.moe_config.activation.value).lower()
        w13, w2 = layer.w13_weight, layer.w2_weight
        b13, b2 = getattr(self, "w1_bias", None), getattr(self, "w2_bias", None)
        why = "zentorch" if is_zentorch(layer) else moe_refusal(self, layer)
        if why is not None:
            # (vLLM's own weights and kernel stay: a visible fallback.)
            stats.event(f"moe_experts_vllm:{why}")
            return load(self, layer)
        assert getattr(self, "_hmd_moe", None) is None, "experts shared by layers"
        self._use_zentorch = False
        with torch.inference_mode(False):
            self._hmd_moe = ops.new_moe(w13.data, w2.data, b13, b2, act)
        layer._hmd_moe = self._hmd_moe  # (the layer family finds it here)
        stats.event(f"moe_experts_hmd:{act}:{tuple(w13.shape)}")
        # Shapes kept for vLLM's checks, storage dropped (one element each;
        # vLLM's replace_parameter would copy into the loaded storage).
        for w in (w13, w2):
            w.data = w.data.new_zeros(1).expand(w.shape)

    def apply_(
        self,
        output,
        hidden_states,
        w1,
        w2,
        topk_weights,
        topk_ids,
        activation,
        global_num_experts,
        expert_map,
        a1q_scale,
        a2_scale,
        workspace13,
        workspace2,
        expert_tokens_meta,
        apply_router_weight_on_input,
    ):
        handle = getattr(self, "_hmd_moe", None)
        if handle is None:
            return apply(
                self,
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        if (
            expert_map is not None
            or str(activation.value).lower() != ops.MOES[handle].act
        ):
            raise RuntimeError(
                "hmd moe: expert maps and other activations are not supported"
            )
        # apply_router_weight_on_input: already applied to hidden_states
        # (prepare); topk is 1 then and vLLM's op skips the weights.
        if apply_router_weight_on_input:
            topk_weights = torch.ones_like(topk_weights)
        torch.ops.hmd.moe_experts(
            output,
            hidden_states,
            topk_weights.to(torch.float32),
            topk_ids.to(torch.int32),
            handle,
        )

    cls.process_weights_after_loading = process_weights_after_loading
    cls.apply = apply_


def _trace_steps() -> None:
    """Per engine step in the worker: the scheduled tokens per request and the
    wall time of execute_model and sample_tokens (stats.STEPS). Any ops."""
    import time

    from vllm.v1.worker import cpu_worker

    from . import stats

    stats.install_flusher()
    cls = cpu_worker.CPUWorker
    execute, sample = cls.execute_model, cls.sample_tokens

    def execute_model(self, scheduler_output):
        t0 = time.time()
        try:
            return execute(self, scheduler_output)
        finally:
            sched = scheduler_output.num_scheduled_tokens
            states = getattr(getattr(self, "model_runner", None), "req_states", None)
            slots = getattr(states, "req_id_to_index", None) or {}
            order = sorted((int(i), str(r)) for r, i in slots.items() if r in sched)
            stats.step(
                "execute",
                t0,
                time.time(),
                sorted((str(r), int(n)) for r, n in sched.items()) + [("order", order)],
            )

    def sample_tokens(self, *args, **kwargs):
        t0 = time.time()
        try:
            return sample(self, *args, **kwargs)
        finally:
            stats.step("sample", t0, time.time(), None)

    cls.execute_model, cls.sample_tokens = execute_model, sample_tokens


def _kv_signature(
    key, value, key_cache, value_cache, slot_mapping, *rest, **kw
) -> None:
    """Diagnostics: the argument forms the KV-cache write gets (one event per form)."""
    from helion_mlir_cpu_utils import vllm_paged_attention as pa

    from . import stats

    def form(t):
        return f"{tuple(t.shape)}/{t.stride()}/{t.dtype}/c{int(t.is_contiguous())}/o{t.storage_offset() > 0}"

    sig = (
        f"kvsig T={key.shape[0]} key={form(key)} value={form(value)} "
        f"kc={form(key_cache)} vc={form(value_cache)} slots={form(slot_mapping)} "
        f"kc_rows_view={'none' if pa._rows_view(key_cache) is None else 'ok'} "
        f"vc_rows_view={'none' if pa._rows_view(value_cache) is None else 'ok'} "
        f"zero_size={[i for i, t in enumerate((key, value, key_cache, value_cache, slot_mapping)) if t.numel() == 0]} "
        f"rest={rest} kw={sorted(kw)} isa={kw.get('isa', rest[0] if rest else None)}"
    )
    stats.event(sig)


def _diag() -> None:
    """Diagnostics: count refusals of prepared native calls per op (the module's
    ``refused`` callback, given to every prepared call recorded after this)."""
    from helion_mlir_cpu_utils import vllm_prepared as vp

    from . import stats

    original = vp.refused

    def refused(*args):
        op = stats._CURRENT_OP[-1] if stats._CURRENT_OP else "?"
        stats.event(f"refused:{op}")
        return original(*args)

    vp.refused = refused
    _diag_timers()


def _attn_signature(*args, **kw) -> None:
    """Diagnostics: the argument forms the paged attention gets (one event per form)."""
    from . import stats

    names = (
        "query",
        "key_cache",
        "value_cache",
        "output",
        "query_start_loc",
        "seq_lens",
        "scale",
        "causal",
        "alibi_slopes",
        "sliding_window",
        "block_table",
        "softcap",
        "scheduler_metadata",
        "s_aux",
        "dynamic_causal",
    )
    a = dict(zip(names, args))
    a.update(kw)

    def form(t):
        if isinstance(t, torch.Tensor):
            return f"{tuple(t.shape)}/{t.stride()}/{t.dtype}/c{int(t.is_contiguous())}/o{t.storage_offset() > 0}"
        return (
            type(t).__name__
            if not isinstance(t, (int, float, bool, str)) or t is None
            else repr(t)
        )

    q = a.get("query")
    sig = "attnsig T=%d " % q.shape[0] + " ".join(
        f"{k}={form(a[k])}" for k in names if k in a
    )
    stats.event(sig)


def _diag_timers() -> None:
    """Diagnostics: time of every prepared call's Entry.run (python + native) and of
    the attention plan's items (vllm_paged_attention._plan_items), per op and T."""
    import time

    from helion_mlir_cpu_utils import vllm_paged_attention as pa
    from helion_mlir_cpu_utils import vllm_prepared as vp

    from . import stats

    run = vp.Entry.run
    # HMD_VLLM_PERFSELF=OUT.json: the main thread's hardware counters (hmd_vllm/perfself.py)
    # on only around attention's Entry.run at T == HMD_VLLM_PERFSELF_T (default 1), after the
    # first HMD_VLLM_PERFSELF_SKIP (default 1500) such calls.
    ctl = os.environ.get("HMD_VLLM_PERFSELF")
    if ctl:
        from .perfself import Counters

        pc = Counters(ctl, workers=os.environ.get("HMD_VLLM_PERFSELF_WORKERS") == "1")
        want_t = int(os.environ.get("HMD_VLLM_PERFSELF_T", "1"))
        skip = [int(os.environ.get("HMD_VLLM_PERFSELF_SKIP", "1500"))]

        # Python GC collections that start inside a window, per generation, and their time.
        import gc

        gcw = {"in": [False], "t0": [0.0], "n": [0, 0, 0], "s": [0.0, 0.0, 0.0]}

        def gc_cb(phase, info):
            if not gcw["in"][0]:
                return
            if phase == "start":
                gcw["t0"][0] = time.perf_counter()
            else:
                g = info.get("generation", 0)
                gcw["n"][g] += 1
                gcw["s"][g] += time.perf_counter() - gcw["t0"][0]

        gc.callbacks.append(gc_cb)
        pc.extra = gcw
        if os.environ.get("HMD_VLLM_GC_OFF") == "1":
            gc.disable()  # diagnosis only: no cyclic collections at all

        def counted_run(self, *args):
            op = stats._CURRENT_OP[-1] if stats._CURRENT_OP else "?"
            if op != "attention" or stats._LAST_T.get(op) != want_t:
                return timed_run(self, *args)
            if skip[0] > 0:
                skip[0] -= 1
                return timed_run(self, *args)
            gcw["in"][0] = True
            pc.on()
            try:
                return timed_run(self, *args)
            finally:
                pc.off()
                gcw["in"][0] = False

    def timed_run(self, *args):
        t0 = time.perf_counter()
        try:
            return run(self, *args)
        finally:
            op = stats._CURRENT_OP[-1] if stats._CURRENT_OP else "?"
            stats.sub(
                f"{op}.entry_run", stats._LAST_T.get(op), time.perf_counter() - t0
            )

    vp.Entry.run = counted_run if ctl else timed_run

    # The fast paths call an entry's native ``call`` directly (not Entry.run): time those
    # too (stats.SUB <op>.native|T) and count REFUSED results per op.
    init = vp.Entry.__init__

    def init_timed(self, *args, **kwargs):
        init(self, *args, **kwargs)
        native = self.call
        if native is vp.refused or getattr(native, "_hmd_timed", False):
            return

        def call(*a):
            t0 = time.perf_counter()
            out = native(*a)
            dt = time.perf_counter() - t0
            op = stats._CURRENT_OP[-1] if stats._CURRENT_OP else "?"
            stats.sub(f"{op}.native", stats._LAST_T.get(op), dt)
            if out is vp.REFUSED:
                stats.event(f"native_refused:{op}")
            return out

        call._hmd_timed = True
        self.call = call

    vp.Entry.__init__ = init_timed
    if hasattr(pa, "_plan_items"):
        items = pa._plan_items

        def timed_items(plan, *a, **k):
            t0 = time.perf_counter()
            try:
                return items(plan, *a, **k)
            finally:
                stats.sub(
                    "attn.plan_items",
                    getattr(plan, "num_tokens", None),
                    time.perf_counter() - t0,
                )

        pa._plan_items = timed_items


def _count_pos_checks() -> None:
    """Diagnostics: RoPE's positions range checks that run (events
    rope_pos_check and rope_pos_inference=<bool>), to count them per step."""
    from helion_mlir_cpu_utils import vllm_rope

    from . import stats

    check = vllm_rope.check_index_range

    def counted(name, idx, *args, **kwargs):
        stats.event("rope_pos_check")
        stats.event(f"rope_pos_inference={idx.is_inference()}")
        return check(name, idx, *args, **kwargs)

    vllm_rope.check_index_range = counted


def _time_dispatch() -> None:
    """Diagnostics: the whole call of each of our custom ops as the compiled graph makes it
    (torch.ops.hmd.<op>.default: torch's dispatcher + ops.py + the AI-bench wrapper),
    stats.SUB <op>.dispatch|T (T as ops.py recorded it)."""
    import time

    import torch

    from . import ops as _ops  # noqa: F401  (registers the ops)
    from . import stats

    names = {
        "rms_norm": "rms_norm",
        "fused_add_rms_norm": "fused_add_rms_norm",
        "silu_and_mul": "silu_and_mul",
        "rope_neox": "rope",
        "linear": "linear",
    }
    step_t = [None]
    # HMD_VLLM_DISPATCH_SAMPLES=OUT.json: every call's time for T >= 128 (medians later).
    out_path = os.environ.get("HMD_VLLM_DISPATCH_SAMPLES")
    samples = {} if out_path else None
    if out_path:
        import atexit
        import json

        atexit.register(lambda: json.dump(samples, open(out_path, "w")))

    # HMD_VLLM_TIME_VLLM_LINEAR=1: also vLLM's own linear in the compiled graph
    # (torch.ops._C.onednn_mm.default; lm_head is called outside the graph and not timed),
    # as op "vllm_linear", T = the step's scheduled tokens.
    extra = {}
    if os.environ.get("HMD_VLLM_TIME_VLLM_LINEAR") == "1" and hasattr(
        torch.ops._C, "onednn_mm"
    ):
        extra["vllm_linear"] = torch.ops._C.onednn_mm

    def install():
        # Only after the graph is compiled: Dynamo reads the overload's attributes (tags) when
        # it traces, and the compiled code looks torch.ops.hmd.<op>.default up per call.
        packets = [(getattr(torch.ops.hmd, name), op) for name, op in names.items()]
        packets += [(packet, op) for op, packet in extra.items()]
        for packet, op in packets:
            overload = packet.default

            def timed(*args, _o=overload, _op=op, **kwargs):
                t0 = time.perf_counter()
                c0 = stats._COMPILE_SECONDS[0]
                try:
                    return _o(*args, **kwargs)
                finally:
                    if c0 == stats._COMPILE_SECONDS[0]:
                        # T as ops.py recorded it, else (lean ops) the step's tokens
                        t = (
                            stats._LAST_T.get(_op)
                            if not stats.NOSTATS and _op in stats._LAST_T
                            else step_t[0]
                        )
                        dt = time.perf_counter() - t0
                        stats.sub(f"{_op}.dispatch", t, dt)
                        if samples is not None and t is not None and t >= 128:
                            samples.setdefault(f"{_op}|{t}", []).append(dt)

            packet.default = timed
        stats.event("dispatch_timers_installed")

    from vllm.v1.worker import cpu_worker

    cls = cpu_worker.CPUWorker
    execute = cls.execute_model
    count = [0]
    after = int(os.environ.get("HMD_VLLM_TIME_DISPATCH_AFTER", "150"))

    def execute_model(self, scheduler_output):
        count[0] += 1
        if count[0] == after:
            install()
        step_t[0] = int(sum(scheduler_output.num_scheduled_tokens.values()))
        return execute(self, scheduler_output)

    cls.execute_model = execute_model


def _time_inductor() -> None:
    """Unprofiled time of every Inductor C++ kernel call (the generated wrapper's
    ``cpp_fused_*`` globals), per family (share.py's name rules) and per kernel, with T =
    the step's scheduled tokens (stats.SUB ``ind.<family>|T``, ``indk.<kernel>|T``).
    vLLM fuses its RMSNorm, SiLU-and-mul and RoPE into such kernels."""
    import time

    from torch._inductor import codecache
    from vllm.v1.worker import cpu_worker

    from . import stats

    stats.install_flusher()
    step_t = [None]
    cls = cpu_worker.CPUWorker
    execute = cls.execute_model

    def execute_model(self, scheduler_output):
        step_t[0] = int(sum(scheduler_output.num_scheduled_tokens.values()))
        return execute(self, scheduler_output)

    cls.execute_model = execute_model

    def family(n: str) -> str:
        n = n.lower()
        if "rsqrt" in n or "mean" in n:
            return "norm"
        if "silu" in n or "sigmoid" in n:
            return "act"
        if "index_select" in n or "cos" in n or "sin" in n:
            return "rope"
        if "embedding" in n:
            return "embed"
        return "other"

    def wrap(name, fn):
        fam, key = "ind." + family(name), "indk." + name

        def timed(*args):
            t0 = time.perf_counter()
            try:
                return fn(*args)
            finally:
                dt = time.perf_counter() - t0
                stats.sub(fam, step_t[0], dt)
                stats.sub(key, step_t[0], dt)

        return timed

    load = codecache.PyCodeCache.load_by_key_path.__func__

    def load_by_key_path(klass, *args, **kwargs):
        mod = load(klass, *args, **kwargs)
        for name, fn in list(vars(mod).items()):
            if (
                "cpp_fused" in name
                and callable(fn)
                and not getattr(fn, "_hmd_timed", False)
            ):
                w = wrap(name, fn)
                w._hmd_timed = True
                setattr(mod, name, w)
                stats.event("inductor_kernel_timed")
        return mod

    codecache.PyCodeCache.load_by_key_path = classmethod(load_by_key_path)


def _time_vllm_attn() -> None:
    """Unmodified vLLM's three CPU attention entry points, timed by the same stats
    scopes as ours (attention, kv_cache_write, attn), so per-call times compare
    unprofiled on both sides (the wrapper costs a few us, as ours)."""
    from vllm import _cpu_ops

    from . import stats

    stats.install_flusher()
    meta, write, attn = (
        _cpu_ops.cpu_attn_get_scheduler_metadata,
        _cpu_ops.cpu_attn_reshape_and_cache,
        _cpu_ops.cpu_attention_with_kv_cache,
    )

    def get_scheduler_metadata(*args, **kwargs):
        stats.call("attn_metadata")
        with stats.OpScope("attn"):
            return meta(*args, **kwargs)

    def reshape_and_cache(key, *args, **kwargs):
        stats.call("kv_cache_write", key.shape[0])
        with stats.OpScope("kv_cache_write"):
            return write(key, *args, **kwargs)

    def attention_with_kv_cache(*args, **kwargs):
        q = kwargs.get("query", args[0] if args else None)
        stats.call("attention", q.shape[0])
        with stats.OpScope("attention"):
            return attn(*args, **kwargs)

    _cpu_ops.cpu_attn_get_scheduler_metadata = get_scheduler_metadata
    _cpu_ops.cpu_attn_reshape_and_cache = reshape_and_cache
    _cpu_ops.cpu_attention_with_kv_cache = attention_with_kv_cache


def _attn_shape(*args, **kw) -> None:
    """Diagnostics: per attention call, the requests, kv lengths and block-table width
    (one event per distinct (T, requests, max kv length rounded to 16, blocks))."""
    from . import stats

    names = (
        "query",
        "key_cache",
        "value_cache",
        "output",
        "query_start_loc",
        "seq_lens",
        "scale",
        "causal",
        "alibi_slopes",
        "sliding_window",
        "block_table",
    )
    a = dict(zip(names, args))
    a.update(kw)
    q, sl, bt, kc = (
        a.get("query"),
        a.get("seq_lens"),
        a.get("block_table"),
        a.get("key_cache"),
    )
    try:
        lens = sl.tolist()
        stats.event(
            f"attnshape T={q.shape[0]} reqs={len(lens)} kvmax16={(max(lens) + 15) // 16 * 16} "
            f"kvsum16={(sum(lens) + 15) // 16 * 16} bt={tuple(bt.shape)} cache_blocks={kc.shape[0]} "
            f"block={kc.shape[2]}"
        )
    except Exception:  # noqa: BLE001
        pass

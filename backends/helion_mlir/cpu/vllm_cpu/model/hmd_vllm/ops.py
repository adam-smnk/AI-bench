"""Torch custom ops (namespace ``hmd``) around the Helion-MLIR vLLM CPU kernels
(AI-bench ``helion_mlir_cpu_utils``). Opaque to Dynamo and Inductor (fake
impls give the shapes), so the same ops serve eager and compiled vLLM.

Kernels: ``vllm_norm``, ``vllm_ops.activation``, ``vllm_rope``, ``vllm_embed``,
``linear.PrepackedLinear``."""

import os as _os
import resource as _resource
import time

import torch
from torch import Tensor

from . import stats

_DIAG = _os.environ.get("HMD_VLLM_DIAG") == "1"
# HMD_VLLM_LEAN=1: rms_norm / fused_add_rms_norm / silu_and_mul / rope_neox
# registered through torch.library.Library (CPU kernels) without per-call bookkeeping.
_LEAN = _os.environ.get("HMD_VLLM_LEAN") == "1"


def _form(t) -> str:
    if isinstance(t, Tensor):
        return (
            f"{tuple(t.shape)}/{t.stride()}/{str(t.dtype)[6:]}/c{int(t.is_contiguous())}"
            f"/o{int(t.storage_offset() > 0)}"
        )
    return (
        repr(t)
        if isinstance(t, (int, float, bool, str)) or t is None
        else type(t).__name__
    )


_SEEN: dict = {}


def _sig(op: str, tokens: int, **args) -> None:
    """Diagnostics: argument forms per op (formatted once per form; calls counted)."""
    key = (op, tokens) + tuple(
        (v.shape, v.stride(), v.dtype, v.storage_offset() > 0)
        if isinstance(v, Tensor)
        else v
        for v in args.values()
    )
    n = _SEEN.get(key)
    if n is None:
        _SEEN[key] = f"sig {op} T={tokens} " + " ".join(
            f"{k}={_form(v)}" for k, v in args.items()
        )
    stats.event(_SEEN[key])


class _Outer:
    """Diagnostics: the whole Python body of one of our custom ops (stats.SUB op.outer|T)."""

    def __init__(self, op: str, tokens: int) -> None:
        self.op, self.tokens = op, tokens

    def __enter__(self):
        self.f0 = _resource.getrusage(_resource.RUSAGE_SELF).ru_minflt
        self.t0 = time.perf_counter()
        self.c0 = stats._COMPILE_SECONDS[0]

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        if self.c0 == stats._COMPILE_SECONDS[0]:
            stats.sub(f"{self.op}.outer", self.tokens, dt)
            # minor page faults of the whole process during the op (count in the seconds slot)
            stats.sub(
                f"{self.op}.minflt",
                self.tokens,
                _resource.getrusage(_resource.RUSAGE_SELF).ru_minflt - self.f0,
            )


class _Nop:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return None


def _outer_scope(op: str, tokens: int):
    return _Outer(op, tokens) if _DIAG else _Nop()


# -- RoPE, NeoX, full rotary (qk_norm_rope without the norm) -------------------


def _qkv_of(query: Tensor, key: Tensor, q_width: int, kv_width: int) -> Tensor | None:
    """The [T, q + 2 kv] qkv tensor that query and key are column slices of
    (vLLM's ``qkv.split``), or None."""
    if query.dim() != 2 or key.dim() != 2 or query.shape[0] != key.shape[0]:
        return None
    row = q_width + 2 * kv_width
    if (
        query.stride() != (row, 1)
        and query.shape[0] > 1
        or key.stride() != query.stride()
        or query.shape[1] != q_width
        or key.shape[1] != kv_width
        or key.data_ptr() != query.data_ptr() + q_width * query.element_size()
        or query.untyped_storage().data_ptr() != key.untyped_storage().data_ptr()
    ):
        return None
    tokens = query.shape[0]
    end = query.storage_offset() + (tokens - 1) * row + row
    if end * query.element_size() > query.untyped_storage().nbytes():
        return None
    return query.as_strided((tokens, row), (row, 1))


if not _LEAN:
    # -- RMSNorm -----------------------------------------------------------

    @torch.library.custom_op("hmd::rms_norm", mutates_args=())
    def rms_norm(
        x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None
    ) -> Tensor:
        from helion_mlir_cpu_utils import vllm_norm

        stats.call("rms_norm", x.shape[0])
        if _DIAG:
            _sig(
                "rms_norm",
                x.shape[0],
                x=x,
                weight=weight,
                eps=epsilon,
                vs=variance_size,
            )
        with _outer_scope("rms_norm", x.shape[0]), stats.OpScope("rms_norm"):
            return vllm_norm.rms_norm(x, weight, epsilon, variance_size)

    @rms_norm.register_fake
    def _(x, weight, epsilon, variance_size):
        return torch.empty_like(x)

    @torch.library.custom_op("hmd::fused_add_rms_norm", mutates_args=())
    def fused_add_rms_norm(
        x: Tensor,
        x_residual: Tensor,
        weight: Tensor | None,
        epsilon: float,
        variance_size: int | None,
    ) -> tuple[Tensor, Tensor]:
        from helion_mlir_cpu_utils import vllm_norm

        stats.call("fused_add_rms_norm", x.shape[0])
        if _DIAG:
            _sig(
                "fused_add_rms_norm",
                x.shape[0],
                x=x,
                residual=x_residual,
                weight=weight,
                eps=epsilon,
                vs=variance_size,
            )
        with (
            _outer_scope("fused_add_rms_norm", x.shape[0]),
            stats.OpScope("fused_add_rms_norm"),
        ):
            return vllm_norm.fused_add_rms_norm(
                x, x_residual, weight, epsilon, variance_size
            )

    @fused_add_rms_norm.register_fake
    def _(x, x_residual, weight, epsilon, variance_size):
        return torch.empty_like(x), torch.empty_like(x)

    # -- SiLU-and-mul --------------------------------------------------------

    @torch.library.custom_op("hmd::silu_and_mul", mutates_args=())
    def silu_and_mul(x: Tensor) -> Tensor:
        stats.call("silu_and_mul", x.shape[0])
        if _DIAG:
            _sig("silu_and_mul", x.shape[0], x=x)
            with _Outer("silu_and_mul", x.shape[0]):
                return _silu_and_mul_body(x)
        return _silu_and_mul_body(x)

    def _silu_and_mul_body(x: Tensor) -> Tensor:
        from helion_mlir_cpu_utils import vllm_ops

        d = x.shape[-1] // 2
        x2 = x.reshape(-1, x.shape[-1])
        out = torch.empty((x2.shape[0], d), dtype=x.dtype, device=x.device)
        with stats.OpScope("silu_and_mul"):
            vllm_ops.activation("silu_and_mul", out, x2)
        return out.view(*x.shape[:-1], d)

    @silu_and_mul.register_fake
    def _(x):
        return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

    @torch.library.custom_op("hmd::rope_neox", mutates_args=())
    def rope_neox(
        positions: Tensor,
        query: Tensor,
        key: Tensor,
        cos_sin_cache: Tensor,
        q_heads: int,
        kv_heads: int,
        head_size: int,
    ) -> tuple[Tensor, Tensor]:
        tokens = positions.numel()
        stats.call("rope", tokens)
        if _DIAG:
            _sig(
                "rope",
                tokens,
                positions=positions,
                query=query,
                key=key,
                cache=cos_sin_cache,
            )
            with _Outer("rope", tokens):
                return _rope_body(
                    positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size
                )
        return _rope_body(
            positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size
        )

    def _rope_body(positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size):
        from helion_mlir_cpu_utils import vllm_rope

        tokens = positions.numel()
        qw, kw = q_heads * head_size, kv_heads * head_size
        q2 = query.reshape(tokens, qw) if query.dim() != 2 else query
        k2 = key.reshape(tokens, kw) if key.dim() != 2 else key
        qkv = _qkv_of(q2, k2, qw, kw)
        if qkv is None:  # not slices of one qkv: copy (v's columns are not read)
            stats.event("rope_qkv_copied")
            qkv = torch.cat([q2, k2, k2], dim=1)
        with stats.OpScope("rope"):
            q, k = vllm_rope.qk_norm_rope(
                qkv, positions.flatten(), cos_sin_cache, q_heads, kv_heads, head_size
            )
        return q.view(query.shape), k.view(key.shape)

    @rope_neox.register_fake
    def _(positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size):
        return query.new_empty(query.shape), key.new_empty(key.shape)

else:
    from ._ops_lean import register as _register_lean

    _register_lean(_qkv_of)


@torch.library.custom_op("hmd::qk_norm_rope", mutates_args=())
def qk_norm_rope(
    qkv: Tensor,
    positions: Tensor,
    cos_sin_cache: Tensor,
    q_weight: Tensor,
    k_weight: Tensor,
    q_heads: int,
    kv_heads: int,
    head_size: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Qwen3's q_norm, k_norm and rotary_emb on qkv's q and k, fused."""
    from helion_mlir_cpu_utils import vllm_rope

    tokens = positions.numel()
    stats.call("qk_norm_rope", tokens)
    with stats.OpScope("qk_norm_rope"):
        return vllm_rope.qk_norm_rope(
            qkv.reshape(tokens, qkv.shape[-1]),
            positions.flatten(),
            cos_sin_cache,
            q_heads,
            kv_heads,
            head_size,
            q_weight,
            k_weight,
            eps,
        )


@qk_norm_rope.register_fake
def _(
    qkv, positions, cos_sin_cache, q_weight, k_weight, q_heads, kv_heads, head_size, eps
):
    tokens = positions.numel()
    return (
        qkv.new_empty((tokens, q_heads * head_size)),
        qkv.new_empty((tokens, kv_heads * head_size)),
    )


# -- Embedding -----------------------------------------------------------


@torch.library.custom_op("hmd::embedding", mutates_args=())
def embedding(ids: Tensor, weight: Tensor) -> Tensor:
    from helion_mlir_cpu_utils import vllm_embed

    stats.call("embedding", ids.numel())
    with stats.OpScope("embedding"):
        out = vllm_embed.embedding(ids.reshape(-1), weight)
    return out.view(*ids.shape, weight.shape[1])


@embedding.register_fake
def _(ids, weight):
    return weight.new_empty((*ids.shape, weight.shape[1]))


# -- Linear (PrepackedLinear), by handle ---------------------------------------

LINEARS: list = []  # PrepackedLinear per handle
LINEAR_KIND: list[str] = []  # "linear" or "lm_head", per handle


def new_linear(weight: Tensor, kind: str) -> int:
    from helion_mlir_cpu_utils.linear import PrepackedLinear

    LINEARS.append(PrepackedLinear(weight))
    LINEAR_KIND.append(kind)
    return len(LINEARS) - 1


if not _LEAN:

    @torch.library.custom_op("hmd::linear", mutates_args=())
    def linear(x: Tensor, bias: Tensor | None, handle: int) -> Tensor:
        kind = LINEAR_KIND[handle]
        lin = LINEARS[handle]
        x2 = x.reshape(-1, x.shape[-1]) if x.dim() != 2 else x
        stats.call(kind, x2.shape[0])
        t0, c0 = time.perf_counter(), stats._COMPILE_SECONDS[0]
        with stats.OpScope(kind):
            out = lin(x2, bias)
        if (
            stats._COMPILE_SECONDS[0] == c0 and not stats.NOSTATS
        ):  # calls without a compile
            rec = stats.SHAPE_T[f"{kind}|{x2.shape[0]}|{lin.n}|{x2.shape[1]}"]
            rec[0] += 1
            rec[1] += time.perf_counter() - t0
        if not out.is_contiguous():  # a view of a padded result (ragged N)
            out = out.contiguous()
        return out.view(*x.shape[:-1], lin.n)

    @linear.register_fake
    def _(x, bias, handle):
        return x.new_empty((*x.shape[:-1], LINEARS[handle].n))

else:
    _LINEAR_LIB = torch.library.Library("hmd", "FRAGMENT")
    _LINEAR_LIB.define("linear(Tensor x, Tensor? bias, int handle) -> Tensor")

    def _linear_lean(x, bias, handle):
        lin = LINEARS[handle]
        if x.dim() == 2:
            out = lin(x, bias)
            return out if out.is_contiguous() else out.contiguous()
        out = lin(x.reshape(-1, x.shape[-1]), bias)
        if not out.is_contiguous():
            out = out.contiguous()
        return out.view(*x.shape[:-1], lin.n)

    _LINEAR_LIB.impl("linear", _linear_lean, "CPU")

    @torch.library.register_fake("hmd::linear", lib=_LINEAR_LIB)
    def _(x, bias, handle):
        return x.new_empty((*x.shape[:-1], LINEARS[handle].n))


# -- MoE: the router's top-k on given logits, and the bf16 experts by handle --

MOES: list = []  # PrepackedMoE per handle
_TOPKS: dict = {}
MOE_ROUTINGS = ("renormalize", "logsumexp")


def new_moe(w13: Tensor, w2: Tensor, w13_bias, w2_bias, act: str) -> int:
    from helion_mlir_cpu_utils.vllm_moe import PrepackedMoE

    MOES.append(PrepackedMoE(w13, w2, w13_bias, w2_bias, act=act))
    return len(MOES) - 1


def _topk_of(experts: int, top_k: int, routing: str):
    """MoERouter's top-k without its gate (the gate is the model's linear)."""
    key = (experts, top_k, routing)
    topk = _TOPKS.get(key)
    if topk is None:
        from helion_mlir_cpu_utils.vllm_moe import MoERouter

        topk = _TOPKS[key] = MoERouter.without_gate(*key)
    return topk


_MOE_LIB = torch.library.Library("hmd", "FRAGMENT")
_MOE_LIB.define("moe_topk(Tensor logits, int top_k, int routing) -> (Tensor, Tensor)")
_MOE_LIB.define(
    "moe_experts(Tensor(a!) out, Tensor x, Tensor topk_weights, Tensor topk_ids, int handle) -> ()"
)


def _moe_topk(logits, top_k, routing):
    return _topk_of(int(logits.shape[1]), top_k, MOE_ROUTINGS[routing]).topk(logits)


def _moe_experts(out, x, topk_weights, topk_ids, handle):
    MOES[handle](out, x, topk_weights, topk_ids)


_MOE_LIB.impl("moe_topk", _moe_topk, "CPU")
_MOE_LIB.impl("moe_experts", _moe_experts, "CPU")


@torch.library.register_fake("hmd::moe_topk", lib=_MOE_LIB)
def _(logits, top_k, routing):
    t = logits.shape[0]
    return (
        logits.new_empty((t, top_k), dtype=torch.float32),
        logits.new_empty((t, top_k), dtype=torch.int32),
    )


@torch.library.register_fake("hmd::moe_experts", lib=_MOE_LIB)
def _(out, x, topk_weights, topk_ids, handle):
    return None

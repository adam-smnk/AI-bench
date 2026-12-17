"""What a decoder layer of vLLM's ``Gemma4DecoderLayer`` with a mixture of
experts does around its attention, its MLP and its experts (Gemma 4
26B-A4B; bf16, any number of tokens M):

- :func:`norm_add_norms`, after the attention: the post-attention norm, the
  residual add, and three norms of the sum (the MLP's, the experts' and the
  router's input);
- :class:`ScaledRouter`, the router: the gate product (bf16 logits), a
  softmax over all experts, the top k, renormalized over them and scaled
  per expert;
- :func:`moe_tail`, after the MLP and the experts: their two norms, the sum,
  the post-feedforward norm, the residual add and the layer scalar.

A value is rounded to bf16 only where it is stored, once, as in
:mod:`.vllm_gemma4_layer` (what Inductor fuses of vLLM's ops goes on in f32).
"""

from __future__ import annotations

import helion.language as hl
import torch
from torch import Tensor

from .kernels import per_config
from .vllm_gemma4_layer import _is_rows
from .vllm_gemma4_layer import _normed
from .vllm_moe import _kernel
from .vllm_prepared import PRIME_ROWS
from .vllm_prepared import Form
from .vllm_prepared import Prepared
from .vllm_prepared import as_dense
from .vllm_prepared import constant
from .vllm_prepared import require

_PREPARED = Prepared()


def _is_vector(w: object, width: int, dtype: torch.dtype) -> bool:
    return (
        isinstance(w, Tensor)
        and tuple(w.shape) == (width,)
        and w.dtype == dtype
        and w.device.type == "cpu"
    )


@per_config(backend="mlir", static_shapes=False)
def _norm_add_norms_kernel(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    first: Tensor,
    second: Tensor,
    third: Tensor,
    total: Tensor,
    out1: Tensor,
    out2: Tensor,
    out3: Tensor,
    eps: hl.constexpr,
) -> None:
    rows, hidden = x.shape
    hl.specialize(hidden)
    hl.specialize(residual.size(1))
    hl.specialize(weight.size(0))
    hl.specialize(first.size(0))
    hl.specialize(second.size(0))
    hl.specialize(third.size(0))
    hl.specialize(total.size(1))
    hl.specialize(out1.size(1))
    hl.specialize(out2.size(1))
    hl.specialize(out3.size(1))
    for tile in hl.tile(rows):
        torch._check(residual.size(0) == rows)
        torch._check(total.size(0) == rows)
        torch._check(out1.size(0) == rows)
        torch._check(out2.size(0) == rows)
        torch._check(out3.size(0) == rows)
        v = _normed(x[tile, :].to(torch.float32), weight[:], eps)
        v = v + residual[tile, :].to(torch.float32)
        total[tile, :] = v.to(total.dtype)
        scale = torch.rsqrt((v * v).mean(-1, keepdim=True) + eps)
        u = v * scale
        out1[tile, :] = (u * first[:]).to(out1.dtype)
        out2[tile, :] = (u * second[:]).to(out2.dtype)
        out3[tile, :] = (u * third[:]).to(out3.dtype)


def norm_add_norms(
    x: Tensor,
    residual: Tensor,
    weight: Tensor,
    next_weights: tuple[Tensor, Tensor, Tensor],
    epsilon: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``total = rms_norm(x, weight) + residual`` and the norm of ``total`` with
    each of three f32 weights ``[N]`` (the factor of each row computed once) of
    bf16 ``[M, N]``: ``(total, normed1, normed2, normed3)``, new tensors."""
    op = "norm_add_norms"
    width = x.shape[-1] if isinstance(x, Tensor) and x.dim() else 0
    require(
        _is_rows(x, width) and _is_rows(residual, width) and x.shape == residual.shape,
        op,
        "x and residual must be bf16 [M, N] of one shape",
    )
    require(
        _is_vector(weight, width, torch.bfloat16),
        op,
        f"the weight must be bf16 [{width}]",
    )
    require(
        len(next_weights) == 3
        and all(_is_vector(w, width, torch.float32) for w in next_weights),
        op,
        f"next_weights must be three f32 [{width}]",
    )
    x, residual, weight = as_dense(x), as_dense(residual), as_dense(weight)
    nexts = tuple(as_dense(w) for w in next_weights)
    made = tuple(torch.empty(x.shape, dtype=x.dtype) for _ in range(4))
    if x.numel() == 0:
        return made
    rows, vec = (PRIME_ROWS, width), (width,)
    key = (op, width, epsilon)
    entry = _PREPARED.get(key)
    if entry is None:
        with torch.inference_mode(False):
            prime = (
                torch.zeros(rows, dtype=torch.bfloat16),
                torch.zeros(rows, dtype=torch.bfloat16),
                torch.zeros(vec, dtype=torch.bfloat16),
                *(torch.zeros(vec, dtype=torch.float32) for _ in range(3)),
                *(torch.zeros(rows, dtype=torch.bfloat16) for _ in range(4)),
            )
        entry = _PREPARED.prepare(
            key,
            _norm_add_norms_kernel((1,)),
            prime,
            (hl.constexpr(float(epsilon)),),
        )
    entry.run(x, residual, weight, *nexts, *made)
    return made


def norm_add_norms_form(
    width: int,
    epsilon: float,
    weight: Tensor,
    next_weights: tuple[Tensor, Tensor, Tensor],
) -> Form | None:
    """The :class:`~.vllm_prepared.Form` of :func:`norm_add_norms` with these
    weights, any rows: args ``("x", "residual", weight, *next_weights,
    "total", "out1", "out2", "out3")``, written into the last four. None
    before a first call."""
    entry = _PREPARED.get(("norm_add_norms", width, epsilon))
    if entry is None or not entry.native:
        return None
    nexts = tuple(as_dense(w) for w in next_weights)

    def fallback(x, residual, weight, first, second, third, *outs):
        made = norm_add_norms(x, residual, weight, (first, second, third), epsilon)
        for out, new in zip(outs, made):
            out.copy_(new)

    return Form(
        ("norm_add_norms", width, epsilon, id(entry)),
        entry.call,
        ("x", "residual", as_dense(weight), *nexts, "total", "out1", "out2", "out3"),
        ("total", "out1", "out2", "out3"),
        fallback,
    )


@per_config(backend="mlir", static_shapes=False)
def _moe_tail_kernel(
    mlp: Tensor,
    experts: Tensor,
    residual: Tensor,
    mlp_weight: Tensor,
    experts_weight: Tensor,
    weight: Tensor,
    scalar: Tensor,
    out: Tensor,
    eps: hl.constexpr,
) -> None:
    rows, hidden = mlp.shape
    hl.specialize(hidden)
    hl.specialize(experts.size(1))
    hl.specialize(residual.size(1))
    hl.specialize(mlp_weight.size(0))
    hl.specialize(experts_weight.size(0))
    hl.specialize(weight.size(0))
    hl.specialize(scalar.size(0))
    hl.specialize(out.size(1))
    for tile in hl.tile(rows):
        torch._check(experts.size(0) == rows)
        torch._check(residual.size(0) == rows)
        torch._check(out.size(0) == rows)
        a = _normed(mlp[tile, :].to(torch.float32), mlp_weight[:], eps)
        b = _normed(experts[tile, :].to(torch.float32), experts_weight[:], eps)
        v = _normed(a + b, weight[:], eps) + residual[tile, :].to(torch.float32)
        out[tile, :] = (v * scalar[0].to(torch.float32)).to(out.dtype)


def moe_tail(
    mlp: Tensor,
    experts: Tensor,
    residual: Tensor,
    weights: tuple[Tensor, Tensor, Tensor],
    scalar: Tensor,
    epsilon: float,
) -> Tensor:
    """``(rms_norm(rms_norm(mlp, w1) + rms_norm(experts, w2), w) + residual) *
    scalar`` of bf16 ``[M, N]``, ``weights = (w1, w2, w)`` bf16 ``[N]``,
    ``scalar`` bf16 ``[1]``: a new tensor."""
    op = "moe_tail"
    width = mlp.shape[-1] if isinstance(mlp, Tensor) and mlp.dim() else 0
    require(
        all(_is_rows(t, width) for t in (mlp, experts, residual))
        and mlp.shape == experts.shape == residual.shape,
        op,
        "mlp, experts and residual must be bf16 [M, N] of one shape",
    )
    require(
        len(weights) == 3
        and all(_is_vector(w, width, torch.bfloat16) for w in weights),
        op,
        f"the weights must be three bf16 [{width}]",
    )
    require(_is_vector(scalar, 1, torch.bfloat16), op, "scalar must be bf16 [1]")
    args = tuple(as_dense(t) for t in (mlp, experts, residual, *weights, scalar))
    out = torch.empty(mlp.shape, dtype=mlp.dtype)
    if mlp.numel() == 0:
        return out
    rows, vec = (PRIME_ROWS, width), (width,)
    key = (op, width, epsilon)
    entry = _PREPARED.get(key)
    if entry is None:
        with torch.inference_mode(False):
            prime = (
                *(torch.zeros(rows, dtype=torch.bfloat16) for _ in range(3)),
                *(torch.zeros(vec, dtype=torch.bfloat16) for _ in range(3)),
                torch.zeros((1,), dtype=torch.bfloat16),
                torch.zeros(rows, dtype=torch.bfloat16),
            )
        entry = _PREPARED.prepare(
            key, _moe_tail_kernel((1,)), prime, (hl.constexpr(float(epsilon)),)
        )
    entry.run(*args, out)
    return out


def moe_tail_form(
    width: int,
    epsilon: float,
    weights: tuple[Tensor, Tensor, Tensor],
    scalar: Tensor,
) -> Form | None:
    """The :class:`~.vllm_prepared.Form` of :func:`moe_tail` with these
    weights, any rows: args ``("mlp", "experts", "residual", *weights,
    scalar, "out")``, written into ``out``. None before a first call."""
    entry = _PREPARED.get(("moe_tail", width, epsilon))
    if entry is None or not entry.native:
        return None

    def fallback(mlp, experts, residual, w1, w2, w, scalar, out):
        out.copy_(moe_tail(mlp, experts, residual, (w1, w2, w), scalar, epsilon))

    return Form(
        ("moe_tail", width, epsilon, id(entry)),
        entry.call,
        (
            *("mlp", "experts", "residual"),
            *(as_dense(w) for w in weights),
            as_dense(scalar),
            "out",
        ),
        ("out",),
        fallback,
    )


def _scaled_topk(
    logits: Tensor, scale: Tensor, tw: Tensor, tid: Tensor, pos: Tensor
) -> None:
    """Per row of ``logits`` ``[T, E]`` (T a runtime size): a softmax over all E
    in f32, the top ``k`` (``tw.size(1)``) of it in the order of
    :func:`.vllm_moe._router_topk` (larger first, of equal values the lowest
    expert; NaN above every number), the k weights divided by their sum, then
    each times ``scale`` ``[E]`` (f32) of its expert. ``pos`` is ``arange(E)``
    (int32)."""
    n_tok, n_exp = logits.shape
    n_exp = hl.specialize(n_exp)
    k = hl.specialize(tw.size(1))
    hl.specialize(tid.size(1))
    hl.specialize(pos.size(0))
    hl.specialize(scale.size(0))
    for tt in hl.tile(n_tok):
        row = logits[tt, :].to(torch.float32)
        idx = pos[None, :]
        mx = torch.amax(row, dim=1, keepdim=True)
        ex = torch.exp(row - mx)
        row = ex / torch.sum(ex, dim=1)[:, None]
        key = torch.where(row != row, float("inf"), row)
        norm = hl.zeros([tt], dtype=torch.float32)
        taken = hl.zeros([tt, n_exp], dtype=torch.float32)
        for j in hl.grid(k):
            cand = torch.where(taken > 0.0, float("-inf"), key)
            m = torch.amax(cand, dim=1)
            hit = torch.logical_and(cand == m[:, None], taken == 0.0)
            at = torch.amin(torch.where(hit, idx, n_exp), dim=1)
            pick = idx == at[:, None]
            v = torch.sum(torch.where(pick, row, 0.0), dim=1)
            norm = norm + v
            tid[tt, j] = at
            tw[tt, j] = v
            taken = torch.where(pick, 1.0, taken)
        for j2 in hl.grid(k):
            at2 = tid[tt, j2]
            s = torch.sum(torch.where(idx == at2[:, None], scale[None, :], 0.0), dim=1)
            tw[tt, j2] = tw[tt, j2] / norm * s


_ROUTER = Prepared()


class ScaledRouter:
    """Gemma 4's MoE router (vLLM's ``gemma4_routing_function_torch``):
    ``router(x) -> (topk_weights f32, topk_ids int32)``, both ``[T, k]`` and
    new per call. The gate product ``x @ gate.T`` (bf16 logits, as vLLM's
    CPU gate rounds them), then :func:`_scaled_topk` with ``scale`` ``[E]``
    (taken as f32). Ties go to the lowest expert."""

    def __init__(self, gate: Tensor, top_k: int, scale: Tensor) -> None:
        from .linear import PrepackedLinear

        op = "ScaledRouter"
        require(
            gate.dim() == 2 and 1 <= top_k <= int(gate.shape[0]),
            op,
            "gate must be [E, H] and 1 <= top_k <= E",
        )
        self.experts, self.hidden = map(int, gate.shape)
        require(
            tuple(scale.shape) == (self.experts,),
            op,
            f"scale must be [{self.experts}]",
        )
        self.top_k = top_k
        self.gate = PrepackedLinear(gate)
        with torch.inference_mode(False):
            self.scale = scale.detach().to(torch.float32).contiguous().clone()
        e = self.experts
        self.pos = constant(
            ("vllm_moe-pos", e), lambda: torch.arange(e, dtype=torch.int32)
        )

    def topk(self, logits: Tensor) -> tuple[Tensor, Tensor]:
        """The weights and ids of given logits ``[T, E]``."""
        if logits.dim() != 2 or logits.shape[1] != self.experts:
            require(
                False,
                "ScaledRouter",
                f"logits must be [T, {self.experts}], got {tuple(logits.shape)}",
            )
        t = int(logits.shape[0])
        tw = torch.empty((t, self.top_k), dtype=torch.float32)
        tid = torch.empty((t, self.top_k), dtype=torch.int32)
        if t == 0:
            return tw, tid
        if logits.stride() != (self.experts, 1):
            logits = as_dense(logits)
        # One token has a static compile of its own (see vllm_moe.MoERouter).
        one = t == 1
        key = (self.experts, self.top_k, logits.dtype, one)
        entry = _ROUTER.get(key)
        if entry is None:
            rows = 1 if one else PRIME_ROWS
            with torch.inference_mode(False):
                prime = (
                    torch.zeros((rows, self.experts), dtype=logits.dtype),
                    torch.ones((self.experts,), dtype=torch.float32),
                    torch.empty((rows, self.top_k), dtype=torch.float32),
                    torch.empty((rows, self.top_k), dtype=torch.int32),
                )
            entry = _ROUTER.prepare(
                key,
                _kernel(_scaled_topk, 1, static_shapes=one),
                prime,
                (self.pos,),
            )
        entry.run(logits, self.scale, tw, tid)
        return tw, tid

    def form(self, rows: int, dtype: torch.dtype = torch.bfloat16) -> Form | None:
        """The :class:`~.vllm_prepared.Form` of :meth:`topk` of ``rows`` rows
        of ``dtype`` logits: args ``("logits", scale, "topk_weights",
        "topk_ids")``, written into the last two. None before such a call
        compiled it."""
        entry = _ROUTER.get((self.experts, self.top_k, dtype, rows == 1))
        if entry is None or not entry.native:
            return None

        def fallback(logits, scale, tw, tid):
            made = self.topk(logits)
            tw.copy_(made[0])
            tid.copy_(made[1])

        return Form(
            ("scaled router", rows, id(entry)),
            entry.call,
            ("logits", self.scale, "topk_weights", "topk_ids"),
            ("topk_weights", "topk_ids"),
            fallback,
        )

    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]:
        return self.topk(self.gate(x))

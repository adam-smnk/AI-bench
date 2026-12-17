"""What the MoE family (hmd_vllm/plugin.py, ``moe``) takes and refuses, on vLLM's
own classes without a model or a kernel run. Needs vLLM: ``python -m pytest
test_moe_hook.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from hmd_vllm import ops
from hmd_vllm import plugin

E, H, INTER = 4, 32, 32


@pytest.fixture
def hooks(monkeypatch):
    """The family's hooks over stand-ins of vLLM's originals (restored after
    the test): (router class, experts class, what the originals saw)."""
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.layers.fused_moe.router import cpu_router

    seen = []
    router, experts = cpu_router.CPURouter, cpu_moe.X86CPUUnquantizedExperts
    # (On a class, monkeypatch records the class's own attribute and deletes
    # what wasn't there, so the inherited methods come back as they were.)
    monkeypatch.setattr(
        router, "_compute_routing", lambda *a, **k: seen.append("vLLM's routing")
    )
    monkeypatch.setattr(
        experts,
        "process_weights_after_loading",
        lambda self, layer: seen.append("vLLM's load"),
    )
    monkeypatch.setattr(experts, "apply", lambda *a: seen.append("vLLM's apply"))
    monkeypatch.setattr(cpu_moe, "is_zentorch_moe_supported", lambda layer: False)
    monkeypatch.setattr(ops, "MOES", [])
    plugin._moe()
    return router, experts, seen


def _router(router_cls, **changes):
    r = router_cls.__new__(router_cls)
    r.__dict__.update(
        {
            "use_grouped_topk": False,
            "scoring_func": "softmax",
            "custom_routing_function": None,
            "renormalize": True,
            "top_k": 2,
            **changes,
        }
    )
    return r


@pytest.mark.parametrize(
    ("changes", "dtype"),
    [
        ({"use_grouped_topk": True}, torch.bfloat16),
        ({"custom_routing_function": lambda *a: None}, torch.bfloat16),
        ({"scoring_func": "sigmoid"}, torch.bfloat16),
        ({}, torch.float16),
    ],
)
def test_routings_we_leave_to_vllm(hooks, changes, dtype):
    router_cls, _, seen = hooks
    r = _router(router_cls, **changes)
    r._compute_routing(None, torch.zeros(3, E, dtype=dtype), torch.int32)
    assert seen == ["vLLM's routing"]


@pytest.mark.parametrize("renormalize", [True, False])
def test_a_softmax_top_k_takes_our_router(hooks, monkeypatch, renormalize):
    router_cls, _, seen = hooks
    asked = []

    def topk_of(experts, top_k, routing):
        asked.append((experts, top_k, routing))
        return SimpleNamespace(
            topk=lambda logits: (
                torch.zeros(logits.shape[0], top_k),
                torch.zeros(logits.shape[0], top_k, dtype=torch.int32),
            )
        )

    monkeypatch.setattr(ops, "_topk_of", topk_of)
    r = _router(router_cls, renormalize=renormalize)
    w, ids = r._compute_routing(None, torch.zeros(3, E, dtype=torch.bfloat16), None)
    assert seen == [] and w.shape == ids.shape == (3, 2)
    assert asked == [(E, 2, "renormalize" if renormalize else "logsumexp")]


def _experts(cls, act="silu", ep_size=1, eplb=False, local=E, logical=E):
    x = cls.__new__(cls)
    x.moe_config = SimpleNamespace(
        activation=SimpleNamespace(value=act),
        num_experts=E,
        num_local_experts=local,
        num_logical_experts=logical,
        moe_parallel_config=SimpleNamespace(ep_size=ep_size, enable_eplb=eplb),
    )
    return x


def _layer(dtype=torch.bfloat16, **attrs):
    layer = torch.nn.Module()
    g = torch.Generator().manual_seed(0)
    layer.w13_weight = torch.nn.Parameter(
        torch.randn(E, 2 * INTER, H, generator=g).to(dtype), requires_grad=False
    )
    layer.w2_weight = torch.nn.Parameter(
        torch.randn(E, H, INTER, generator=g).to(dtype), requires_grad=False
    )
    for name, value in attrs.items():
        setattr(layer, name, value)
    return layer


@pytest.mark.parametrize(
    ("experts", "layer", "why"),
    [
        ({"act": "relu2"}, {}, "activation relu2"),
        ({}, {"dtype": torch.float16}, "weights of torch.float16"),
        ({"ep_size": 2}, {}, "expert parallelism or EPLB"),
        ({"eplb": True}, {}, "expert parallelism or EPLB"),
        ({"local": 2}, {}, "an expert map or redundant experts"),
        ({"logical": 3}, {}, "an expert map or redundant experts"),
        ({}, {"expert_map": torch.arange(E)}, "an expert map"),
    ],
)
def test_experts_we_refuse_at_load_keep_vllms_weights(hooks, experts, layer, why):
    """Refused at load, not when they run: vLLM's own load runs and its
    weights stay."""
    _, cls, seen = hooks
    x, lay = _experts(cls, **experts), _layer(**layer)
    assert plugin.moe_refusal(x, lay) == why
    before = lay.w13_weight.data.clone()
    x.process_weights_after_loading(lay)
    assert seen == ["vLLM's load"] and ops.MOES == []
    assert getattr(lay, "_hmd_moe", None) is None
    assert torch.equal(lay.w13_weight.data, before)


def test_experts_we_take_are_packed_and_vllms_weights_dropped(hooks):
    _, cls, seen = hooks
    x, lay = _experts(cls), _layer()
    x.process_weights_after_loading(lay)
    assert seen == [] and lay._hmd_moe == x._hmd_moe == 0
    assert ops.MOES[0].experts == E and ops.MOES[0].act == "silu"
    for w, shape in (
        (lay.w13_weight, (E, 2 * INTER, H)),
        (lay.w2_weight, (E, H, INTER)),
    ):
        assert w.shape == shape  # (vLLM's checks read the shapes)
        assert w.untyped_storage().nbytes() == 2  # one bf16 element


def _apply(cls, x, *, weights, expert_map=None, on_input=False, act="silu"):
    out = torch.zeros(3, H, dtype=torch.bfloat16)
    cls.apply(
        x,
        out,
        torch.zeros(3, H, dtype=torch.bfloat16),
        None,
        None,
        weights,
        torch.zeros(3, 2, dtype=torch.int64),
        SimpleNamespace(value=act),
        E,
        expert_map,
        None,
        None,
        None,
        None,
        None,
        on_input,
    )
    return out


def test_apply_runs_our_experts_or_vllms(hooks, monkeypatch):
    _, cls, seen = hooks
    got = []

    class Experts:
        act = "silu"

        def __call__(self, out, x, tw, tid):
            got.append((tw.clone(), tid.dtype))

    monkeypatch.setattr(ops, "MOES", [Experts()])
    weights = torch.full((3, 2), 0.25)
    # Not ours (no handle): vLLM's apply.
    _apply(cls, _experts(cls), weights=weights)
    assert seen == ["vLLM's apply"] and got == []
    x = _experts(cls)
    x._hmd_moe = 0
    _apply(cls, x, weights=weights)
    assert torch.equal(got[-1][0], weights) and got[-1][1] == torch.int32
    # Weights applied to the input already (top-1): the experts' weights are 1.
    _apply(cls, x, weights=weights, on_input=True)
    assert torch.equal(got[-1][0], torch.ones(3, 2))
    with pytest.raises(RuntimeError, match="expert maps"):
        _apply(cls, x, weights=weights, expert_map=torch.arange(E))
    with pytest.raises(RuntimeError, match="other activations"):
        _apply(cls, x, weights=weights, act="gelu")

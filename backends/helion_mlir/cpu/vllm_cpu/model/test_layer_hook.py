"""What the layer hook takes and refuses (hmd_vllm/layer.py), on vLLM's own classes
without a model. Needs vLLM: ``python -m pytest test_layer_hook.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from hmd_vllm import layer as hook

D, HQ, HK = 64, 8, 2


@pytest.fixture(autouse=True)
def _vllm_config():
    """vLLM's norms look up the current config when they are made."""
    from vllm.config import VllmConfig
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


def _norm(**changes):
    from vllm.model_executor.layers.layernorm import RMSNorm

    return RMSNorm(changes.pop("size", D), **{"eps": 1e-6, **changes})


def _attention(**parts):
    attn = torch.nn.Module()
    attn.head_dim = D
    for name in ("qkv_proj", "o_proj", "rotary_emb", "attn"):
        setattr(attn, name, torch.nn.Identity())
    for name, part in parts.items():
        setattr(attn, name, part)
    return attn


def _spec(q_norm=None, k_norm=None):
    def linear(n, k):
        weight = torch.zeros(n, k, dtype=torch.bfloat16)
        return SimpleNamespace(unpacked_weight=lambda: weight)

    return hook.AttentionSpec(
        *(linear((HQ + 2 * HK) * D, 256), None, linear(256, HQ * D), None),
        *(HQ, HK, D, D**-0.5, -1, 0.0, None, q_norm, k_norm, 1e-6),
    )


class _WithoutNorm:
    """The fused block of a kernel tree that knows no q/k norm."""

    def __init__(self, qkv, o, q_heads, kv_heads, head_dim):
        pass


@pytest.fixture
def without_norm(monkeypatch):
    ab = pytest.importorskip("helion_mlir_cpu_utils.vllm_attn_block")
    monkeypatch.setattr(ab, "FusedAttention", _WithoutNorm)


@pytest.mark.parametrize("which", [("q_norm",), ("k_norm",), ("q_norm", "k_norm")])
def test_the_fused_slot_refuses_a_norm_its_block_would_skip(without_norm, which):
    """Such a block takes the layer's weights: without the refusal the norm is
    skipped without a word."""
    norms = {name: torch.ones(D, dtype=torch.bfloat16) for name in which}
    with pytest.raises(hook.UnsupportedError, match="q/k norm"):
        hook.FusedAttention(_spec(**norms))
    hook.FusedAttention(_spec())


def test_the_fused_slot_hands_the_norms_over(monkeypatch):
    ab = pytest.importorskip("helion_mlir_cpu_utils.vllm_attn_block")
    seen = {}

    class Block:
        def __init__(self, *args, q_norm=None, k_norm=None, norm_eps=0.0):
            seen.update(q=q_norm, k=k_norm, eps=norm_eps)

    monkeypatch.setattr(ab, "FusedAttention", Block)
    q_norm, k_norm = (torch.ones(D, dtype=torch.bfloat16) for _ in "qk")
    hook.FusedAttention(_spec(q_norm, k_norm))
    assert seen["q"] is q_norm
    assert seen["k"] is k_norm
    assert seen["eps"] == 1e-6


@pytest.mark.parametrize("windows", [False, True])
def test_the_fused_slot_takes_windows_only_where_asked(monkeypatch, windows):
    """Llama's and Qwen3's layers with a sliding window keep the separate kernels
    even in a tree whose block takes windows; Gemma 4's layers ask for them."""
    ab = pytest.importorskip("helion_mlir_cpu_utils.vllm_attn_block")

    class Block:
        def __init__(self, *args, norm_v=False, stores_kv=True, **norms):
            pass

    monkeypatch.setattr(ab, "FusedAttention", Block)
    spec = _spec()._replace(sliding_window=512)
    if windows:
        hook.FusedAttention(spec, windows=True)
    else:
        with pytest.raises(hook.UnsupportedError, match="sliding window"):
            hook.FusedAttention(spec)


def test_a_refused_block_runs_the_separate_kernels(monkeypatch, without_norm):
    monkeypatch.setenv("HMD_VLLM_LAYER_ATTN", "fused")
    weight = torch.ones(D, dtype=torch.bfloat16)
    before = hook.NOT_TAKEN.total()
    block = hook._block("attn", _spec(weight, weight))
    assert type(block) is hook.SeparateAttention
    assert hook.NOT_TAKEN.total() == before + 1
    assert any("q/k norm" in why for why in hook.NOT_TAKEN)


def test_the_separate_block_passes_the_norms_on():
    q_norm, k_norm = (torch.full((D,), v, dtype=torch.bfloat16) for v in (2.0, 3.0))
    spec = _spec(q_norm, k_norm)
    seen = []

    def rope(*args):
        seen.append(args)
        raise StopIteration

    qkv = torch.zeros(3, (HQ + 2 * HK) * D, dtype=torch.bfloat16)
    rotary = SimpleNamespace(cos_sin_cache=torch.zeros(4, D, dtype=torch.bfloat16))
    block = hook.SeparateAttention(spec._replace(qkv=lambda *_: qkv, rotary=rotary))
    block._rope = rope
    with pytest.raises(StopIteration):
        block(
            torch.zeros(3, 256, dtype=torch.bfloat16),
            SimpleNamespace(positions=torch.arange(3)),
            None,
        )
    assert seen[0][-3] is q_norm
    assert seen[0][-2] is k_norm
    assert seen[0][-1] == 1e-6


def test_attention_parts_we_know():
    assert hook._why_not_norms(_attention()) is None
    assert hook._why_not_norms(_attention(q_norm=_norm(), k_norm=_norm())) is None


@pytest.mark.parametrize(
    ("parts", "why"),
    [
        ({"v_norm": torch.nn.Identity()}, "attention with v_norm"),
        ({"q_norm": _norm}, "q/k norm NoneType"),
        ({"k_norm": _norm}, "q/k norm NoneType"),
        ({"q_norm": _norm, "k_norm": torch.nn.LayerNorm(D)}, "q/k norm LayerNorm"),
        (
            {"q_norm": lambda: _norm(has_weight=False), "k_norm": _norm},
            "without a weight",
        ),
        ({"q_norm": lambda: _norm(size=HQ * D), "k_norm": _norm}, "without a weight"),
        ({"q_norm": _norm, "k_norm": lambda: _norm(eps=1e-5)}, "different eps"),
    ],
)
def test_attention_parts_we_refuse(parts, why):
    made = {
        name: part if isinstance(part, torch.nn.Module) else part()
        for name, part in parts.items()
    }
    assert why in hook._why_not_norms(_attention(**made))


def test_the_layers_we_replace_are_the_models_own():
    """Each architecture's model builds its layers of the classes we look for."""
    for arch in hook._architectures():
        names = arch.layer.forward.__code__.co_names
        assert {"input_layernorm", "self_attn", "mlp"} <= set(names)
        assert "post_attention_layernorm" in names


def test_a_refused_call_of_the_sequence_runs_on_the_stacks_step(monkeypatch):
    """Where a layer's bound attention call refuses its tensors inside the
    stack's native sequence, the layer's attention block runs instead, on the
    step the sequence runs for. No kernel runs."""
    pytest.importorskip("helion_mlir_backend")
    refused = object()
    monkeypatch.setattr(hook, "REFUSED", refused)
    t = torch.zeros(4, 8, dtype=torch.bfloat16)
    form = (4, 1)
    seen = []

    class Attention:
        def __init__(self, cache):
            self.cache = cache

        def rows_of(self, kv):
            return (self.cache,)

        def __call__(self, x, step, kv):
            seen.append((step, kv))
            return x

    def norm_call(*args):
        """A bound add + norm: writes its outputs, returns nothing."""

    def layer(first):
        cache = torch.zeros(1)
        bound = hook.Bound(
            *(cache, None if first else norm_call, t),
            *(lambda *_: refused, (), t, ()),
            *(norm_call, t, lambda n, *_: n, ()),
        )
        return SimpleNamespace(
            _bound={form: bound},
            _kv=SimpleNamespace(whole=torch.zeros(1)),
            _attention=Attention(cache),
            _pre=lambda x, residual: (x, x),
            _post=lambda h, residual: (h, h),
            _mlp=lambda x: x,
        )

    layers = [layer(True), layer(False)]
    stack = hook.Stack(layers)
    stack._attention_modules = [SimpleNamespace(kv_cache=x._kv.whole) for x in layers]
    args = hook.StepArgs(form, t, (t, t, t), (), (), t, t, t, t)
    step = SimpleNamespace(shared=[args])
    before = hook.NOT_TAKEN["bound call refused: attention block"]
    assert stack._run_sequence(step, t, None) is not None
    assert seen == [(step, layers[0]._kv), (step, layers[1]._kv)]
    assert hook.NOT_TAKEN["bound call refused: attention block"] == before + 2


def _moe_block(**changes):
    """A sparse MoE block as vLLM's Qwen3MoeSparseMoeBlock holds it, made of
    vLLM's own classes without weights: experts packed by our MoE family, one
    CPU router with a softmax top-k, a replicated gate packed by our linear
    family. ``changes``: attributes to set on the block, the router or the gate
    (``router_...``, ``gate_...``)."""
    from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
    from vllm.model_executor.layers.linear import ReplicatedLinear

    router = CPURouter.__new__(CPURouter)
    router.__dict__.update(
        use_grouped_topk=False,
        scoring_func="softmax",
        custom_routing_function=None,
        routed_scaling_factor=1.0,
        e_score_correction_bias=None,
    )
    gate = ReplicatedLinear.__new__(ReplicatedLinear)
    torch.nn.Module.__init__(gate)
    gate.bias, gate._hmd_linear = None, 0
    experts = torch.nn.Module()
    experts._hmd_moe, experts.router = 0, router
    mlp = torch.nn.Module()
    mlp.experts, mlp.gate = experts, gate
    for name, value in changes.items():
        if name.startswith("router_"):
            setattr(router, name[len("router_") :], value)
        elif name.startswith("gate_"):
            setattr(gate, name[len("gate_") :], value)
        else:
            setattr(mlp, name, value)
    return mlp


def test_a_moe_block_of_ours_is_taken():
    mlp = _moe_block()
    assert hook._moe_of(mlp) == (mlp.experts, mlp.experts.router)
    assert hook._why_not_moe(mlp) is None
    # A dense MLP is no MoE block: the plain MLP slot takes it.
    assert hook._moe_of(torch.nn.Module()) is None


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        # vLLM's own experts (not packed by our family) would run on our MLP slot.
        ({"experts": torch.nn.Module()}, "MoE experts not ours"),
        # The routings our top-k doesn't compute.
        ({"router_use_grouped_topk": True}, "routing other than softmax top-k"),
        ({"router_scoring_func": "sigmoid"}, "routing other than softmax top-k"),
        ({"router_routed_scaling_factor": 2.5}, "routing other than softmax top-k"),
        (
            {"router_e_score_correction_bias": torch.zeros(4)},
            "routing other than softmax top-k",
        ),
        # Parts the slot has no kernel for, or would skip.
        ({"shared_expert": torch.nn.Module()}, "MoE with shared experts"),
        ({"gate_bias": torch.nn.Parameter(torch.zeros(4))}, "MoE gate with a bias"),
        ({"gate__hmd_linear": None}, "MoE gate without our packed weight"),
        ({"tp_size": 2}, "tensor or expert-parallel"),
        ({"ep_size": 2}, "tensor or expert-parallel"),
        ({"is_sequence_parallel": True}, "sequence-parallel MoE"),
    ],
)
def test_moe_blocks_we_refuse(changes, why):
    assert why in hook._why_not_moe(_moe_block(**changes))


def test_a_moe_block_needs_one_router():
    """Two routers (or none) leave the top-k's routing unknown."""
    mlp = _moe_block()
    assert hook._why_not_moe(mlp) is None
    cls = type(mlp.experts.router)
    mlp.experts.other = cls.__new__(cls)
    assert "without one CPU router" in hook._why_not_moe(mlp)

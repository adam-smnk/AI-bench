"""What the Gemma 4 layer hook (hmd_vllm/gemma4.py) needs of the shared one. Needs
vLLM: ``python -m pytest test_gemma4_hook.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

from hmd_vllm import gemma4
from hmd_vllm import layer as hook


def test_a_step_of_several_kv_groups(monkeypatch):
    """Each group keeps its step while the layers alternate; new positions drop all."""
    monkeypatch.setattr(hook, "_STEPS", [])

    def group():
        names = ("scheduler_metadata", "block_table", "query_start_loc", "seq_lens")
        return SimpleNamespace(**dict.fromkeys(names)), torch.zeros(3)

    groups = [group() for _ in range(6)]
    positions = torch.arange(3)
    steps = [hook._step_of(*g, positions) for g in groups]
    assert len({id(s) for s in steps}) == 6
    for _ in range(2):
        for g, step in zip(groups, steps):
            assert hook._step_of(*g, positions) is step
    later = hook._step_of(*groups[0], torch.arange(3))
    assert later is not steps[0]
    assert hook._STEPS == [later]


@pytest.mark.parametrize("tokens", [1, 7])
def test_a_layers_slice_of_the_last_inputs_gives_all(monkeypatch, tokens):
    """By its address; any other tensor is copied to the layer's place."""
    layers, width = 5, 32
    whole = torch.randn(tokens, layers, width)
    made = SimpleNamespace(layers=layers, last=whole)
    monkeypatch.setattr(gemma4, "INPUTS", [SimpleNamespace(layers=9, last=None), made])
    for layer in range(layers):
        one = whole[:, layer]
        assert gemma4.every_layers_inputs(one, layer, layers) is whole
        assert gemma4.every_layers_inputs(one, layer, layers, alone=True) is whole
        for other, at in (
            (one.clone(), layer),
            (one, (layer + 1) % layers),
            (whole[:, layer].flip(0), layer),
        ):
            got = gemma4.every_layers_inputs(other, at, layers, alone=True)
            assert got is not whole
            assert got.shape == whole.shape
            assert torch.equal(got[:, at], other)


def test_several_layers_never_read_a_copy(monkeypatch):
    """The stack's layers read every layer's place: a slice that isn't the last
    result's is refused rather than copied with the other places zero."""
    whole = torch.randn(3, 4, 16)
    monkeypatch.setattr(gemma4, "INPUTS", [SimpleNamespace(layers=4, last=whole)])
    assert gemma4.every_layers_inputs(whole[:, 0], 0, 4) is whole
    with pytest.raises(RuntimeError, match="zeros"):
        gemma4.every_layers_inputs(whole[:, 0].clone(), 0, 4)


def _build(monkeypatch, refused=(), inputs=True, hidden_layers=3):
    """:func:`gemma4.build` on 3 fake layers (those in ``refused`` refused), with the
    stack on and the per-layer inputs taken or not; the layers made. No kernel."""
    from vllm.model_executor.models import gemma4 as vllm_gemma4

    class Decoder:
        def __init__(self, i):
            linear = SimpleNamespace(_hmd_linear=i)
            self.self_attn = SimpleNamespace(
                is_kv_shared_layer=False, qkv_proj=linear, o_proj=linear
            )
            self.mlp = SimpleNamespace(gate_up_proj=linear, down_proj=linear)
            self.per_layer_input_gate = self.per_layer_projection = linear
            self.layer_idx = i

    class Made:
        def __init__(self, module):
            self.index = module.layer_idx

    found = [Decoder(i) for i in range(3)]
    model = SimpleNamespace(modules=lambda: iter(found))
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=hidden_layers)
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
    )
    monkeypatch.setattr(vllm_gemma4, "Gemma4DecoderLayer", Decoder)
    monkeypatch.setattr(gemma4, "Gemma4Layer", Made)
    monkeypatch.setattr(
        gemma4, "_why_not", lambda m, c: "refused" if m.layer_idx in refused else None
    )
    monkeypatch.setattr(gemma4, "_build_inputs", lambda m, c: inputs)
    monkeypatch.setattr(gemma4, "_STACK", True)
    monkeypatch.setattr(gemma4, "_KEPT_ROWS", [64])
    monkeypatch.setattr(gemma4, "LAYERS", [])
    monkeypatch.setattr(gemma4.ops, "LINEARS", {i: object() for i in range(3)})
    monkeypatch.setattr(gemma4, "NOT_TAKEN", hook.NOT_TAKEN.copy())
    gemma4.NOT_TAKEN.clear()
    assert gemma4.build(model, config) == 3
    return gemma4.LAYERS


def test_no_stack_without_our_per_layer_inputs(monkeypatch):
    """The stack hands the first layer's input to every layer: with vLLM's own
    per-layer inputs the others would read zeros."""
    layers = _build(monkeypatch, inputs=False)
    assert [type(x).__name__ for x in layers] == ["Made"] * 3
    assert gemma4.NOT_TAKEN == {"stack: per-layer inputs not ours": 1}
    layers = _build(monkeypatch)
    assert type(layers[-1]) is gemma4.Stack


def test_a_layers_copied_inputs_have_the_models_layer_count(monkeypatch):
    """With an early layer refused, a layer's copy still has every layer's place."""
    layers = _build(monkeypatch, refused=(0,))
    assert [x.index for x in layers] == [1, 2]
    assert gemma4.NOT_TAKEN == {"layer: refused": 1, "stack: a layer not taken": 1}
    one = torch.randn(4, 8)
    got = gemma4.every_layers_inputs(
        one, layers[-1].index, layers[-1].layers, alone=True
    )
    assert got.shape == (4, 3, 8)
    assert torch.equal(got[:, 2], one)


def test_a_layers_count_is_the_models(monkeypatch):
    """The layers' count is the model's, not how many decoder layers this process
    holds (fewer with pipeline stages): a copy has every layer's place."""
    layers = _build(monkeypatch, hidden_layers=5)
    assert all(x.layers == 5 for x in layers if type(x) is not gemma4.Stack)


def test_a_stacks_steps_have_their_plans_items(monkeypatch):
    """A prefill's new plan has its items (and its query tile) before the stack
    looks its sequence up, which it keys by that tile. No kernel runs."""
    from helion_mlir_cpu_utils import vllm_paged_attention as pa

    monkeypatch.setattr(hook, "_STEPS", [])
    tokens = 512
    plans = [
        pa.get_scheduler_metadata(
            1,
            8,
            heads,
            256,
            torch.tensor([tokens], dtype=torch.int32),
            torch.bfloat16,
            torch.tensor([0, tokens], dtype=torch.int32),
            True,
            window,
        )
        for heads, window in ((2, 512), (1, -1))
    ]
    assert [p.q_tile for p in plans] == [1, 1]
    slots = torch.arange(tokens)

    def layer(plan):
        names = ("block_table", "query_start_loc", "seq_lens")
        metadata = SimpleNamespace(scheduler_metadata=plan, **dict.fromkeys(names))
        kv = SimpleNamespace(block_size=128)
        return SimpleNamespace(context=lambda: (metadata, slots, kv))

    stack = gemma4.Stack([layer(plans[0]), layer(plans[1]), layer(plans[0])])
    contexts = stack._contexts(torch.arange(tokens))
    assert [step.plan for step, _ in contexts] == [plans[0], plans[1], plans[0]]
    for plan in plans:
        made = pa.get_scheduler_metadata(
            1,
            8,
            plan.num_kv_heads,
            256,
            torch.tensor([tokens], dtype=torch.int32),
            torch.bfloat16,
            torch.tensor([0, tokens], dtype=torch.int32),
            True,
            plan.window,
        )
        pa._plan_items(made, 128)
        assert made.q_tile > 1
        assert plan.q_tile == made.q_tile
        assert torch.equal(plan.work, made.work)


def test_fast_prefill_keeps_vllms_per_layer_inputs(monkeypatch):
    """YOCO's fast prefill gathers the per-layer inputs by rows, which ours (the
    token ids until the projection) can't be."""
    from vllm.model_executor.models import gemma4 as vllm_gemma4

    class Model:
        model = SimpleNamespace(self_decoder=SimpleNamespace())

    monkeypatch.setattr(vllm_gemma4, "Gemma4ForCausalLM", Model)
    monkeypatch.setattr(gemma4, "NOT_TAKEN", hook.NOT_TAKEN.copy())
    gemma4.NOT_TAKEN.clear()
    config = SimpleNamespace(cache_config=SimpleNamespace(kv_sharing_fast_prefill=True))
    assert gemma4._build_inputs(Model(), config) is False
    assert gemma4.NOT_TAKEN == {"per-layer inputs: fast prefill of shared KV": 1}


def test_a_model_of_moe_layers_takes_the_moe_layer_op(monkeypatch):
    """Layers with a mixture of experts (gemma-4-26B-A4B) go to the MoE layer
    op, with the scaled embedding; none becomes a dense layer of ours."""
    from vllm.model_executor.models import gemma4 as vllm_gemma4

    class Decoder:
        enable_moe_block = True

    found = [Decoder() for _ in range(3)]
    model = SimpleNamespace(modules=lambda: iter(found))
    seen = []
    monkeypatch.setattr(vllm_gemma4, "Gemma4DecoderLayer", Decoder)
    monkeypatch.setattr(gemma4, "LAYERS", [])
    monkeypatch.setattr(gemma4.gemma4_moe, "build", lambda f, c: seen.append(f))
    monkeypatch.setattr(gemma4, "_build_embedding", lambda m: seen.append(m))
    assert gemma4.build(model, SimpleNamespace()) == 3
    assert seen == [found, model]
    assert gemma4.LAYERS == []


def test_a_moe_layers_forward_runs_our_op_before_the_dense_checks(monkeypatch):
    """A MoE layer of ours has no per-layer input: its forward must run our MoE
    layer op, not vLLM's forward (whose experts' weights are gone) nor the
    dense layer's check (which refuses a layer without per-layer input)."""
    from vllm.model_executor.layers.fused_moe.experts import cpu_moe
    from vllm.model_executor.models import gemma4 as vllm_gemma4

    class Decoder:
        layer_idx = 0

        def forward(self, *args, **kwargs):
            return "vLLM's forward"

    experts = cpu_moe.CPUUnquantizedExperts
    monkeypatch.setattr(vllm_gemma4, "Gemma4DecoderLayer", Decoder)
    monkeypatch.setattr(gemma4, "_install_inputs", lambda lib, model: None)
    monkeypatch.setattr(
        experts, "process_weights_after_loading", experts.process_weights_after_loading
    )
    monkeypatch.setattr(gemma4.gemma4_moe, "LAYERS", [lambda positions, x: x + 1])
    lib = torch.library.Library("hmd", "FRAGMENT")
    gemma4.install(lib)
    x, positions = torch.zeros(2, 4), torch.arange(2)
    moe, dense, other = Decoder(), Decoder(), Decoder()
    moe._hmd_moe_layer = 0
    dense._hmd_layer = 0
    h, residual = Decoder.forward(moe, positions, x, None)
    assert torch.equal(h, x + 1) and residual is None
    passed = Decoder()
    passed._hmd_moe_layer = -1  # a later layer of a stack: its input passes on
    h, residual = Decoder.forward(passed, positions, x, None)
    assert h is x and residual is None
    with pytest.raises(hook.UnsupportedError, match="no per-layer input"):
        Decoder.forward(dense, positions, x, None)
    assert Decoder.forward(other, positions, x, None) == "vLLM's forward"


def _moe_module(**weights):
    """vLLM's MoE runner of a layer, its inner experts module holding
    ``weights`` (attributes) and vLLM's packed w13/w2."""
    inner = torch.nn.Module()
    inner.w13_weight = torch.nn.Parameter(torch.ones(2, 4, 4), requires_grad=False)
    inner.w2_weight = torch.nn.Parameter(torch.ones(2, 4, 2), requires_grad=False)
    for name, value in weights.items():
        setattr(inner, name, value)
    runner = torch.nn.Module()
    runner.inner = inner
    return runner, inner


@pytest.mark.parametrize("family", [False, True])
def test_the_moe_layer_takes_kept_or_packed_experts(monkeypatch, family):
    """The experts' weights come from the MoE family's packing where it took
    them (``_hmd_moe``), else from the copies kept at load (``_hmd_weights``),
    whose vLLM weights are freed once ours are packed."""
    moe = gemma4.gemma4_moe
    runner, inner = _moe_module(
        **({"_hmd_moe": 3} if family else {"_hmd_weights": (1, 2)})
    )
    assert moe.routed(runner) is inner
    assert moe.routed(_moe_module()[0]) is None
    linear = SimpleNamespace(_hmd_linear=0)
    layer = SimpleNamespace(
        experts=runner,
        self_attn=SimpleNamespace(qkv_proj=linear, o_proj=linear),
        mlp=SimpleNamespace(gate_up_proj=linear, down_proj=linear),
        router=SimpleNamespace(proj=linear),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(top_k_experts=2))
    )
    monkeypatch.setattr(moe, "_why_not", lambda m, c: None)
    monkeypatch.setattr(moe, "Gemma4MoELayer", lambda m, k: SimpleNamespace())
    monkeypatch.setattr(moe, "LAYERS", [])
    monkeypatch.setattr(moe.ops, "LINEARS", {0: object()})
    moe.build([layer], config)
    assert layer._hmd_moe_layer == 0
    assert inner._hmd_weights is None
    # The family's packing already dropped vLLM's weights; the kept copies'
    # layer frees them here.
    assert inner.w13_weight.numel() == (32 if family else 0)
    assert inner.w2_weight.numel() == (16 if family else 0)


def _moe_config(ep_size=1, eplb=False, local=2, logical=2):
    """vLLM's MoE config of 2 experts, as RoutedExperts holds it (it has no
    tp_size or ep_size of its own)."""
    return SimpleNamespace(
        num_experts=2,
        num_local_experts=local,
        num_logical_experts=logical,
        moe_parallel_config=SimpleNamespace(ep_size=ep_size, enable_eplb=eplb),
    )


def _experts_module(route=None, **attrs):
    """vLLM's experts module of a layer, routed by ``route``, with bf16 weights."""
    m = torch.nn.Module()
    m.w13_weight = torch.nn.Parameter(torch.ones(2, 8, 4, dtype=torch.bfloat16))
    m.w2_weight = torch.nn.Parameter(torch.ones(2, 4, 4, dtype=torch.bfloat16))
    m.custom_routing_function = route
    m.activation = SimpleNamespace(value="gelu_tanh")
    m.top_k = 2
    m.moe_config = _moe_config()
    for name, value in attrs.items():
        setattr(m, name, value)
    return m


def test_weights_are_kept_for_gemma4_moe_layers_only():
    """Copies of the experts' weights at load cost a model's whole experts:
    only a Gemma 4 router's experts get them."""
    from vllm.model_executor.models.gemma4 import Gemma4Router

    router = Gemma4Router.__new__(Gemma4Router)
    gemma, other = _experts_module(router.routing_function), _experts_module()
    for m in (gemma, other):
        gemma4.gemma4_moe.keep_weights(m)
    assert gemma._hmd_weights is not None
    assert getattr(other, "_hmd_weights", None) is None


def test_a_refused_moe_layer_keeps_no_copy(monkeypatch):
    moe = gemma4.gemma4_moe
    runner, inner = _moe_module(_hmd_weights=(1, 2))
    layer = SimpleNamespace(experts=runner)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(top_k_experts=2))
    )
    monkeypatch.setattr(moe, "_why_not", lambda m, c: "refused")
    monkeypatch.setattr(moe, "LAYERS", [])
    monkeypatch.setattr(moe, "NOT_TAKEN", hook.NOT_TAKEN.copy())
    moe.build([layer], config)
    assert inner._hmd_weights is None
    assert not hasattr(layer, "_hmd_moe_layer")


@pytest.mark.parametrize(
    ("attrs", "why"),
    [
        ({"activation": SimpleNamespace(value="relu2")}, "activation relu2"),
        ({"top_k": 4}, "top-k 4, not the model's 2"),
        ({"w2_bias": torch.zeros(2, 4)}, "with a bias"),
        ({"w13_bias": torch.zeros(2, 8)}, "with a bias"),
        ({"moe_config": _moe_config(ep_size=2)}, "expert parallelism or EPLB"),
        ({"moe_config": _moe_config(eplb=True)}, "expert parallelism or EPLB"),
        ({"moe_config": _moe_config(local=1)}, "expert map or redundant experts"),
        ({"moe_config": _moe_config(logical=1)}, "expert map or redundant experts"),
        ({"expert_map": torch.arange(2)}, "an expert map"),
    ],
)
def test_moe_layer_experts_we_refuse(attrs, why):
    moe = gemma4.gemma4_moe
    assert moe._why_not_experts(_experts_module(), 2) is None
    assert why in moe._why_not_experts(_experts_module(**attrs), 2)


def test_the_gemma4_check_survives_a_failing_import(monkeypatch):
    """The copy hook runs for every CPU MoE model's load: where vLLM's Gemma 4
    module can't be imported, the experts aren't Gemma 4's and the load goes
    on."""
    import builtins

    real = builtins.__import__

    def without_gemma4(name, *args, **kwargs):
        if name == "vllm.model_executor.models.gemma4":
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_gemma4)
    m = _experts_module(lambda *a: None)
    gemma4.gemma4_moe.keep_weights(m)
    assert getattr(m, "_hmd_weights", None) is None


def test_the_moe_layer_takes_the_experts_activation():
    moe = gemma4.gemma4_moe
    assert moe.activation_of(_experts_module()) == "gelu_tanh"
    assert moe.activation_of(_experts_module(activation="silu")) == "silu"


def test_moe_layers_as_one_op(monkeypatch):
    """With the stack, the MoE layers become one op: the first layer's
    forward runs it, the others pass their input on; a layer not taken keeps
    every layer's own op, counted."""
    from collections import Counter

    from hmd_vllm import gemma4_moe

    config = SimpleNamespace(
        speculative_config=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        cache_config=SimpleNamespace(kv_sharing_fast_prefill=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
    )
    monkeypatch.setattr(gemma4_moe, "LAYERS", ["a", "b"])
    monkeypatch.setattr(gemma4_moe, "NOT_TAKEN", Counter())
    monkeypatch.setattr(gemma4_moe, "Stack", lambda layers: ("stack", layers))
    monkeypatch.setattr(gemma4_moe, "_KEPT_ROWS", [0])
    found = [SimpleNamespace(_hmd_moe_layer=0), SimpleNamespace(_hmd_moe_layer=1)]
    gemma4_moe._stack(found, config)
    assert gemma4_moe.LAYERS[-1] == ("stack", ["a", "b"])
    assert [m._hmd_moe_layer for m in found] == [2, -1]
    assert gemma4_moe._KEPT_ROWS == [64]
    found = [SimpleNamespace(_hmd_moe_layer=0), SimpleNamespace()]
    gemma4_moe._stack(found, config)
    assert gemma4_moe.NOT_TAKEN == {"stack: a layer not taken": 1}
    assert found[0]._hmd_moe_layer == 0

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

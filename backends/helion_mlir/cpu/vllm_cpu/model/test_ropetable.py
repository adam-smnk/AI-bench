"""ropetable's check on vLLM's own RoPE classes, without a model. Needs vLLM:
``python -m pytest test_ropetable.py``."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")

import ropetable


@pytest.fixture(autouse=True)
def _vllm_config():
    from vllm.config import VllmConfig
    from vllm.config import set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        yield


def _llm(*modules):
    model = torch.nn.ModuleList(modules)
    worker = SimpleNamespace(get_model=lambda: model)
    executor = SimpleNamespace(driver_worker=SimpleNamespace(worker=worker))
    core = SimpleNamespace(engine_core=SimpleNamespace(model_executor=executor))
    return SimpleNamespace(llm_engine=SimpleNamespace(engine_core=core))


def _rope(cls):
    return cls(8, 8, 64, 10000.0, True, torch.float32)


def test_a_table_of_another_computation_is_not_checked(capsys):
    """Its own computation isn't the one the check repeats: no false BAD."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    class Scaled(RotaryEmbedding):
        def _compute_cos_sin_cache(self):
            return super()._compute_cos_sin_cache() * 0.5

    plain, scaled = _rope(RotaryEmbedding), _rope(Scaled)
    bad, unchecked = ropetable.check(_llm(plain, scaled))
    assert bad == {"0:RotaryEmbedding[64, 8]": 0}
    assert unchecked == ["1:Scaled[64, 8]"]
    out = capsys.readouterr().out
    assert "good" in out
    assert "not checked: ['1:Scaled[64, 8]']" in out


def test_a_wrong_table_is_bad(capsys):
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    rope = _rope(RotaryEmbedding)
    rope.cos_sin_cache[3, 0] += 1
    assert ropetable.check(_llm(rope)) == ({"0:RotaryEmbedding[64, 8]": 1}, [])
    assert "BAD" in capsys.readouterr().out


def test_only_unchecked_tables_are_not_a_pass(capsys):
    """No table checked: the unchecked ones come back to be recorded, and the
    verdict says none was checked (an empty result alone would read as good)."""
    from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding

    class Scaled(RotaryEmbedding):
        def _compute_cos_sin_cache(self):
            return super()._compute_cos_sin_cache() * 0.5

    assert ropetable.check(_llm(_rope(Scaled))) == ({}, ["0:Scaled[64, 8]"])
    assert "NONE CHECKED" in capsys.readouterr().out

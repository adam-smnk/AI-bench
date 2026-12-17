"""gsm8k.py keeps each request's output in both of the evaluation's modes, and
``--compare`` and the RoPE check refuse what they can't judge (no model)."""

import json
from types import SimpleNamespace

import gsm8k
import pytest


class _LLM:
    """vLLM's LLM as the evaluation calls it: ``chat`` runs through
    ``generate`` (as vLLM may), each request one output."""

    def generate(self, prompts, params=None):
        return [
            SimpleNamespace(
                prompt_token_ids=[0] * len(p),
                outputs=[
                    SimpleNamespace(token_ids=[1, 2], text=p, finish_reason="stop")
                ],
            )
            for p in prompts
        ]

    def chat(self, conversations, params=None, **kwargs):
        return self.generate([c[0]["content"] for c in conversations], params)


@pytest.mark.parametrize("chat", [False, True])
def test_each_request_is_kept_once_in_both_modes(chat):
    llm = _LLM()
    kept = gsm8k.keep_outputs(llm)
    prompts = ["a b", "c"]
    if chat:
        llm.chat([[{"role": "user", "content": p}] for p in prompts])
    else:
        llm.generate(prompts)
    assert [k["text"] for k in kept] == prompts
    assert kept[0] == {
        "prompt_tokens": 3,
        "ids": [1, 2],
        "text": "a b",
        "finish": "stop",
    }


def test_compare_refuses_runs_without_their_outputs(tmp_path):
    for name, outputs in (("a", [{}, {}]), ("b", [])):
        d = tmp_path / name
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"labels": [1, 2], "eval_dir": ""}))
        (d / "outputs.json").write_text(json.dumps(outputs))
    with pytest.raises(SystemExit, match="0 outputs kept for 2 questions"):
        gsm8k.compare(str(tmp_path / "a"), str(tmp_path / "b"))


def test_compare_refuses_a_run_without_outputs(tmp_path):
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        (d / "result.json").write_text(json.dumps({"labels": [1], "eval_dir": ""}))
    (tmp_path / "a" / "outputs.json").write_text(json.dumps([{}]))
    with pytest.raises(SystemExit, match="no outputs.json"):
        gsm8k.compare(str(tmp_path / "a"), str(tmp_path / "b"))


def test_the_rope_check_refuses_wrong_tables_and_none_checked():
    assert gsm8k.rope_refusal({"0:RotaryEmbedding[64, 8]": 0}, []) is None
    assert "is wrong" in gsm8k.rope_refusal({"0:RotaryEmbedding[64, 8]": 3}, [])
    # No table checked isn't a wrong table: its own refusal.
    why = gsm8k.rope_refusal({}, ["0:Scaled[64, 8]"])
    assert "no RoPE table checked" in why and "0:Scaled[64, 8]" in why

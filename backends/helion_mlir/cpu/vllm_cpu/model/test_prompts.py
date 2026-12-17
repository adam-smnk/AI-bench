"""bench.py's prompts: vLLM's random dataset gives every case's requests their
exact length, the same prompts for a seed and distinct ones per request; the
sentence prompts stay those of the earlier rows. Needs vLLM; the real
tokenizers run if they are in the Hugging Face cache:
``python -m pytest test_prompts.py``."""

from pathlib import Path

import pytest

pytest.importorskip("vllm.benchmarks.datasets")

import bench

# The decode (batch, prompt tokens) and prefill lengths of the final rows.
DECODE = [(1, 16), (16, 16), (16, 500)]
PREFILL = [100, 512, 514, 1025, 1500, 2048]


class _Tok:
    """A word-level tokenizer as vLLM's dataset calls it: id i is the word
    ``w<i>``, id 0 a special BOS added on encode."""

    vocab_size = 5000
    all_special_ids = [0]

    def num_special_tokens_to_add(self):
        return 1

    def decode(self, ids):
        return " ".join(f"w{i}" for i in ids if i != 0)

    def encode(self, text, add_special_tokens=True):
        ids = [int(w[1:]) for w in text.split()]
        return [0] + ids if add_special_tokens else ids


def _cases(tok, mode, seed):
    out = {}
    for b, p in DECODE:
        s = seed if mode == "vllm-random" else 0
        out[f"decode_b{b}_p{p}"] = (p, bench.case_prompts(tok, mode, p, b, s))
    for n in PREFILL:
        s = seed if mode == "vllm-random" else 100 + n
        out[f"prefill_l{n}"] = (n, bench.case_prompts(tok, mode, n, 1, s))
    return out


def _check(tok, mode="vllm-random"):
    cases = _cases(tok, mode, 0)
    for name, (n, ps) in cases.items():
        assert all(len(p) == n for p in ps), (name, [len(p) for p in ps])
        assert len({tuple(p) for p in ps}) == len(ps), f"{name}: requests repeat"
    assert _cases(tok, mode, 0) == cases, "not deterministic"
    return cases


def test_vllm_random_lengths_seed_distinct():
    tok = _Tok()
    cases = _check(tok)
    # every request starts with the BOS the server adds, then the dataset's ids
    assert all(p[0] == 0 and 0 not in p[1:] for _, ps in cases.values() for p in ps)
    assert _cases(tok, "vllm-random", 1) != cases, "the seed changes nothing"


def test_vllm_random_is_vllms_dataset():
    """The ids are those of vLLM's RandomDataset, encoded as a completion."""
    from vllm.benchmarks.datasets import RandomDataset

    tok = _Tok()
    reqs = RandomDataset(random_seed=3).sample(
        tokenizer=tok, num_requests=4, input_len=40, output_len=1
    )
    assert bench.vllm_random_prompts(tok, 40, 4, 3) == [
        tok.encode(r.prompt) for r in reqs
    ]


def test_sentence_prompts_unchanged():
    """--prompts sentence gives the earlier rows' prompts (prompt_ids, seeds
    0.. per decode request, 100 + L per prefill)."""

    class _Words(_Tok):
        def encode(self, text, add_special_tokens=False):
            return [len(w) for w in text.split()]

    tok = _Words()
    for b, p in DECODE:
        assert bench.case_prompts(tok, "sentence", p, b, 0) == [
            bench.prompt_ids(tok, p, s) for s in range(b)
        ]
    for n in PREFILL:
        assert bench.case_prompts(tok, "sentence", n, 1, 100 + n) == [
            bench.prompt_ids(tok, n, 100 + n)
        ]


@pytest.mark.parametrize("model", ["Qwen/Qwen3-30B-A3B", "google/gemma-4-26B-A4B-it"])
def test_vllm_random_real_tokenizer(model, monkeypatch):
    """The two MoE models' own tokenizers (from the local cache only: offline,
    skipped where the cache doesn't have them)."""
    from huggingface_hub import constants
    from huggingface_hub import try_to_load_from_cache

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)

    def cached(name):
        return isinstance(try_to_load_from_cache(model, name), str)

    if not cached("tokenizer_config.json") or not (
        cached("tokenizer.json") or cached("tokenizer.model")
    ):
        pytest.skip(f"{model}'s tokenizer isn't in the Hugging Face cache")
    from vllm.tokenizers import get_tokenizer

    _check(get_tokenizer(model))


def _runs(tmp_path, **prompts):
    """bench.py records of no cases, each with its prompts (None: a record
    from before they were recorded)."""
    import json

    for name, p in prompts.items():
        d = tmp_path / name.replace("_", "-")
        d.mkdir()
        info = {"cases": {}, "steps": {}}
        if p is not None:
            info["prompts"] = p
        (d / "bench.json").write_text(json.dumps(info))


def _table(tmp_path):
    import subprocess
    import sys

    script = Path(__file__).with_name("bench_table.py")
    args = [sys.executable, str(script), str(tmp_path), "--ours", "O-1"]
    return subprocess.run(
        [*args, "--vllm", "V-1"], capture_output=True, text=True, cwd=script.parent
    )


def test_a_table_of_other_prompts_is_refused(tmp_path):
    """Ours on vLLM's random prompts against vLLM on the sentence (a record
    without its prompts): not the same inputs, no table."""
    _runs(tmp_path, O_1={"mode": "vllm-random", "seed": 0}, V_1=None)
    run = _table(tmp_path)
    assert run.returncode != 0 and "prompts differ" in run.stderr


def test_a_record_without_prompts_ran_the_sentence(tmp_path):
    _runs(tmp_path, O_1={"mode": "sentence", "seed": None}, V_1=None)
    run = _table(tmp_path)
    assert run.returncode == 0, run.stderr

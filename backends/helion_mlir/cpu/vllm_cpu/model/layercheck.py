"""The layer family against the per-op path, bit for bit.

  layercheck.py --out DIR [--model M]        one run (HMD_VLLM_OPS picks the path)
  layercheck.py --compare DIR_A DIR_B        token ids, logprobs and KV caches

Cases: single and batched prompts, uneven lengths, a long prompt, and requests of
different output lengths over few slots, so that steps mix prompts and decode
tokens. After each case the whole KV cache of every layer is hashed.
--prompts sentence (default, as the earlier records) or vllm-random (bench.py's,
request i of a case with seed --prompt-seed + i; vLLM's dataset refuses
prompts no longer than the tokenizer's special tokens, e.g. the 1-token ones
of one_token_prompt and uneven24 with a BOS)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys

from bench import MODEL
from bench import PROMPTS
from bench import case_prompts
import ropetable

# name: prompt lengths, output tokens (cycled)
CASES = {
    "one": ([100], [16]),
    "one_token_prompt": ([1], [8]),
    "uneven4": ([7, 128, 514, 1500], [12]),
    "staggered": ([37, 411], [6, 17]),
    "long": ([2048], [4]),
    "uneven16": (
        [3, 17, 33, 64, 95, 100, 129, 200, 31, 32, 250, 300, 5, 77, 150, 260],
        [8],
    ),
    "mixed": (
        [500, 700, 900, 100, 514, 1000, 64, 31, 1500, 20, 300, 128],
        [5, 9, 14, 3, 20],
    ),
    # One prefill step, then decode steps of 24 rows and, as requests end one by one,
    # of 23 down to 16: more than a tile of 16 rows (with --max-num-seqs 24).
    "uneven24": (
        [3, 17, 33, 64, 95, 100, 129, 200, 31, 32, 250, 161]
        + [5, 77, 150, 260, 1, 48, 111, 66, 15, 96, 130, 90],
        [*range(8, 16), *[17] * 16],
    ),
}


def compare(a: str, b: str) -> int:
    x, y = (pickle.loads((Path(d) / "outputs.pkl").read_bytes()) for d in (a, b))
    tables = x.pop("rope", None), y.pop("rope", None)
    prompts = [z.pop("prompts", ("sentence", None)) for z in (x, y)]
    if prompts[0] != prompts[1]:
        print(f"prompts differ: not the same input {prompts}")
        return 1
    if tables[0] != tables[1]:
        print(f"RoPE tables differ or unknown: not the same input {tables}")
    bad = 0
    for case in x:
        out = []
        for what in ("tokens", "logprobs", "kv", "steps"):
            same = x[case][what] == y[case][what]
            bad += not same
            out.append(f"{what} {'equal' if same else 'DIFFER'}")
        print(f"{case}\t{', '.join(out)}\tsteps {x[case]['steps']}")
    print("ALL EQUAL" if not bad else f"{bad} DIFFERENCES")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--compare", nargs=2)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument(
        "--save-kv", type=int, default=0, help="layers whose cache is saved"
    )
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--prompts", choices=PROMPTS, default="sentence")
    ap.add_argument("--prompt-seed", type=int, default=0)
    a = ap.parse_args()
    if a.compare:
        sys.exit(bool(compare(*a.compare)))

    from vllm import LLM
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ropetable.warm_up()
    llm = LLM(
        model=a.model,
        seed=0,
        max_model_len=2176,
        max_num_seqs=a.max_num_seqs,
        max_num_batched_tokens=2176,
        max_logprobs=20,
        block_size=128,
        enable_chunked_prefill=False,
        enable_prefix_caching=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        kernel_config={
            "enable_jit_warmup": False,
            # (our norm, if it is on; unmodified vLLM doesn't know it)
            "ir_op_priority": {"rms_norm": ["hmd"], "fused_add_rms_norm": ["hmd"]}
            if {"all", "norm"} & set(os.environ.get("HMD_VLLM_OPS", "").split(","))
            else {},
        },
        # HMD_LLM_EXTRA: JSON of further LLM() arguments, e.g.
        # {"language_model_only": true} for a multimodal model's text part
        **json.loads(os.environ.get("HMD_LLM_EXTRA", "{}")),
    )
    rope_tables, rope_unchecked = ropetable.check(llm)
    engine = llm.llm_engine
    tok = llm.get_tokenizer()
    attention = engine.vllm_config.compilation_config.static_forward_context
    # (The context also holds layers without a cache: MoE runners.)
    caches = [m.kv_cache for m in attention.values() if hasattr(m, "kv_cache")]
    sched = engine.engine_core.engine_core.scheduler
    schedule, steps, decode_rows = sched.schedule, [], []

    def scheduled(*args, **kwargs):
        s = schedule(*args, **kwargs)
        if s.num_scheduled_tokens:
            n = sorted(s.num_scheduled_tokens.values())
            steps.append("prefill" if n[0] > 1 else "decode" if n[-1] == 1 else "mixed")
            if steps[-1] == "decode":
                decode_rows.append(len(n))
        return s

    sched.schedule = scheduled
    # torch's threaded cos() may give other last bits from process to process, and
    # vLLM makes its table with it: runs are only comparable on the same table.
    model = (
        engine.engine_core.engine_core.model_executor.driver_worker.worker.get_model()
    )
    rope = {
        hashlib.sha256(m.cos_sin_cache.float().numpy()).hexdigest()[:16]
        for m in model.modules()
        if isinstance(getattr(m, "cos_sin_cache", None), torch.Tensor)
    }
    print("RoPE tables", sorted(rope))
    seed = a.prompt_seed if a.prompts == "vllm-random" else 0
    res = {"rope": sorted(rope)}
    if a.prompts != "sentence":  # (records without the key: sentence)
        res["prompts"] = (a.prompts, seed)
    for name in a.cases.split(","):
        lens, outs = CASES[name]
        steps.clear()
        decode_rows.clear()
        prompts = [
            TokensPrompt(
                prompt_token_ids=case_prompts(tok, a.prompts, n, 1, seed + s)[0]
            )
            for s, n in enumerate(lens)
        ]
        params = [
            SamplingParams(
                temperature=0.0,
                max_tokens=outs[i % len(outs)],
                ignore_eos=True,
                logprobs=20,
            )
            for i in range(len(lens))
        ]
        done = [r.outputs[0] for r in llm.generate(prompts, params, use_tqdm=False)]
        kinds = {k: steps.count(k) for k in ("prefill", "mixed", "decode")}
        res[name] = {
            "tokens": [list(o.token_ids) for o in done],
            "logprobs": [
                [sorted((t, p.logprob) for t, p in lp.items()) for lp in o.logprobs]
                for o in done
            ],
            "kv": [
                hashlib.sha256(
                    c.view(-1).contiguous().view(dtype=_U8).numpy()
                ).hexdigest()
                for c in caches
            ],
            "steps": kinds,
            "decode_rows": sorted(set(decode_rows)),
        }
        for i in range(a.save_kv):
            torch.save(caches[i][:16].clone(), out / f"kv-{name}-{i}.pt")
        print(name, kinds, "decode rows", res[name]["decode_rows"], flush=True)
    (out / "outputs.pkl").write_bytes(pickle.dumps(res))
    layer = sys.modules.get("hmd_vllm.layer")
    info = {
        "rope_table_bad_entries": rope_tables,
        "rope_tables_not_checked": rope_unchecked,
        "layers": len(layer.LAYERS) if layer else 0,
        "refused": dict(layer.NOT_TAKEN) if layer else {},
        "blocks": {
            k: v
            for k, v in sys.modules["hmd_vllm.stats"].EVENTS.items()
            if k.startswith("layer")
        }
        if layer
        else {},
        # the plugin's events: MoE routers and experts taken or not, fallbacks
        "events": dict(sys.modules["hmd_vllm.stats"].EVENTS)
        if "hmd_vllm.stats" in sys.modules
        else {},
        "caches": [len(caches), list(caches[0].shape)],
    }
    (out / "info.json").write_text(json.dumps(info))
    print(info)


if __name__ == "__main__":
    import torch

    _U8 = torch.uint8
    main()

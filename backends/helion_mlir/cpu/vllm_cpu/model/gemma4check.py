"""Gemma 4 runs for a bit-for-bit comparison of two paths.

  gemma4check.py --out DIR --model M      one run (HMD_VLLM_OPS picks the path)
  gemma4check.py --compare DIR_A DIR_B    token ids, logprobs and K/V, exact

layercheck.py's cases for a model with sliding-window and shared-KV layers:
single and batched prompts of uneven lengths, 16, 17 and 24 sequences, steps
that mix prompts and decode tokens, long prompts and 16 prompts of 500 tokens.
Also:

- ``kv1``: one 700-token prompt and one token; the K and V of every layer with
  its own cache are saved, the request's blocks of its KV group (``kv1.pt``);
- ``window``: prompts just below, at and above the 512-token window, whose
  decodes move past the window and into new blocks;
- per attention layer: its window, cache shape, and which layer's cache it
  reads (``layers.json``);
- every RoPE table against the same table computed without threads; the steps
  our layers ran with; fallbacks by reason (``info.json``)."""

import argparse
import collections
import json
import os
from pathlib import Path
import pickle
import sys

from bench import prompt_ids
import layercheck
import ropetable

# name: prompt lengths, output tokens (cycled)
CASES = {
    "one": ([100], [16]),
    "uneven4": layercheck.CASES["uneven4"],
    "seq16": ([3 + 31 * i for i in range(16)], [20]),
    "seq24": ([3 + 7 * i for i in range(20)] + [400, 505, 250, 511], [20]),
    "decode17_32": ([5 + 13 * i for i in range(17)], [24]),
    "mixed": layercheck.CASES["mixed"],
    "prompts": ([100, 514, 1500, 512, 2048], [16]),
    "p16x500": ([500] * 16, [16]),
    "kv1": ([700], [1]),
    "window": ([505, 511, 513, 760], [20]),
}


def compare(a: Path, b: Path) -> int:
    x, y = (pickle.loads((d / "outputs.pkl").read_bytes()) for d in (a, b))
    bad = 0
    for case in x:
        if case not in y:
            print(case, "missing in B")
            bad += 1
            continue
        n = len(x[case]["tokens"])
        pairs = list(zip(x[case]["tokens"], y[case]["tokens"]))
        tokens = sum(s == t for s, t in pairs)
        logprobs = sum(s == t for s, t in zip(x[case]["logprobs"], y[case]["logprobs"]))
        first = [
            next((i for i, (u, v) in enumerate(zip(s, t)) if u != v), None)
            for s, t in pairs
        ]
        first = [i for i in first if i is not None]
        print(
            f"{case}\t{n} seqs\ttokens equal {tokens}/{n}\t"
            f"logprobs equal {logprobs}/{n}\tfirst token differences {first}"
        )
        bad += 2 * n - tokens - logprobs
    if (a / "kv1.pt").exists() and (b / "kv1.pt").exists():
        import torch

        ka, kb = torch.load(a / "kv1.pt"), torch.load(b / "kv1.pt")
        equal = sum(torch.equal(ka[name], kb[name]) for name in ka)
        print(f"kv1: {equal}/{len(ka)} layers equal")
        bad += len(ka) - equal
    print("ALL EQUAL" if not bad else f"DIFFERENT ({bad} mismatches)")
    return bad


def _layers(modules: dict, groups: list) -> dict:
    owner, rows = {}, []
    for name, m in modules.items():
        at = m.kv_cache.data_ptr()
        owner.setdefault(at, name)
        rows.append(
            {
                "layer": name,
                "window": m.impl.sliding_window,
                "D": m.impl.head_size,
                "cache": list(m.kv_cache.shape),
                "reads": owner[at],
                "vllm_target": m.kv_sharing_target_layer_name,
            }
        )
    return {
        "layers": rows,
        "groups": [
            {
                "layers": g.layer_names,
                "spec": type(g.kv_cache_spec).__name__,
                "block": g.kv_cache_spec.block_size,
                "window": getattr(g.kv_cache_spec, "sliding_window", None),
            }
            for g in groups
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--model")
    ap.add_argument("--compare", nargs=2, type=Path)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--max-num-seqs", type=int, default=24)
    a = ap.parse_args()
    if a.compare:
        sys.exit(bool(compare(*a.compare)))
    if not (a.out and a.model):
        ap.error("--out and --model, or --compare")
    ropetable.warm_up()
    import torch
    from vllm import LLM
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fams = set(os.environ.get("HMD_VLLM_OPS", "").split(","))
    norms = {"rms_norm": ["hmd"], "fused_add_rms_norm": ["hmd"]}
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
            "ir_op_priority": norms if {"all", "norm"} & fams else {},
        },
    )
    rope_tables, rope_unchecked = ropetable.check(llm)
    engine = llm.llm_engine
    core = engine.engine_core.engine_core
    tok = llm.get_tokenizer()
    modules = dict(engine.vllm_config.compilation_config.static_forward_context)
    sched = core.scheduler
    schedule, steps = sched.schedule, []
    blocks: dict[str, list[list[int]]] = {}  # per request: its blocks per KV group

    def scheduled(*args, **kwargs):
        s = schedule(*args, **kwargs)
        new = [(r.req_id, r.block_ids) for r in s.scheduled_new_reqs]
        cached = s.scheduled_cached_reqs
        for rid, ids in [*new, *zip(cached.req_ids, cached.new_block_ids)]:
            if ids is not None:
                have = blocks.setdefault(rid, [[] for _ in ids])
                for group, more in zip(have, ids):
                    group.extend(more)
        if s.num_scheduled_tokens:
            n = sorted(s.num_scheduled_tokens.values())
            steps.append("prefill" if n[0] > 1 else "decode" if n[-1] == 1 else "mixed")
        return s

    sched.schedule = scheduled
    groups = sched.kv_cache_config.kv_cache_groups
    group_of = {n: i for i, g in enumerate(groups) for n in g.layer_names}
    (out / "layers.json").write_text(json.dumps(_layers(modules, groups)))

    used = {}  # per layer of ours: its step's metadata, blocks, cache and window
    g4 = sys.modules.get("hmd_vllm.gemma4")
    if g4 is not None:
        call = g4.Gemma4Layer.__call__

        def seen_call(self, positions, h, inputs):
            meta, _, whole, _ = self._context(self._name)
            if meta is not None:
                blocks = tuple(meta.block_table[0].tolist()[:3])
                seen = (id(meta), blocks, whole.data_ptr())
                used.setdefault(self.index, []).append(
                    (*seen, meta.scheduler_metadata.window)
                )
            return call(self, positions, h, inputs)

        g4.Gemma4Layer.__call__ = seen_call

    layer = sys.modules.get("hmd_vllm.layer")
    res = {}
    for name in a.cases.split(","):
        lens, outs = CASES[name]
        steps.clear()
        blocks.clear()
        prompts = [
            TokensPrompt(prompt_token_ids=prompt_ids(tok, n, s))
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
        res[name] = {
            "tokens": [list(o.token_ids) for o in done],
            "logprobs": [
                [sorted((t, p.logprob) for t, p in lp.items()) for lp in o.logprobs]
                for o in done
            ],
            "steps": dict(collections.Counter(steps)),
        }
        if name == "kv1":
            (request,) = blocks.values()
            kv = {}
            for n, m in modules.items():
                if m.kv_sharing_target_layer_name is None:
                    ids = list(dict.fromkeys(request[group_of[n]]))
                    kv[n] = m.kv_cache[ids].clone()
            torch.save(kv, out / "kv1.pt")
        if layer is not None and layer._STEPS:
            res[name]["our steps"] = [
                (s.plan.window, s.positions.shape[0])
                for s in layer._STEPS
                if s.plan is not None
            ]
        print(name, res[name]["steps"], flush=True)
        (out / "outputs.pkl.part").write_bytes(pickle.dumps(res))
    (out / "outputs.pkl").write_bytes(pickle.dumps(res))
    info = {
        "rope_table_bad_entries": rope_tables,
        "rope_tables_not_checked": rope_unchecked,
        "layers taken": [getattr(x, "index", type(x).__name__) for x in g4.LAYERS]
        if g4
        else [],
        "refused": dict(layer.NOT_TAKEN) if layer else {},
        "our steps": {c: v.get("our steps") for c, v in res.items()},
    }
    if used:
        last = {i: v[-1] for i, v in used.items()}
        info["step, blocks, cache, window by layer"] = last
    if g4 is not None:
        info["events"] = dict(sys.modules["hmd_vllm.stats"].EVENTS)
    (out / "info.json").write_text(json.dumps(info, default=str))
    print("INFO", json.dumps(info, default=str), flush=True)


if __name__ == "__main__":
    main()

"""Per-op-family time share of a vLLM worker from its torch-profiler trace.

  share.py TRACE_DIR_OR_FILE [--json OUT]

The trace comes from gen.py --profile (vLLM's torch profiler, CPU, no stacks) of
the worker; for unmodified vLLM run with TORCHINDUCTOR_CPP_ENABLE_KERNEL_PROFILE=1 so
Inductor's C++ kernels show as named ranges, for ours with HMD_VLLM_PROFILE=1 so our
ops show as hmd_scope::<op>. Every event's inclusive time goes to the family of its
OUTERMOST classified ancestor-or-self (nothing is counted twice); the rest of a step
is "other". Steps = the worker's execute_context_* ranges (vLLM's per-step
annotation); time outside them (sampling, logprobs, output processing) is reported
as "outside_steps", per step too.

Families: linear (QKV/O/gate_up/down GEMMs), lm_head, attn (paged attention incl.
its scheduler metadata), kv_write, norm (RMSNorm, fused add+RMSNorm, incl. their
residual add), act (SiLU-and-mul), rope, embed, inductor_other (other fused Inductor
kernels), other (glue: views, Python, dispatch, the compiled-graph wrapper)."""

import argparse
import collections
import glob
import gzip
import json
import os
import re

HMD = {  # our op scopes (stats.OpScope names)
    "rms_norm": "norm",
    "fused_add_rms_norm": "norm",
    "silu_and_mul": "act",
    "rope": "rope",
    "qk_norm_rope": "rope",
    "linear": "linear",
    "lm_head": "lm_head",
    "embedding": "embed",
    "attention": "attn",
    "attn": "attn",
    "kv_cache_write": "kv_write",
    "moe_topk": "router",
    "moe_experts": "moe",
}


def inductor_family(name: str) -> str:
    """Inductor C++ kernel names list the fused ops; vLLM's graph fuses the
    embedding gather into the first add+RMSNorm kernel (counted as norm)."""
    n = name.lower()
    if "softmax" in n:  # (an MoE router's weights)
        return "router"
    if "rsqrt" in n or "mean" in n:
        return "norm"
    if "gelu" in n:
        return "act"
    if "silu" in n or "sigmoid" in n:
        return "act"
    if "index_select" in n or "cos" in n or "sin" in n:
        return "rope"
    if "embedding" in n:
        return "embed"
    return "inductor_other"


def family(name: str, in_graph: bool) -> str | None:
    if name.startswith("hmd::"):  # our torch custom ops (wrapping the scopes below)
        op = name[5:].split(".")[0]
        if op == "linear":
            return "linear" if in_graph else "lm_head"
        return HMD.get({"rope_neox": "rope"}.get(op, op), "hmd_other")
    if name.startswith("hmd_scope::"):
        return HMD.get(name.split("::", 1)[1], "hmd_other")
    if name == "_C::onednn_mm" or name in (
        "aten::mm",
        "aten::addmm",
        "aten::linear",
        "aten::matmul",
    ):
        return "linear" if in_graph else "lm_head"
    if name.startswith("vllm::unified_attention") or name.startswith(
        "_C::cpu_attention"
    ):
        return "attn"
    if name in ("_C::get_scheduler_metadata", "_C::cpu_attn_get_scheduler_metadata"):
        return "attn"
    if (
        name.startswith("vllm::unified_kv_cache_update")
        or name == "_C::cpu_attn_reshape_and_cache"
    ):
        return "kv_write"
    if "cpp_fused" in name or name.startswith("graph_") and "kernel" in name:
        return inductor_family(name)
    if name == "aten::embedding":
        return "embed"
    if name.startswith("_C::rms_norm") or name.startswith("_C::fused_add_rms_norm"):
        return "norm"
    if name.startswith("_C::silu_and_mul"):
        return "act"
    if name.startswith("_C::rotary_embedding"):
        return "rope"
    if name == "_C::cpu_fused_moe":
        return "moe"
    if name == "_C::weight_packed_linear":  # (vLLM's small dense weights)
        return "linear"
    if name == "aten::topk":
        return "router"
    return None


def load(path: str) -> list[dict]:
    if os.path.isdir(path):
        path = sorted(glob.glob(os.path.join(path, "*.pt.trace.json*")))[-1]
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        d = json.load(f)
    return [
        e
        for e in d["traceEvents"]
        if e.get("ph") == "X" and isinstance(e.get("tid"), int)
    ]


def step_kind(name: str) -> str:
    """vLLM's step range: execute_context_<prefill reqs>(<tokens>)_generation_<decode reqs>(...)."""
    m = re.match(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)", name)
    if not m:
        return "?"
    if m.group(1) == "0" and m.group(3) == "0":
        return "empty"
    return (
        "decode" if m.group(1) == "0" else ("prefill" if m.group(3) == "0" else "mixed")
    )


def share(events: list[dict], only: str = "all") -> dict:
    by_tid = collections.defaultdict(list)
    for e in events:
        by_tid[e["tid"]].append(e)
    fam = collections.Counter()
    calls = collections.Counter()
    step_us, steps, outside_us = 0.0, 0, collections.Counter()
    for evs in by_tid.values():
        evs.sort(key=lambda e: (e["ts"], -e["dur"]))
        stack = []  # (end, family-or-None, in_graph, in_step)
        skip_until = -1.0  # end of a step range filtered out (its events are skipped)
        last_kind = None
        for e in evs:
            if e["ts"] < skip_until:
                continue
            if not stack or stack[-1][0] <= e["ts"]:
                pass
            ts, end = e["ts"], e["ts"] + e["dur"]
            while stack and stack[-1][0] <= ts:
                stack.pop()
            parent_fam = next((s[1] for s in reversed(stack) if s[1]), None)
            in_graph = any(s[2] for s in stack) or e["name"].startswith(
                "## Call CompiledFxGraph"
            )
            in_step = any(s[3] for s in stack)
            name = e["name"]
            is_step = name.startswith("execute_context_")
            if is_step and not in_step:
                last_kind = step_kind(name)
                if only != "all" and last_kind != only:
                    skip_until = end
                    continue
            if not stack and not is_step and only != "all" and last_kind != only:
                continue  # sampling etc. after a step of another kind
            f = None if parent_fam else family(name, in_graph)
            if f:
                fam[f] += e["dur"]
                calls[f] += 1
                if not in_step:
                    outside_us[f] += e["dur"]
            if is_step and not in_step:
                step_us += e["dur"]
                steps += 1
            if not stack and not is_step:  # top-level work between steps
                outside_us["total"] += e["dur"]
            stack.append((end, f or parent_fam, in_graph, in_step or is_step))
    classified_in_steps = sum(v for k, v in fam.items()) - sum(
        v for k, v in outside_us.items() if k != "total"
    )
    out = {
        "steps": steps,
        "step_us_total": round(step_us, 1),
        "outside_steps_us_total": round(outside_us["total"], 1),
        "families_us_total": {k: round(v, 1) for k, v in fam.most_common()},
        "families_calls": dict(calls),
        "families_outside_steps_us": {
            k: round(v, 1) for k, v in outside_us.items() if k != "total"
        },
        "other_in_steps_us_total": round(step_us - classified_in_steps, 1),
    }
    return out


def table(s: dict) -> str:
    n = max(s["steps"], 1)
    total = s["step_us_total"] + s["outside_steps_us_total"]
    rows = [(k, v) for k, v in s["families_us_total"].items()]
    rows.append(("other (in steps)", s["other_in_steps_us_total"]))
    rest = s["outside_steps_us_total"] - sum(s["families_outside_steps_us"].values())
    rows.append(("outside steps (sampler etc.)", rest))
    lines = [
        f"steps {s['steps']}, profiled time {total / 1e3:.1f} ms, per step {total / n / 1e3:.3f} ms",
        f"{'family':<30} {'us/step':>10} {'share':>7}",
    ]
    for k, v in rows:
        lines.append(f"{k:<30} {v / n:>10.1f} {100 * v / total:>6.1f}%")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--json")
    ap.add_argument(
        "--steps", choices=("all", "decode", "prefill", "mixed"), default="all"
    )
    a = ap.parse_args()
    s = share(load(a.trace), a.steps)
    print(table(s))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(s, f, indent=1)

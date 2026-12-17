"""Per-op-family time per step, unmodified vLLM vs ours, from bench.py --mode share.

  share_compare.py BASE_SHARE_DIR OURS_SHARE_DIR [--cases decode_b1_n64,...] [--json OUT]

For each case (trace prefix in DIR/traces): decode cases use only decode steps,
prefill cases only the prefill step (share.py --steps). Prints us/step per family for
both sides, the difference, and each family's share of the step on each side.
Profiled runs: absolute times carry the profiler's overhead (compare the per-step
total with the unprofiled bench.py times); shares and differences are the point."""

import argparse
import glob
import json
import os

import share

FAMS = [
    "linear",
    "lm_head",
    "attn",
    "kv_write",
    "norm",
    "act",
    "rope",
    "embed",
    "router",
    "moe",
    "inductor_other",
    "hmd_other",
]


def per_step(d: str, case: str) -> dict:
    f = sorted(glob.glob(os.path.join(d, "traces", f"{case}_rank*.pt.trace.json.gz")))[
        -1
    ]
    kind = "decode" if case.startswith("decode") else "prefill"
    s = share.share(share.load(f), kind)
    n = max(s["steps"], 1)
    out = {k: v / n for k, v in s["families_us_total"].items()}
    out["other"] = s["other_in_steps_us_total"] / n
    out["outside"] = (
        s["outside_steps_us_total"] - sum(s["families_outside_steps_us"].values())
    ) / n
    out["_steps"] = s["steps"]
    return out


def compiles_in(d: str, case: str) -> int:
    """Compiles (plugin stats) that ended inside the profiled window of case."""
    info = json.load(open(os.path.join(d, "bench.json")))
    wins = info["windows"].get(case, [])
    comp = [
        c
        for f in glob.glob(os.path.join(d, "stats", "*.json"))
        for c in json.load(open(f)).get("compile_list", [])
    ]
    return sum(1 for c in comp for w0, w1 in wins if w0 <= c.get("at", 0) <= w1)


def gc_in(d: str, case: str) -> str:
    """Python GC pauses over 1 ms (plugin stats) inside the profiled window of case."""
    info = json.load(open(os.path.join(d, "bench.json")))
    wins = info["windows"].get(case, [])
    p = [
        g
        for f in glob.glob(os.path.join(d, "stats", "*.json"))
        for g in json.load(open(f)).get("gc_pauses", [])
        if any(w0 <= g[0] <= w1 for w0, w1 in wins)
    ]
    return (
        f"{len(p)} GC pauses, {1e3 * sum(g[2] for g in p):.1f} ms"
        if p
        else "no GC pause > 1 ms"
    )


ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("ours")
ap.add_argument(
    "--cases",
    default="decode_b1_n64,decode_b4_n64,decode_b16_n64,prefill_l128,prefill_l512,prefill_l960",
)
ap.add_argument("--json")
a = ap.parse_args()
allres = {}
for case in a.cases.split(","):
    b, o = per_step(a.base, case), per_step(a.ours, case)
    allres[case] = {"base": b, "ours": o}
    tb = sum(v for k, v in b.items() if not k.startswith("_"))
    to = sum(v for k, v in o.items() if not k.startswith("_"))
    nb, no = compiles_in(a.base, case), compiles_in(a.ours, case)
    warn = (
        f"  !! compiles inside the profiled rep: vLLM {nb}, ours {no} (times invalid)"
        if nb or no
        else ""
    )
    print(
        f"\n== {case} ({b['_steps']} / {o['_steps']} steps): us per step, profiled{warn}"
    )
    print(
        f"{'family':<16}{'vLLM':>10}{'ours':>10}{'ours-vLLM':>11}{'vLLM %':>8}{'ours %':>8}"
    )
    for k in FAMS + ["other", "outside"]:
        vb, vo = b.get(k, 0.0), o.get(k, 0.0)
        if vb == 0 and vo == 0:
            continue
        print(
            f"{k:<16}{vb:>10.1f}{vo:>10.1f}{vo - vb:>11.1f}{100 * vb / tb:>7.1f}%{100 * vo / to:>7.1f}%"
        )
    print(f"{'total':<16}{tb:>10.1f}{to:>10.1f}{to - tb:>11.1f}")
    print(
        f"   in the profiled rep: vLLM {gc_in(a.base, case)}; ours {gc_in(a.ours, case)}"
    )
if a.json:
    json.dump(allres, open(a.json, "w"), indent=1)

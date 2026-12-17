"""bench_table.py: ours vs vLLM table from bench.py runs (TSV), recomputed from the per-step records (so runs made before the
full-batch metric was in bench.py's summary give the same numbers). bench_table.py RUNDIR [--ours O-1,O-2] [--vllm V-1,V-2]
Per case and metric: ours values (one per process: median over reps of the per-rep mean), vLLM values, ours/vLLM
(ratio of the means over processes), separated (min-max ranges of the per-process values don't overlap), steps.
decode-only (full batch): decode steps with all B requests; decode-only (all): with the tail steps; mixed;
prefill (the 64-token run's pure prompt steps); old = (t(64) - t(1)) / 63; TTFT."""

import argparse
import json
import os
import re
import statistics

from hmd_vllm.opcount import table
from hmd_vllm.opcount import verdict

ap = argparse.ArgumentParser()
ap.add_argument("d")
ap.add_argument("--ours", default="O-1,O-2")
ap.add_argument("--vllm", default="V-1,V-2")
ap.add_argument("--tokens", type=int, default=64)
a = ap.parse_args()


def load(n):
    with open(os.path.join(a.d, n, "bench.json")) as fh:
        return json.load(fh)


OURS = [load(n) for n in a.ours.split(",")]
VLLM = [load(n) for n in a.vllm.split(",")]


def prompts(info):
    """A run's prompts: (mode, seed); a record without them ran the sentence."""
    p = info.get("prompts") or {}
    return p.get("mode", "sentence"), p.get("seed")


used = {prompts(info) for info in OURS + VLLM}
if len(used) != 1:
    raise SystemExit(
        f"the runs' prompts differ, not the same inputs: {sorted(used, key=str)}"
    )
cases = sorted(
    {
        m.group(1)
        for k in OURS[0]["cases"]
        for m in [re.match(r"(decode_b\d+_p\d+)_n\d+$", k)]
        if m
    },
    key=lambda c: (int(c.split("_p")[1]), int(c.split("_b")[1].split("_")[0])),
)


def metric(info, case, kind):
    b = int(case.split("_b")[1].split("_")[0])
    nn = f"{case}_n{a.tokens}"
    if kind == "old":

        def med(k):
            return statistics.median(info["cases"][k])

        return 1e3 * (med(nn) - med(f"{case}_n1")) / (a.tokens - 1), None
    per_rep, counts = [], set()
    for rep in info["steps"][nn]:
        st = rep["steps"]
        if kind == "decode_full":
            ts = [x[3] for x in st if x[0] == "decode" and x[2] == b]
        else:
            ts = [x[3] for x in st if x[0] == kind]
        counts.add(len(ts))
        if ts:
            per_rep.append(statistics.mean(ts))
    return (statistics.median(per_rep) if per_rep else None), "/".join(
        str(c) for c in sorted(counts)
    )


print(
    "case\tmetric\tours ms (per process)\tvLLM ms (per process)\tours/vLLM\tseparated\tsteps per run (ours; vLLM)"
)


def f(xs):
    return ", ".join(f"{x:.2f}" for x in xs)


def emit(case, label, o, v, so="", sv=""):
    r = statistics.mean(o) / statistics.mean(v)
    sep = "yes" if min(o) > max(v) or max(o) < min(v) else "no"
    print(
        f"{case}\t{label}\t{f(o)}\t{f(v)}\t{r:.3f}\t{sep}\t{so}; {sv}"
        if so
        else f"{case}\t{label}\t{f(o)}\t{f(v)}\t{r:.3f}\t{sep}\t"
    )


labels = {
    "decode_full": "decode-only, full batch",
    "decode": "decode-only, all",
    "mixed": "mixed",
    "prefill": "prefill (64-token run)",
    "old": "old metric",
}
for c in cases:
    for kind in ("decode_full", "decode", "mixed", "prefill", "old"):
        ro = [metric(x, c, kind) for x in OURS]
        rv = [metric(x, c, kind) for x in VLLM]
        if any(r[0] is None for r in ro + rv):
            continue
        so = ",".join(sorted({r[1] for r in ro})) if kind != "old" else ""
        sv = ",".join(sorted({r[1] for r in rv})) if kind != "old" else ""
        emit(c, labels[kind], [r[0] for r in ro], [r[0] for r in rv], so, sv)
for k in OURS[0]["cases"]:
    if k.startswith("prefill_l"):
        emit(
            k,
            "TTFT",
            [1e3 * statistics.median(x["cases"][k]) for x in OURS],
            [1e3 * statistics.median(x["cases"][k]) for x in VLLM],
        )
for label, names, infos in (("ours", a.ours, OURS), ("vLLM", a.vllm, VLLM)):
    for n, x in zip(names.split(","), infos):
        print(f"# {label} {n}: {verdict(x)}")
if OURS[0].get("op_counts"):
    print(table(OURS[0]["op_counts"]))

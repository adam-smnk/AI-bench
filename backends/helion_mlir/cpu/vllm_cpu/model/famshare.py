"""Per-family time per step from bench.py runs with HMD_VLLM_FAMTIME=1 (the symmetric
unprofiled timers, hmd_vllm/famtimer.py), unmodified vLLM against ours.

  famshare.py --vllm DIR[,DIR..] --ours DIR[,DIR..] [--tsv OUT]

Per case and step kind: decode cases give their decode-only steps with all B requests ("decode") and their
mixed steps ("mixed"); prefill cases their prefill steps. Per process: the mean over all timed reps' steps of
that kind of each family's time per step, and "other" = step time (LLMEngine.step wall) - families; the table
gives the mean over processes, ours - vLLM, and each family's share of the step."""

import argparse
import json
import os
import statistics

from hmd_vllm.opcount import verdict


def per_kind(info: dict) -> dict:
    fams = info["famtimer"]["families"]
    out = {}
    for case, reps in info["steps"].items():
        if case.endswith("_n1"):
            continue
        b = (
            int(case.split("_b")[1].split("_")[0])
            if case.startswith("decode")
            else None
        )
        for kind in ("decode", "mixed") if b else ("prefill",):
            rows = []
            for rep in reps:
                for (k, _c, g, ms), us, calls in zip(
                    rep["steps"], rep["fam_us"], rep["fam_calls"]
                ):
                    if k != kind or (kind == "decode" and g != b):
                        continue
                    rows.append((ms * 1e3, us, calls))
            if not rows:
                continue
            key = f"{case.rsplit('_n', 1)[0] if b else case} {kind}"
            n = len(rows)
            d = {f: sum(r[1][i] for r in rows) / n for i, f in enumerate(fams)}
            d["calls"] = {f: sum(r[2][i] for r in rows) / n for i, f in enumerate(fams)}
            d["step"] = sum(r[0] for r in rows) / n
            d["other"] = d["step"] - sum(d[f] for f in fams)
            d["steps"] = n
            out[key] = d
    return out


def load(dirs: str) -> tuple[list[str], list[dict]]:
    infos = [json.load(open(os.path.join(d, "bench.json"))) for d in dirs.split(",")]
    return infos[0]["famtimer"]["families"], [per_kind(i) for i in infos]


ap = argparse.ArgumentParser()
ap.add_argument("--vllm", required=True)
ap.add_argument("--ours", required=True)
ap.add_argument("--tsv")
a = ap.parse_args()
fams, VLLM = load(a.vllm)
_, OURS = load(a.ours)
lines = [
    "case\tfamily\tvLLM us/step\tours us/step\tours-vLLM\tvLLM %\tours %\tvLLM calls/step\tours calls/step"
]
for key in VLLM[0]:
    if key not in OURS[0]:
        continue

    def m(side, f):
        return statistics.mean(p[key][f] for p in side)

    sv, so = m(VLLM, "step"), m(OURS, "step")
    for f in list(fams) + ["other", "step"]:
        v, o = m(VLLM, f), m(OURS, f)
        cv = statistics.mean(p[key]["calls"][f] for p in VLLM) if f in fams else ""
        co = statistics.mean(p[key]["calls"][f] for p in OURS) if f in fams else ""
        lines.append(
            f"{key}\t{f}\t{v:.1f}\t{o:.1f}\t{o - v:+.1f}\t{100 * v / sv:.1f}\t{100 * o / so:.1f}\t"
            f"{cv if cv == '' else f'{cv:.1f}'}\t{co if co == '' else f'{co:.1f}'}"
        )
print("\n".join(lines))
for side, names in (("ours", a.ours), ("vLLM", a.vllm)):
    for d in names.split(","):
        with open(os.path.join(d, "bench.json")) as fh:
            print(f"# {side} {d}: {verdict(json.load(fh))}")
if a.tsv:
    open(a.tsv, "w").write("\n".join(lines) + "\n")

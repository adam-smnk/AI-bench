"""Per-family check against unmodified vLLM runs WITH THE SAME SCHEDULE.

  famcheck.py --refs REF... --runs RUN...

The schedule of a run = its worker's per-step scheduled tokens per request (plugin
trace, HMD_VLLM_TRACE=1; request ids reduced to their prompt index). Each RUN is
compared with every REF of the same schedule: identical token sequences, max
|dlogprob| of the sampled tokens before the first difference, and vLLM's
check_logprobs_close (tests/models/utils.py, v0.34.0)."""

import argparse
import glob
import json
import os
from pathlib import Path
import pickle
import sys

VT = os.environ["VT"]  # vLLM's source tree (v0.34.0) with its tests/
sys.path.insert(0, VT)
from tests.models.utils import check_logprobs_close  # noqa: E402


def schedule(run: str):
    files = glob.glob(os.path.join(run, "stats", "*.json"))
    for f in files:
        steps = json.load(open(f)).get("steps")
        if steps:
            return tuple(
                tuple((r.split("-")[0], n) for r, n in x[3] if r != "order")
                for x in steps
                if x[0] == "execute"
            )
    return None


def compare(r, t):
    same, worst = 0, 0.0
    for x, y in zip(r, t):
        n = min(len(x[0]), len(y[0]))
        first = next((j for j in range(n) if x[0][j] != y[0][j]), None)
        upto = n if first is None else first
        d = max(
            (
                abs(x[2][j][x[0][j]].logprob - y[2][j][y[0][j]].logprob)
                for j in range(upto)
            ),
            default=0.0,
        )
        worst = max(worst, d)
        same += first is None and len(x[0]) == len(y[0])
    try:
        check_logprobs_close(
            outputs_0_lst=r, outputs_1_lst=t, name_0="ref", name_1="test"
        )
        ok = "PASS"
    except AssertionError:
        ok = "FAIL"
    return same, worst, ok


ap = argparse.ArgumentParser()
ap.add_argument("--refs", nargs="+", required=True)
ap.add_argument("--runs", nargs="+", required=True)
a = ap.parse_args()
refs = {
    r: (schedule(r), pickle.load(open(Path(r) / "outputs.pkl", "rb"))) for r in a.refs
}
names = {s: f"S{i}" for i, s in enumerate(dict.fromkeys(v[0] for v in refs.values()))}
for r, (s, _) in refs.items():
    print(
        f"ref {Path(r).parent.name}/{Path(r).name}: schedule {names.get(s)} ({len(s) if s else '?'} steps)"
    )
for run in a.runs:
    s = schedule(run)
    out = pickle.load(open(Path(run) / "outputs.pkl", "rb"))
    label = names.setdefault(s, f"S{len(names)}")
    res = [
        (Path(r).parent.name + "/" + Path(r).name, *compare(o, out))
        for r, (rs, o) in refs.items()
        if rs == s
    ]
    txt = "; ".join(
        f"vs {n}: {same}/{len(out)} identical, max|dlp| {w:.3g}, {ok}"
        for n, same, w, ok in res
    )
    print(
        f"{Path(run).parent.name}/{Path(run).name} (schedule {label}): {txt or 'no reference with this schedule'}"
    )

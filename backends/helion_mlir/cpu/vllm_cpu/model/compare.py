"""vLLM's check_logprobs_close (tests/models/utils.py, v0.34.0) on two gen.py runs.
  compare.py REF_DIR TEST_DIR [--always]   (exit 0: close; 1: not close)
Also prints per prompt the first token index where the greedy ids differ, and the
max |logprob difference| of the sampled tokens up to there."""

import argparse
import os
from pathlib import Path
import pickle
import sys

VT = os.environ["VT"]  # vLLM's source tree (v0.34.0) with its tests/
sys.path.insert(0, VT)
from tests.models.utils import check_logprobs_close  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("ref")
ap.add_argument("test")
ap.add_argument("--always", action="store_true", help="always_check_logprobs=True")
a = ap.parse_args()
r = pickle.load(open(Path(a.ref) / "outputs.pkl", "rb"))
t = pickle.load(open(Path(a.test) / "outputs.pkl", "rb"))
same = 0
for i, (x, y) in enumerate(zip(r, t)):
    n = min(len(x[0]), len(y[0]))
    first = next((j for j in range(n) if x[0][j] != y[0][j]), None)
    upto = n if first is None else first
    d = max(
        (abs(x[2][j][x[0][j]].logprob - y[2][j][y[0][j]].logprob) for j in range(upto)),
        default=0.0,
    )
    same += first is None and len(x[0]) == len(y[0])
    print(
        f"prompt {i}: first differing token {first}, max |dlogprob| of sampled tokens before it {d:.4g}"
    )
print(f"identical token sequences: {same}/{len(r)}")
try:
    check_logprobs_close(
        outputs_0_lst=r,
        outputs_1_lst=t,
        name_0="ref",
        name_1="test",
        always_check_logprobs=a.always,
    )
except AssertionError as e:
    print("check_logprobs_close: FAIL\n", e)
    sys.exit(1)
print("check_logprobs_close: PASS" + (" (always_check_logprobs)" if a.always else ""))

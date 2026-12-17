"""Identical-sequence matrix of gen.py runs (one process, no vLLM model load).
cmp_matrix.py RUN...   prints for each pair: identical sequences / prompts, and whether the
logprobs of all sampled tokens are bit-identical; groups runs into bit-identical classes."""

from pathlib import Path
import pickle
import sys

runs = sys.argv[1:]
outs = {r: pickle.load(open(Path(r) / "outputs.pkl", "rb")) for r in runs}


def key(o):  # token ids and every logprob value, as a hashable
    return tuple(
        (
            tuple(t),
            tuple(tuple(sorted((k, v.logprob) for k, v in lp.items())) for lp in lps),
        )
        for t, _, lps in o
    )


classes = {}
for r in runs:
    classes.setdefault(key(outs[r]), []).append(Path(r).name)
print(f"{len(classes)} bit-identical class(es):")
for i, members in enumerate(classes.values()):
    print(f"  class {i}: {' '.join(members)}")
names = [Path(r).name for r in runs]
print("identical token sequences (row vs col):")
print(" " * 22 + " ".join(f"{n[-10:]:>10}" for n in names))
for a in runs:
    row = []
    for b in runs:
        same = sum(x[0] == y[0] for x, y in zip(outs[a], outs[b]))
        row.append(f"{same}/{len(outs[a])}")
    print(f"{Path(a).name[-22:]:>22}" + " ".join(f"{c:>10}" for c in row))

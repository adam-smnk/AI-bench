# vLLM CPU model runs

Runs whole models in vLLM (v0.34.0, CPU): `bench.py` times them, `gen.py`, `compare.py` and
`famcheck.py` compare logprobs, `layercheck.py` and `gemma4check.py` compare bits, and `gsm8k.py` runs
vLLM's GSM8K evaluation.

## Running

- An environment with vLLM 0.34.0 (CPU).
- `PYTHONPATH` with this directory; run the scripts from it.
- `VT`: vLLM's source tree, whose `tests/` the logprob comparisons use.

```
python bench.py --out runs/vllm --model unsloth/Meta-Llama-3.1-8B-Instruct
```

Tests: `python -m pytest test_*.py`.

For timings, every run is set up the same way:

- the engine in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`), so the model runs in the driver's
  process;
- that process pinned to one socket's cores and memory (`numactl -C ... -m ...`), its OpenMP threads one
  per core (`KMP_AFFINITY` proclist, `OMP_NUM_THREADS`, `VLLM_CPU_OMP_THREADS_BIND`);
- TCMalloc and one OpenMP runtime (LLVM's `libomp`) preloaded (`LD_PRELOAD`), for torch and vLLM's ops
  alike.

## What "unmodified vLLM" means here

vLLM's own code, plus one call that the harness makes before it creates the model: a threaded `sin()` and
`cos()` (`ropetable.warm_up`). Without it, torch's first threaded `cos()` in a process can return wrong
values, and vLLM builds its RoPE table with such a call. So our runs give vLLM a correct table, which a
vLLM process started without this harness may not have. `HMD_ROPE_WARMUP=0` turns the call off.

The cause inside torch is only inferred. So every run also checks its table (`ropetable.check`) and writes
the number of wrong entries to its JSON file. A run with wrong entries doesn't count when tokens, logprobs
or bits are compared; its timings do.

## Checks

- `layercheck.py --out DIR [--cases ...] [--max-num-seqs N]`: tokens, logprobs and KV caches of chosen
  cases; `--compare A B` compares two runs bit for bit (only on the same RoPE table).
- `gemma4check.py --out DIR --model M`: the same for Gemma 4, with cases for its sliding window and
  the K and V of every layer; `--compare A B`.
- `gsm8k.py --out DIR --eval-dir DIR --data DIR`: vLLM's own GSM8K evaluation (its prompts, stop strings,
  answer extraction and score), greedy, in one process; `--compare A B` counts the answers that differ.
- Op counts: with the op counter loaded (`hmd_vllm/opcount.py`), `bench.py` counts
  after its timed reps the calls on our kernels and every fallback to vLLM's or torch's own code, per
  family; torch ops outside ours that compute on the model's values count as fallbacks too
  (`HMD_OC_COLD=1` also counts the first, compiling run).

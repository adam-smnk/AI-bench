"""Greedy generation with logprobs through vLLM's LLM, set up as vLLM's
CPU model test does (tests/models/language/generation/test_common.py with
tests/conftest.py VllmRunner: seed 0, max_model_len 1024, block size 128 on
CPU, chunked prefill off, max_num_seqs 2, example prompts, 32 tokens, 5
logprobs), with or without our ops (HMD_VLLM_OPS, read by the hmd plugin in
every vLLM process).

  gen.py --out DIR [--model M] [--eager] [--reps N] [--max-tokens 32] [--logprobs 5]

Writes DIR/outputs.pkl (list of (token_ids, text, logprobs) per prompt, as
VllmRunner.generate_greedy_logprobs returns them, from the first rep),
DIR/info.json (settings, wall times per rep, tokens) and the plugin's per-process
stats in DIR/stats/."""

import argparse
import json
import os
from pathlib import Path
import pickle
import sys
import time

import ropetable

VT = Path(os.environ["VT"])  # vLLM's source tree (v0.34.0) with its tests/
MODEL = "unsloth/Llama-3.2-1B-Instruct"


def procinfo() -> list[dict]:
    """Descendant processes of this one (vLLM's EngineCore / workers): name,
    OpenMP env, thread count, the CPUs their threads may run on and last ran on."""
    me = os.getpid()
    parent = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                st = open(f"/proc/{d}/stat").read()
                parent[int(d)] = int(st[st.rindex(")") + 2 :].split()[1])
            except OSError:
                pass

    def desc(p):
        while p in parent and p != 1:
            if p == me:
                return True
            p = parent[p]
        return False

    out = []
    for pid in sorted(parent):
        if not desc(pid):  # this process too (in-process engine)
            continue
        try:
            env = dict(
                kv.split("=", 1)
                for kv in open(f"/proc/{pid}/environ").read().split("\0")
                if "=" in kv
            )
            comm = open(f"/proc/{pid}/comm").read().strip()
            tasks = os.listdir(f"/proc/{pid}/task")
            allowed, last = {}, {}
            for t in tasks:
                try:
                    for line in open(f"/proc/{pid}/task/{t}/status"):
                        if line.startswith("Cpus_allowed_list"):
                            a = line.split()[1]
                            allowed[a] = allowed.get(a, 0) + 1
                    st = open(f"/proc/{pid}/task/{t}/stat").read()
                    cpu = int(st[st.rindex(")") + 2 :].split()[36])
                    last[cpu] = last.get(cpu, 0) + 1
                except OSError:
                    pass
        except OSError:
            continue
        out.append(
            {
                "pid": pid,
                "comm": comm,
                "threads": len(tasks),
                "env": {
                    k: env.get(k)
                    for k in (
                        "OMP_NUM_THREADS",
                        "KMP_AFFINITY",
                        "OMP_PLACES",
                        "OMP_PROC_BIND",
                        "VLLM_CPU_OMP_THREADS_BIND",
                    )
                },
                "cpus_allowed_lists": allowed,
                "last_cpu_min_max_distinct": [min(last), max(last), len(last)]
                if last
                else None,
            }
        )
    return out


def main():
    from vllm import LLM
    from vllm import SamplingParams

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--logprobs", type=int, default=5)
    ap.add_argument("--max-num-seqs", type=int, default=2)
    ap.add_argument("--prompts", default=str(VT / "tests/prompts/example.txt"))
    ap.add_argument(
        "--profile", default="", help="torch-profile the LAST rep into this abs dir"
    )
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["HMD_VLLM_STATS"] = str(out / "stats")
    ops = os.environ.get("HMD_VLLM_OPS", "")

    prompts = [line.strip() for line in open(a.prompts) if line.strip()]
    kernel_config = {"enable_jit_warmup": False}
    fams = {f for f in ops.split(",") if f}
    if fams & {"all", "norm"}:
        kernel_config["ir_op_priority"] = {
            "rms_norm": ["hmd"],
            "fused_add_rms_norm": ["hmd"],
        }

    t0 = time.time()
    ropetable.warm_up()
    llm = LLM(
        model=a.model,
        tokenizer=a.model,
        trust_remote_code=True,
        seed=0,
        max_model_len=1024,
        dtype="auto",
        disable_log_stats=True,
        tensor_parallel_size=1,
        block_size=128,
        enable_chunked_prefill=False,
        enforce_eager=a.eager,
        max_num_seqs=a.max_num_seqs,
        enable_prompt_embeds=False,
        compilation_config={"cudagraph_capture_sizes": [1, 2]},
        kernel_config=kernel_config,
        **(
            {
                "profiler_config": {
                    "profiler": "torch",
                    "torch_profiler_dir": a.profile,
                    "torch_profiler_with_stack": False,
                    "torch_profiler_use_gzip": True,
                }
            }
            if a.profile
            else {}
        ),
    )
    rope_tables, rope_unchecked = ropetable.check(llm)
    t_load = time.time() - t0
    params = SamplingParams(
        temperature=0.0, max_tokens=a.max_tokens, logprobs=a.logprobs
    )
    walls, windows, results = [], [], None
    for rep in range(a.reps):
        prof = a.profile and rep == a.reps - 1
        if prof:
            llm.start_profile()
        t1 = time.time()
        req = llm.generate(prompts, sampling_params=params, use_tqdm=False)
        walls.append(time.time() - t1)
        if prof:
            llm.stop_profile()
        windows.append((round(t1, 3), round(time.time(), 3)))
        res = []
        for r in req:
            s = r.outputs[0]
            res.append((list(s.token_ids), s.text, s.logprobs))
        if results is None:
            results = res
            ntok = sum(len(x[0]) for x in res)
            nprompt = sum(len(r.prompt_token_ids) for r in req)
            procs = procinfo()
        elif [x[0] for x in res] != [x[0] for x in results]:
            print(f"rep {rep}: token ids differ from rep 0", file=sys.stderr)

    with open(out / "outputs.pkl", "wb") as f:
        pickle.dump(results, f)
    info = {
        "rope_table_bad_entries": rope_tables,
        "rope_tables_not_checked": rope_unchecked,
        "model": a.model,
        "ops": ops,
        "eager": a.eager,
        "omp": os.environ.get("LD_PRELOAD", ""),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "load_seconds": round(t_load, 2),
        "generate_seconds": [round(w, 3) for w in walls],
        "generated_tokens": ntok,
        "prompt_tokens": nprompt,
        "rep_windows": windows,
        "profiled_rep": a.reps - 1 if a.profile else None,
        "tokens_per_second": [round(ntok / w, 2) for w in walls],
        "procs": procs,
        "texts": [x[1] for x in results],
    }
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(
        json.dumps(
            {k: v for k, v in info.items() if k not in ("texts", "procs")}, indent=1
        )
    )
    for p in procs:
        print(
            "proc",
            p["pid"],
            p["comm"],
            "threads",
            p["threads"],
            p["env"]["OMP_NUM_THREADS"],
            "allowed",
            p["cpus_allowed_lists"],
            "last cpu",
            p["last_cpu_min_max_distinct"],
        )


if __name__ == "__main__":
    main()

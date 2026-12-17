"""hmd_vllm.arena_cache, each case in its own process (the allocator is the process's).
No kernels and no vLLM: pytest test_arena_cache.py"""

from pathlib import Path
import subprocess
import sys

import pytest

HERE = str(Path(__file__).resolve().parent)
CHUNK, ARENA = 16 * 1024, 1024 * 1024
HEAD = f"""
import gc, sys, threading
sys.path.insert(0, {HERE!r})
from hmd_vllm import arena_cache
m = arena_cache.module()
CHUNK, ARENA = {CHUNK}, {ARENA}

def mapped(address):
    for line in open("/proc/self/maps"):
        a, b = (int(x, 16) for x in line.split()[0].split("-"))
        if a <= address < b:
            return True
    return False

def munmaps_at(depth, calls=200):
    # Page faults of calls at one Python call depth.
    import resource
    def leaf(a, b, c, d, e, f, g, h):
        return a
    def down(n):
        if n:
            return down(n - 1)
        f0 = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        for _ in range(calls):
            leaf(1, 2, 3, 4, 5, 6, 7, 8)
        return resource.getrusage(resource.RUSAGE_SELF).ru_minflt - f0
    return down(depth)
"""


def run(body: str, **env) -> str:
    import os

    r = subprocess.run(
        [sys.executable, "-c", HEAD + body],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **env},
    )
    assert r.returncode == 0, r.stderr
    assert r.stderr == ""
    return r.stdout


@pytest.mark.parametrize("size", [CHUNK, ARENA])
def test_freed_blocks_are_reused(size):
    run(f"""
m.install()
a = m._alloc({size})
before = m.stats()["reused"]
m._free(a, {size})
assert m.stats()["held"][{size}] >= 1
assert m._alloc({size}) == a  # the last one freed, still mapped
assert m.stats()["reused"] > before
assert mapped(a)
m._free(a, {size})
""")


@pytest.mark.parametrize("size", [CHUNK, ARENA])
def test_a_few_blocks_are_kept(size):
    run(f"""
m.install()
blocks = [m._alloc({size}) for _ in range(12)]
assert len(set(blocks)) == 12
for b in blocks:
    m._free(b, {size})
assert m.stats()["held"][{size}] == 4
""")


def test_large_blocks_are_not_kept():
    run("""
m.install()
a = m._alloc(8 * ARENA)
m._free(a, 8 * ARENA)
assert 8 * ARENA not in m.stats()["held"]
""")


@pytest.mark.parametrize("size", [CHUNK, ARENA])
def test_blocks_cross_the_switch_both_ways(size):
    run(f"""
old = [m._alloc({size}) for _ in range(6)]  # CPython's own allocator
m.install()
new = [m._alloc({size}) for _ in range(6)]
for b in old:
    m._free(b, {size})
assert m.uninstall()
assert m.stats()["held"] == {{}} and not m.stats()["installed"]
for b in new:
    m._free(b, {size})
m.install()  # and again
m._free(m._alloc({size}), {size})
assert m.stats()["held"][{size}] >= 1
""")


def test_objects_and_frames_across_the_switch():
    run("""
objects = [[i, str(i), (i,)] for i in range(200000)]  # arenas from before
m.install()
more = [[i, str(i), (i,)] for i in range(200000)]
del objects
gc.collect()
assert all(x == [i, str(i), (i,)] for i, x in enumerate(more))
del more
gc.collect()
def deep(n):
    return n and deep(n - 1) + 1
sys.setrecursionlimit(20000)
assert deep(15000) == deep(15000) == 15000
assert m.stats()["reused"] and max(m.stats()["held"].values()) <= 4
""")


def test_calls_across_a_chunk_boundary_stop_faulting():
    out = run("""
depths = range(1, 400)
base = [munmaps_at(d) for d in depths]
m.install()
for d in depths:
    munmaps_at(d)
now = [munmaps_at(d) for d in depths]
print(max(base), sum(b >= 200 for b in base), max(now))
""")
    worst, depths, now = map(int, out.split())
    assert worst >= 200 and depths >= 1, "no depth on a chunk boundary: check the test"
    assert now < 20


def test_threads():
    run("""
m.install()
def deep(n):
    return n and deep(n - 1) + 1
errors = []
def work():
    try:
        for _ in range(30):
            assert deep(600) == 600
            x = [[i] for i in range(20000)]
            assert x[-1] == [19999]
    except BaseException as e:
        errors.append(e)
for _ in range(5):  # threads end too: their chunks are freed with their states
    ts = [threading.Thread(target=work) for _ in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
assert not errors, errors
assert max(m.stats()["held"].values()) <= 4
""")


@pytest.mark.parametrize("thread", [False, True])
def test_interpreter_exit(thread):
    run(f"""
m.install()
keep = [[i] for i in range(300000)]
class Late:
    def __del__(self):
        [[i] for i in range(1000)]
late = Late()
late.me = late
if {thread}:
    import time
    threading.Thread(target=time.sleep, args=(60,), daemon=True).start()
""")


def test_fork():
    run("""
import os
m.install()
x = [[i] for i in range(100000)]
pid = os.fork()
if pid == 0:
    del x
    y = [[i] for i in range(100000)]
    os._exit(0 if y[-1] == [99999] else 1)
assert os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) == 0
""")


def test_install_reports_a_missing_compiler(tmp_path):
    out = run(
        "arena_cache._MODULE.clear()\n"
        f"import os; os.environ['HMD_VLLM_NATIVE_CACHE'] = {str(tmp_path)!r}\n"
        "os.environ['PATH'] = ''; os.environ.pop('CC', None)\n"
        "print(arena_cache.install())"
    )
    assert out.startswith("unavailable: no C compiler")


def test_switch(monkeypatch):
    sys.path.insert(0, HERE)
    from hmd_vllm import arena_cache

    monkeypatch.delenv("HMD_VLLM_ARENA_CACHE", raising=False)
    assert not arena_cache.enabled()
    monkeypatch.setenv("HMD_VLLM_ARENA_CACHE", "1")
    assert arena_cache.enabled()

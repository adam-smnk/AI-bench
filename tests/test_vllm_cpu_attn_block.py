"""Tests for ``FusedAttention``, Llama's attention block (qkv, RoPE, the KV cache
write, paged attention and o) as one kernel: bit for bit against the separate
kernels, the output and the whole KV cache, and against f64. The tests that compile
kernels run only with ``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import functools
import itertools
import os
import sys
import unittest.mock

import pytest
import torch
from vllm_cpu_checks import assert_native
from vllm_cpu_checks import assert_parallel
from vllm_cpu_checks import in_threads
from vllm_cpu_checks import kernel_test

# A test may compile the block and all separate kernels of several row counts.
pytestmark = pytest.mark.timeout(600)

BLOCKS = 48
POSITIONS = 2048
# (query heads, KV heads, head dim, K, N, block size): heads wider than a KV
# block, narrower with few columns, narrower as Llama-3.2-1B's, Llama-3.1-8B's.
# And one KV head.
SMALL, LARGE_BLOCKS, NARROW_HEADS, LLAMA, ONE_KV_HEAD = (
    (8, 2, 64, 256, 256, 32),
    (8, 4, 32, 128, 224, 64),
    (8, 2, 64, 256, 256, 128),
    (32, 8, 128, 4096, 4096, 128),
    (4, 1, 64, 128, 128, 32),
)
# CellGemma's layers with a sliding window and without.
SLIDING, GLOBAL = (8, 2, 256, 2560, 2560, 256), (8, 2, 512, 2560, 2560, 128)
# Requests (query tokens, KV length): decodes, prompts, both; slots and rows
# that start or end inside a group of 16 or a block. The longest decode has its KV
# blocks split over threads.
DECODES = [(1, 5), (1, 64), (1, 65), (1, 290)]
MIXED = [(40, 170), (1, 33), (17, 17), (1, 1), (1, 160)]
STEPS = {
    SMALL: [
        [(1, 1)],
        [(1, 90)],
        DECODES,
        [(1, 40 + i) for i in range(17)],
        [(7, 7)],
        MIXED,
        [(1057, 1060)],
    ],
    LARGE_BLOCKS: [DECODES, MIXED],
    NARROW_HEADS: [DECODES, MIXED],
    ONE_KV_HEAD: [DECODES],
}
# A step for each of the four row tilings.
SERVED = [
    [(1, 540), (1, 3), (1, 129)],
    [(1, 100 + i) for i in range(20)],
    [(514, 514)],
    [(512, 512), (1, 540), (1, 77), (1, 3)],
    [(1030, 1040), (1, 540)],
]


@functools.cache
def _norms(shape):
    """Weights of a q and a k norm (Qwen3), far from 1 and from each other."""
    g = torch.Generator().manual_seed(2)
    return tuple((torch.rand(shape[2], generator=g) * 4 + 0.5).bfloat16() for _ in "qk")


@functools.cache
def _cos_sin(d):
    """One RoPE table per head dim, from one thread: torch's threaded ``cos()`` may
    give other values on a process's first call, so two tables may differ."""
    angles = torch.arange(POSITIONS)[:, None] * 100.0 ** -(
        torch.arange(d // 2) / (d // 2)
    )
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return torch.cat([angles.cos(), angles.sin()], -1).to(torch.bfloat16)
    finally:
        torch.set_num_threads(threads)


@functools.cache
def _weights(shape, norm=False, norm_v=False):
    from helion_mlir_cpu_utils.vllm_attn_block import FusedAttention

    hq, hk, d, k, n, _ = shape
    torch.manual_seed(0)
    qkv = (torch.randn((hq + 2 * hk) * d, k) * k**-0.5).to(torch.bfloat16)
    o = (torch.randn(n, hq * d) * (hq * d) ** -0.5).to(torch.bfloat16)
    norms = _norms(shape) if norm else ()
    with _served_threads(shape):
        block = FusedAttention(qkv, o, hq, hk, d, *norms, norm_v=norm_v)
    if shape == SMALL:
        # Its threads share both products' rows from 1024 rows, whatever the
        # panels and caches say, so a step tests those tiles.
        block._shared_from = (1024, 1024)
    return qkv, o, _cos_sin(d), block


@functools.cache
def _shared_weights(shape):
    """A layer that reads another's keys and values: its q projection (and unused
    columns for k and v), which isn't that layer's, and its block."""
    from helion_mlir_cpu_utils.vllm_attn_block import FusedAttention

    hq, hk, d, *_ = shape
    qkv, o, _, _ = _weights(shape)
    qkv = qkv.flip(1)
    q_norm = _norms(shape)[0].flip(0)
    with _served_threads(shape):
        block = FusedAttention(qkv[: hq * d], o, hq, hk, d, q_norm, stores_kv=False)
    return qkv, q_norm, block


def _served_threads(shape):
    """Served models' blocks get the panels and row tiles of the served 64
    threads, whatever the test's."""
    served = shape in (LLAMA, SLIDING, GLOBAL)
    return unittest.mock.patch.dict(
        os.environ, {"OMP_NUM_THREADS": "64"} if served else {}
    )


@functools.cache
def _linears(shape):
    from helion_mlir_cpu_utils import PrepackedLinear

    qkv, o, _, _ = _weights(shape)
    return PrepackedLinear(qkv), PrepackedLinear(o)


def _cache(shape):
    """vLLM's cache of one layer, with old values, and its K and V."""
    _, hk, d, _, _, bs = shape
    g = torch.Generator().manual_seed(1)
    whole = torch.randn(BLOCKS, hk, 2 * bs, d, generator=g).to(torch.bfloat16)
    return whole, *whole.chunk(2, dim=2)


class _Step:
    def __init__(self, shape, requests, seed=0, skip=()):
        _, _, _, k, _, bs = shape
        g = torch.Generator().manual_seed(seed)
        self.requests = requests
        self.x = torch.randn(sum(r[0] for r in requests), k, generator=g).to(
            torch.bfloat16
        )
        most = max(-(-kvl // bs) for _, kvl in requests)
        order = torch.randperm(BLOCKS, generator=g)[: len(requests) * most]
        self.table = order.view(len(requests), most).int()
        spans = [torch.arange(kvl - ql, kvl) for ql, kvl in requests]
        self.positions = torch.cat(spans)
        self.slots = torch.cat(
            [
                self.table[r].long()[span // bs] * bs + span % bs
                for r, span in enumerate(spans)
            ]
        )
        for row in skip:
            self.slots[row] = -1
        self.starts = torch.tensor([0] + [r[0] for r in requests]).cumsum(
            0, dtype=torch.int32
        )
        self.lengths = torch.tensor([r[1] for r in requests], dtype=torch.int32)

    def plan(self, shape, window=-1):
        from helion_mlir_cpu_utils.vllm_paged_attention import get_scheduler_metadata

        hq, hk, d, _, _, bs = shape
        return get_scheduler_metadata(
            len(self.requests),
            hq,
            hk,
            d,
            self.lengths,
            torch.bfloat16,
            self.starts,
            True,
            window,
            "amx",
            block_size=bs,
        )


def _fused(shape, step, key_cache, value_cache, block=None, **other):
    """The step through ``block`` (default: the shape's), with ``other`` arguments."""
    from helion_mlir_cpu_utils.vllm_attn_block import cache_rows

    cache, k_row, v_row = cache_rows(key_cache, value_cache)
    args = {
        "x": step.x,
        "positions": step.positions,
        "cos_sin": _weights(shape)[2],
        "slots": step.slots,
        "cache": cache,
        "block": shape[5],
        "k_row": k_row,
        "v_row": v_row,
        "block_table": step.table,
        "query_start_loc": step.starts,
        "seq_lens": step.lengths,
        "plan": other.pop("plan", None) or step.plan(shape),
        "scale": shape[2] ** -0.5,
    }
    return (block or _weights(shape)[3])(**{**args, **other})


def _normed(v, heads, d):
    """v's norm without a weight: that of q with ones, rotated by nothing."""
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    ones = torch.ones(d, dtype=v.dtype)
    still = (torch.arange(d) < d // 2).to(v.dtype)[None]
    at = torch.zeros(v.shape[0], dtype=torch.int64)
    three = torch.cat([v] * 3, 1)
    return qk_norm_rope(three, at, still, heads, heads, d, ones, ones)[0]


def _separate(
    shape, step, key_cache, value_cache, norm=False, norm_v=False, window=-1, shared=()
):
    """``shared``: the linear and the q norm of a layer that stores nothing."""
    from helion_mlir_cpu_utils import vllm_paged_attention as pa
    from helion_mlir_cpu_utils.vllm_rope import qk_norm_rope

    hq, hk, d, _, _, _ = shape
    rows = step.x.shape[0]
    qkv, o = _linears(shape)
    norms = _norms(shape) if norm else ()
    if shared:
        qkv, norms = shared[0], (shared[1],) * 2
    y = qkv(step.x)
    q, k = qk_norm_rope(y, step.positions, _weights(shape)[2], hq, hk, d, *norms)
    v = y[:, (hq + hk) * d :]
    v = (_normed(v, hk, d) if norm_v else v).reshape(rows, hk, d)
    if not shared:
        pa.reshape_and_cache(
            k.view(rows, hk, d), v, key_cache, value_cache, step.slots, "amx"
        )
    out = torch.empty(rows, hq, d, dtype=torch.bfloat16)
    pa.attention_with_kv_cache(
        q.view(rows, hq, d),
        key_cache,
        value_cache,
        out,
        step.starts,
        step.lengths,
        d**-0.5,
        True,
        None,
        window,
        step.table,
        0.0,
        step.plan(shape, window),
        None,
    )
    return o(out.view(rows, hq * d))


def _bf16(z):
    return z.to(torch.bfloat16).double()


def _f64(
    shape,
    step,
    whole,
    norm=False,
    norm_v=False,
    window=1 << 30,
    stored=lambda z: z,
):
    """The block in f64; ``whole`` is the cache before the step. ``stored`` is
    applied to every value that a bf16 block stores or multiplies by: with
    :func:`_bf16` this is the best such a block can do."""
    hq, hk, d, _, _, bs = shape
    qkv, o, cos_sin, _ = _weights(shape)
    kc, vc = whole.double().chunk(2, dim=2)
    kc = kc.reshape(BLOCKS, hk, d // 2, bs, 2).permute(0, 1, 3, 2, 4).flatten(3)
    vc = vc.reshape(BLOCKS, hk, bs // 2, d, 2).permute(0, 1, 2, 4, 3).flatten(2, 3)
    y = stored(step.x.double() @ qkv.double().T)
    q, k, v = y.split([hq * d, hk * d, hk * d], -1)
    cos, sin = cos_sin.double()[step.positions][:, None].chunk(2, -1)

    def rotate(z):
        a, b = z.unflatten(-1, (-1, d)).chunk(2, -1)
        return torch.cat([a * cos - b * sin, b * cos + a * sin], -1)

    if norm:
        q, k = (
            (z * (z.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * w).flatten(1)
            for z, w in zip(
                (q.unflatten(-1, (hq, d)), k.unflatten(-1, (hk, d))), _norms(shape)
            )
        )
    q, k, v = stored(rotate(q)), stored(rotate(k)), v.unflatten(-1, (hk, d))
    if norm_v:
        v = stored(v * (v.square().mean(-1, keepdim=True) + 1e-6).rsqrt())
    outs, at = [], 0
    for r, (ql, kvl) in enumerate(step.requests):
        blocks = step.table[r, : -(-kvl // bs)].long()
        kk = kc[blocks].transpose(0, 1).flatten(1, 2)[:, :kvl].clone()
        vv = vc[blocks].transpose(0, 1).flatten(1, 2)[:, :kvl].clone()
        kk[:, kvl - ql :] = k[at : at + ql].transpose(0, 1)
        vv[:, kvl - ql :] = v[at : at + ql].transpose(0, 1)
        kk, vv = (z.repeat_interleave(hq // hk, 0) for z in (kk, vv))
        s = q[at : at + ql].transpose(0, 1) @ kk.transpose(1, 2) * d**-0.5
        ahead = torch.arange(kvl)[None] - torch.arange(kvl - ql, kvl)[:, None]
        s = s.masked_fill((ahead > 0) | (ahead <= -window), -torch.inf)
        weights = (s - s.amax(-1, keepdim=True)).exp()
        mean = stored(weights) @ vv / weights.sum(-1, keepdim=True)
        outs.append(stored(mean).transpose(0, 1).flatten(1))
        at += ql
    return stored(torch.cat(outs) @ o.double().T)


def _error(got, ref):
    return float((got.double() - ref).abs().max() / ref.abs().max())


def _rms_error(got, ref):
    return float((got.double() - ref).square().mean().sqrt())


@kernel_test
@pytest.mark.parametrize("shape", STEPS, ids=str)
def test_bits_of_the_separate_kernels_and_f64(shape):
    """Every step twice (the second takes the prepared call): output and whole cache
    bit for bit the separate kernels', near f64. One test per shape: the steps share
    the compiled forms."""
    for requests, seed in itertools.product(STEPS[shape], (0, 1)):
        step = _Step(shape, requests, seed)
        old, *_ = _cache(shape)
        fused, *views = _cache(shape)
        separate, *others = _cache(shape)
        out = _fused(shape, step, *views)
        assert torch.equal(out, _separate(shape, step, *others)), (requests, seed)
        assert torch.equal(fused, separate), (requests, seed)
        assert _error(out, _f64(shape, step, old)) < 2e-2, (requests, seed)


@kernel_test
@pytest.mark.parametrize(
    "shape,requests",
    [
        *((SMALL, r) for r in (DECODES, MIXED, [(1057, 1060)])),
        *(
            (shape, r)
            for shape in (LARGE_BLOCKS, NARROW_HEADS)
            for r in (DECODES, MIXED)
        ),
        *((LLAMA, r) for r in SERVED),
    ],
    ids=str,
)
def test_q_and_k_norm(shape, requests):
    """With Qwen3's per-head norm of q and k (Qwen3-8B's block has Llama-3.1-8B's
    sizes): bit for bit the separate kernels', as near f64 as rounding to bf16 allows
    (these weights make it a harder case than without the norm, so no fixed bound),
    and not the block without it."""
    for seed in (0, 1):
        step = _Step(shape, requests, seed)
        old, *_ = _cache(shape)
        fused, *views = _cache(shape)
        separate, *others = _cache(shape)
        plain, *rest = _cache(shape)
        block = _weights(shape, True)[3]
        out = _fused(shape, step, *views, block)
        assert torch.equal(out, _separate(shape, step, *others, norm=True))
        assert torch.equal(fused, separate)
        ref = _f64(shape, step, old, norm=True)
        rounded = _f64(shape, step, old, norm=True, stored=_bf16)
        assert _rms_error(out, ref) <= 1.05 * _rms_error(rounded, ref)
        assert _error(_fused(shape, step, *rest), ref) > 5e-2
        assert not torch.equal(plain, fused)
    assert all(entry.native for entry in _weights(shape, True)[3]._entries.values())


@kernel_test
@pytest.mark.parametrize(
    "shape,window,requests",
    [
        *((SMALL, window, r) for window in (-1, 64, 40) for r in (DECODES, MIXED)),
        (LARGE_BLOCKS, 64, MIXED),
        (NARROW_HEADS, 100, MIXED),
        # Below, at and past the window; first blocks read in part.
        (SLIDING, 512, [(1, 3), (1, 512), (1, 513), (1, 1100)]),
        (SLIDING, 512, [(100, 100), (1, 700)]),
        # The step's tokens open a new block, and cross into one.
        (SLIDING, 512, [(1, 257), (1, 769), (20, 265), (300, 800)]),
        (SLIDING, 512, [(514, 514)]),
        (SLIDING, 512, [(1500, 1500)]),
        (GLOBAL, -1, [(1, 3), (1, 512), (1, 1100)]),
        (GLOBAL, -1, [(514, 514), (1, 130)]),
        (GLOBAL, -1, [(1, 129), (20, 137), (200, 400)]),
        # 17 to 32 rows: as tall a tile as a cache line of the KV store is long.
        (SLIDING, 512, [(1, 241 + i) for i in range(17)]),
        (GLOBAL, -1, [(1, 113 + i) for i in range(17)]),
        (SLIDING, 512, [(25, 600)]),
        # Rows that two threads share in pairs of panels, and more rows than the
        # served steps' limit.
        (GLOBAL, -1, [(1600, 1600)]),
        (GLOBAL, -1, [(1100, 1100), (1100, 1100), (101, 101)]),
    ],
    ids=str,
)
def test_norm_of_v_window_and_a_layer_without_kv(shape, window, requests):
    """CellGemma's layers: one with a norm of q, k and v (v's without a weight), then
    one that projects only q and reads what the first stored in the same step. Both
    bit for bit the separate kernels', the first also as near f64 as rounding to bf16
    allows; the second leaves the cache alone."""
    from helion_mlir_cpu_utils import PrepackedLinear

    block = _weights(shape, True, True)[3]
    weight, q_norm, reader = _shared_weights(shape)
    other = PrepackedLinear(weight), q_norm
    for seed in (0, 1):
        step = _Step(shape, requests, seed)
        old, *_ = _cache(shape)
        fused, *views = _cache(shape)
        separate, *others = _cache(shape)
        plan = step.plan(shape, window)
        out = _fused(shape, step, *views, block, plan=plan)
        options = {"norm": True, "norm_v": True, "window": window}
        assert torch.equal(out, _separate(shape, step, *others, **options))
        assert torch.equal(fused, separate)
        if window < 0:
            options.pop("window")
        ref = _f64(shape, step, old, **options)
        rounded = _f64(shape, step, old, **options, stored=_bf16)
        assert _rms_error(out, ref) <= 1.05 * _rms_error(rounded, ref)
        read = _fused(shape, step, *views, reader, plan=plan, slots=None)
        alone = _separate(shape, step, *others, window=window, shared=other)
        assert torch.equal(read, alone)
        assert torch.equal(fused, separate)
        assert not torch.equal(read, out)
    for each in (block, reader):
        assert all(entry.native for entry in each._entries.values())


@kernel_test
@pytest.mark.parametrize("shape", [SLIDING, GLOBAL], ids=str)
def test_cellgemma_calls_run_natively(shape):
    """Both of CellGemma's layers' blocks, called as in the model (the second
    without slots), at decode and prompt sizes."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    block, reader = _weights(shape, True, True)[3], _shared_weights(shape)[2]
    window = 512 if shape == SLIDING else -1
    requests = [[(1, 300)], [(1, 3), (1, 700), (1, 129)], [(25, 600)], [(514, 514)]]
    steps = [_Step(shape, r) for r in requests]

    def work():
        for step in steps:
            plan = step.plan(shape, window)
            _, *views = _cache(shape)
            _fused(shape, step, *views, block, plan=plan)
            _fused(shape, step, *views, reader, plan=plan, slots=None)

    assert_native(ab._PREPARED, work, 2 * len(steps))


def _bound(form, step, plan, shape, cache):
    """``form``'s args with the step's tensors in place of their names."""
    from helion_mlir_cpu_utils.vllm_attn_block import _step_arrays

    named = {
        "x": step.x,
        "positions": step.positions,
        "cos_sin": _weights(shape)[2],
        "slots": step.slots,
        "cache": cache,
        "block_table": step.table,
        **{f"step {i}": a for i, a in enumerate(_step_arrays(plan, shape[5]))},
        "query_start_loc": step.starts,
        "seq_lens": step.lengths,
    }
    return [named[a] if isinstance(a, str) else a for a in form.args]


@kernel_test
@pytest.mark.parametrize("shape", [SLIDING, GLOBAL], ids=str)
def test_bound_calls_give_the_bits_of_checked_ones(shape):
    """CellGemma's blocks, one storing keys and values and one reading them, called
    through their forms with the step's tensors bound: natively, the bits of
    ``__call__``, outputs and cache; a refused call (x not dense) falls back to the
    same bits with the same arguments (steps of more than one row). The bound call
    checks the tensors' types, sizes and strides only; the plan's sizes and
    ``q_tile``, positions within ``cos_sin`` and slots within the cache are the
    caller's checks, once per step."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab
    from helion_mlir_cpu_utils.vllm_prepared import REFUSED

    block, reader = _weights(shape, True, True)[3], _shared_weights(shape)[2]
    window, scale = (512 if shape == SLIDING else -1), shape[2] ** -0.5
    for requests in (
        [(1, 300)],
        [(1, 3 + 20 * i) for i in range(16)],
        [(40, 170), (1, 33), (17, 17), (1, 1), (1, 160)],
        [(25, 600)],
        [(514, 514)],
    ):
        step = _Step(shape, requests)
        plan = step.plan(shape, window)
        checked, *views = _cache(shape)
        out = [
            _fused(shape, step, *views, block, plan=plan),
            _fused(shape, step, *views, reader, plan=plan, slots=None),
        ]
        bound, *others = _cache(shape)
        cache, k_row, v_row = ab.cache_rows(*others)
        m = step.x.shape[0]
        for b, ref in zip((block, reader), out):
            form = b.form(
                m, _weights(shape)[2], cache, shape[5], k_row, v_row, plan.q_tile, scale
            )
            args = _bound(form, step, plan, shape, cache)
            got = []
            assert_native(ab._PREPARED, lambda: got.append(form.call(*args)), 1)
            assert torch.equal(got[0], ref), requests
            assert torch.equal(bound, checked), requests
            if m > 1:  # (a row's stride doesn't matter for one row)
                args[0] = torch.cat([step.x, step.x], 1)[:, : shape[3]]
                assert form.call(*args) is REFUSED
                assert torch.equal(form.fallback(*args), ref), requests
                assert torch.equal(bound, checked), requests


@kernel_test
def test_bits_at_the_served_sizes():
    """Llama-3.1-8B's block: queries, attention, output and the whole cache bit for
    bit the separate kernels'."""
    for requests in SERVED:
        step = _Step(LLAMA, requests)
        fused, *views = _cache(LLAMA)
        separate, *others = _cache(LLAMA)
        out = _fused(LLAMA, step, *views)
        assert torch.equal(out, _separate(LLAMA, step, *others)), requests
        assert torch.equal(fused, separate), requests
    assert all(entry.native for entry in _weights(LLAMA)[3]._entries.values())


@kernel_test
def test_served_steps_without_a_norm_run_natively():
    """Llama-3.1-8B's block, which has no norm, at served steps of 3, 20, 514 and
    1031 rows: every call runs natively. (A norm's sizes fixed only where it is
    given once took every call of a block without one off the native path.)"""
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    steps = [_Step(LLAMA, SERVED[i]) for i in (0, 1, 2, 4)]
    for step in steps:  # (the first call of a form makes it)
        _fused(LLAMA, step, *_cache(LLAMA)[1:])

    def work():
        for step in steps:
            _fused(LLAMA, step, *_cache(LLAMA)[1:])

    assert_native(ab._PREPARED, work, len(steps))


@kernel_test
def test_24_decodes_at_llama_sizes():
    """Regression: Llama-3.1-8B's block on 64 threads, a decode step of 24 rows
    (one token for each of 24 sequences): tiles of 32 rows, one panel of 96 and of
    64 columns, K in chunks of 64 pairs. Its rotation's loop had the stage's row
    tile, as long as a cache store's 32 lanes, and the KV store didn't lower. Runs
    natively after its first call; output and whole cache bit for bit the separate
    kernels'."""
    import os
    import unittest.mock

    from helion_mlir_cpu_utils import vllm_attn_block as ab

    qkv, o, *_ = _weights(LLAMA)
    with unittest.mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "64"}):
        block = ab.FusedAttention(qkv, o, *LLAMA[:3])
    step = _Step(LLAMA, [(1, 5 + 10 * i) for i in range(24)])
    fused, *views = _cache(LLAMA)
    separate, *others = _cache(LLAMA)
    out = _fused(LLAMA, step, *views, block=block)
    assert torch.equal(out, _separate(LLAMA, step, *others))
    assert torch.equal(fused, separate)
    (((qkv_rows, o_rows), *_),) = block._entries
    assert qkv_rows == o_rows == ab.RowTiles(32, 1)
    assert ab.gemm_tiles(qkv_rows, 4096, 6144, 96) == ab.GemmTiles(96, 1, 32, 64)
    assert ab.gemm_tiles(o_rows, 4096, 4096, 64) == ab.GemmTiles(64, 1, 32, 64)
    assert block._weight.shape[2] == 96 and block._o_weight.shape[2] == 64

    def work():
        again = _fused(LLAMA, step, *_cache(LLAMA)[1:], block=block)
        assert torch.equal(again, out)

    assert_native(ab._PREPARED, work, 1)


@kernel_test
def test_negative_slots_are_not_written():
    """Tokens without a slot leave the cache alone, inside a whole group too."""
    shape = SMALL
    step = _Step(shape, [(40, 40)], skip=(0, 5, 20, 39))
    old, *_ = _cache(shape)
    fused, *views = _cache(shape)
    separate, *others = _cache(shape)
    out = _fused(shape, step, *views)
    assert torch.equal(out, _separate(shape, step, *others))
    assert torch.equal(fused, separate)
    assert not torch.equal(fused, old)


@kernel_test
def test_layers_share_the_forms_and_no_results():
    """A second block of the same sizes compiles nothing; results stay valid while
    the next call runs, also after the buffers were freed; two threads' calls don't
    mix. A form made before the buffers were freed has another key than one made
    after, and the later one binds none of its buffers."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab
    from helion_mlir_cpu_utils.vllm_paged_attention import clear_fast_paths

    shape = SMALL
    qkv, o, cos_sin, first = _weights(shape)
    step = _Step(shape, [(7, 7)])
    out = _fused(shape, step, *_cache(shape)[1:])
    kept = out.clone()
    forms = len(ab._PREPARED)
    other = ab.FusedAttention(-qkv, o, *shape[:3])
    second = _fused(shape, step, *_cache(shape)[1:], block=other)
    assert len(ab._PREPARED) == forms
    assert torch.equal(out, kept)
    assert not torch.equal(second, kept)
    cache, k_row, v_row = ab.cache_rows(*_cache(shape)[1:])
    form_args = (7, cos_sin, cache, shape[5], k_row, v_row)
    form_args += (step.plan(shape).q_tile, shape[2] ** -0.5)
    before = first.form(*form_args)
    assert before.key == first.form(*form_args).key
    buffers = (ab._STAGE, ab._QUERIES, ab._OUTPUTS)
    held = {b._flat.untyped_storage().data_ptr() for b in buffers}
    clear_fast_paths()
    assert ab._STAGE._flat is ab._QUERIES._flat is ab._OUTPUTS._flat is None
    assert torch.equal(_fused(shape, step, *_cache(shape)[1:]), kept)
    after = first.form(*form_args)
    assert after.key != before.key
    storages = lambda form: {  # noqa: E731
        a.untyped_storage().data_ptr() for a in form.args if isinstance(a, torch.Tensor)
    }
    assert held <= storages(before)
    assert not held & storages(after)

    def run(block, expected):
        for _ in range(20):
            out = _fused(shape, step, *_cache(shape)[1:], block=block)
            assert torch.equal(out, expected)

    in_threads(run, [(first, kept), (other, second.clone())])


@kernel_test
def test_other_threads_than_at_construction(monkeypatch):
    """The panels are those of the packed weights, whatever the threads are at a
    form's first call."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    shape = SMALL
    qkv, o, *_ = _weights(shape)
    monkeypatch.setenv("OMP_NUM_THREADS", "8")
    block = ab.FusedAttention(qkv, o, *shape[:3])
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    assert ab.panel_columns(block.n) != block._weight.shape[2]
    step = _Step(shape, [(7, 7)])
    old, *_ = _cache(shape)
    out = _fused(shape, step, *_cache(shape)[1:], block=block)
    assert _error(out, _f64(shape, step, old)) < 2e-2


@kernel_test
@pytest.mark.parametrize("later", [False, True], ids=["first_layer", "later_layer"])
def test_refuses_positions_and_slots_past_the_end(later):
    """At a step's first layer, and at later ones whose tensors or sizes differ from
    the checked ones."""
    step, cache = _Step(SMALL, [(7, 20)]), _cache(SMALL)[1:]
    plan = step.plan(SMALL)
    if later:
        _fused(SMALL, step, *cache, plan=plan)
    cos_sin = _weights(SMALL)[2]
    far, high = step.positions.clone(), step.slots.clone()
    far[3], high[3] = POSITIONS, BLOCKS * SMALL[5]
    few = tuple(z[: int(step.table.max())] for z in cache)  # without the last block
    for name, views, other in (
        ("positions", cache, {"positions": far}),
        ("positions", cache, {"positions": -1 - step.positions}),
        ("positions", cache, {"cos_sin": cos_sin[:19]}),
        ("slots", cache, {"slots": high}),
        ("slots", few, {}),
    ):
        with pytest.raises(IndexError, match=f"{name} out of range"):
            _fused(SMALL, step, *views, plan=plan, **other)


@kernel_test
def test_refuses_other_plans_and_types():
    """Plans of other heads or tokens, and other dtypes than bf16."""
    step, cache = _Step(SMALL, [(7, 7)]), _cache(SMALL)[1:]
    plans = [step.plan((*heads, *SMALL[3:])) for heads in ((8, 8, 64), (4, 2, 64))]
    plans += [step.plan((8, 2, 32, *SMALL[3:])), _Step(SMALL, [(6, 6)]).plan(SMALL)]
    for other in plans:
        with pytest.raises(ValueError, match="don't match"):
            _fused(SMALL, step, *cache, plan=other)
    for other in ({"x": step.x.float()}, {"cos_sin": _weights(SMALL)[2].float()}):
        with pytest.raises(ValueError, match="takes bf16"):
            _fused(SMALL, step, *cache, **other)


@kernel_test
def test_no_rows():
    """A step without tokens gives an empty result."""
    step = _Step(SMALL, [(7, 7)])
    step.x, step.positions, step.slots = step.x[:0], step.positions[:0], step.slots[:0]
    step.requests, step.starts, step.lengths = [], step.starts[:1], step.lengths[:0]
    assert _fused(SMALL, step, *_cache(SMALL)[1:]).shape == (0, SMALL[4])


def test_caches_the_block_takes():
    """One tensor with K's rows, then V's, in blocks that the kernel walks whole; None
    for anything else."""
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils.vllm_attn_block import cache_rows

    def caches(bs, d=64, rows=0, dtype=torch.bfloat16):
        whole = torch.zeros(3, 2, 2 * bs + rows, d, dtype=dtype)
        return whole[:, :, :bs], whole[:, :, bs : 2 * bs]

    rows, k_row, v_row = cache_rows(*caches(32))
    assert (rows.shape, k_row, v_row) == ((6, 64, 64), 0, 16)
    assert cache_rows(*caches(512)) is not None
    key, value = caches(32)
    for other in (
        caches(1024),  # walked in sub-blocks
        caches(40),
        caches(32, d=48),
        caches(32, rows=1),  # an odd row count
        caches(32, dtype=torch.float32),
        (key, value.clone()),
        (key.contiguous(), value.contiguous()),
        (key, value[..., :32]),
    ):
        assert cache_rows(*other) is None


def test_steps_without_splits_have_one_row_to_merge():
    """The merge phase's grid: one row, which takes no threads, where no KV blocks are
    split; else a row per token of a split item and KV head."""
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    def merged(requests):
        return ab._step_arrays(_Step(SMALL, requests).plan(SMALL), SMALL[5])[1]

    assert merged([(1, 5), (1, 30)]).tolist() == [[0, 0, 0, 0]]
    rows = merged([(1, 5), (1, 290)])
    assert rows[:, 3].tolist() == [0, 1]  # the long request, per KV head
    assert (rows[:, 2] > 1).all()


@kernel_test
def test_the_priming_call_stays_in_its_buffers():
    """The rows that the priming call's items write, with one KV head."""
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    heads, kv_heads, d, *_, bs = shape = ONE_KV_HEAD
    cache, k_row, v_row = ab.cache_rows(*_cache(shape)[1:])
    cos_sin, block = _weights(shape)[2:]
    key = (block.row_tiles(1), cache.shape, cos_sin.shape, bs, k_row, v_row, 16, 0.1)
    _, _, prime, bound, *_ = block.kernel_form(key, cos_sin, cache)
    order, obuf = prime[12], prime[13]
    rows = 16 * heads // kv_heads  # per item and KV head
    assert order[:, 1].max() < kv_heads
    last = (order[:, 0] * kv_heads + order[:, 1]).max() * rows + rows
    assert last <= obuf.shape[0]


def test_refuses_at_construction():
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils.vllm_attn_block import FusedAttention

    qkv = torch.zeros(12 * 64, 256, dtype=torch.bfloat16)
    o = torch.zeros(256, 8 * 64, dtype=torch.bfloat16)
    for bad in (
        (qkv.float(), o, 8, 2, 64),
        (qkv[:-32], o, 8, 2, 64),
        (qkv, o[:-1], 8, 2, 64),
        (qkv, o[:, :-64], 8, 2, 64),
    ):
        with pytest.raises(ValueError, match="FusedAttention"):
            FusedAttention(*bad)
    w = torch.ones(64, dtype=torch.bfloat16)
    for norms in ((w,), (None, w), (w, w[:32]), (w[:, None], w[:, None])):
        with pytest.raises(ValueError, match="q_norm and k_norm"):
            FusedAttention(qkv, o, 8, 2, 64, *norms)
    for block, options, what in (
        (qkv, {"norm_v": True}, "norm_v"),
        (qkv, {"stores_kv": False}, "without k and v"),
        (qkv[:512], {}, "FusedAttention"),
        (qkv[:512], {"stores_kv": False, "q_norm": w, "k_norm": w}, "no k_norm"),
        (qkv[:512], {"stores_kv": False, "q_norm": w, "norm_v": True}, "norm_v"),
    ):
        with pytest.raises(ValueError, match=what):
            FusedAttention(block, o, 8, 2, 64, **options)
    qkv, o = (
        torch.zeros(s, dtype=torch.bfloat16) for s in ((12 * 96, 256), (256, 768))
    )
    with pytest.raises(ValueError, match="power of 2"):
        FusedAttention(qkv, o, 8, 2, 96, *(torch.ones(96, dtype=torch.bfloat16),) * 2)


def test_few_compiles_for_any_prompt():
    """Four row tilings serve every row count."""
    pytest.importorskip("helion_mlir_backend")
    from helion_mlir_cpu_utils import vllm_attn_block as ab

    made = {ab.row_tiles(m, s) for m in range(1, 8193) for s in (1024, sys.maxsize)}
    assert made == {*ab._FEW, ab._MANY, ab._SPLIT}


@kernel_test
@pytest.mark.parametrize("rows,q_tile", [(1, 1), (514, 16), (2048, 16)])
@pytest.mark.parametrize("shape", [SMALL, NARROW_HEADS, LLAMA], ids=str)
@pytest.mark.parametrize("norm", [False, True])
def test_every_product_reaches_amx(shape, rows, q_tile, norm):
    """qkv, scores, values and o, in the decode and the prompt forms, for heads
    wider than a KV block, narrower and equal."""
    _check_form(shape, _weights(shape, norm)[3], rows, q_tile)


@kernel_test
@pytest.mark.parametrize("rows,q_tile", [(1, 1), (514, 16), (2048, 16)])
@pytest.mark.parametrize("shape", [SLIDING, GLOBAL], ids=str)
@pytest.mark.parametrize("stores_kv", [True, False])
def test_every_product_of_cellgemma_reaches_amx(shape, rows, q_tile, stores_kv):
    block = _weights(shape, True, True)[3] if stores_kv else _shared_weights(shape)[2]
    _check_form(shape, block, rows, q_tile)


def _check_form(shape, block, rows, q_tile):
    """The products are on AMX, and all five phases run in parallel. One off AMX or
    on one thread gives the same values within rounding, only many times slower."""
    from test_helion_mlir_cpu_models import _amx_contractions

    from helion_mlir_cpu_utils import vllm_attn_block as ab

    cos_sin = _cos_sin(shape[2])
    cache, k_row, v_row = ab.cache_rows(*_cache(shape)[1:])
    key = (block.row_tiles(rows), cache.shape, cos_sin.shape, shape[5], k_row, v_row)
    _, kernel, prime, bound, *_ = block.kernel_form((*key, q_tile, 0.1), cos_sin, cache)
    assert_parallel(kernel, (*prime, *bound), 5)
    on_amx, left = _amx_contractions(kernel, (*prime, *bound))
    assert left == 0
    assert on_amx >= 4

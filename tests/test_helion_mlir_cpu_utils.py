"""Helion MLIR CPU helpers' kernel construction and tile rules.

The checks that compile kernels run only with
``AI_BENCH_HELION_MLIR_KERNEL_TESTS=1``.
"""

import os
import sys

import pytest
import torch

pytest.importorskip("helion_mlir_backend")

from helion_mlir_cpu_utils import per_config

_mm = sys.modules["helion_mlir_cpu_utils.matmul"]

kernel_test = pytest.mark.skipif(
    os.environ.get("AI_BENCH_HELION_MLIR_KERNEL_TESTS") != "1",
    reason="compiles Helion-MLIR kernels; set AI_BENCH_HELION_MLIR_KERNEL_TESTS=1",
)


def test_per_config_returns_one_kernel_per_config() -> None:
    @per_config(backend="mlir")
    def body(x):
        return x

    first = body((32, 1, 64))
    assert body((32, 1, 64)) is first
    assert body((32, 1, 128)) is not first
    assert first.configs[0].config["block_sizes"] == [32, 1, 64]
    assert body.body.__name__ == "body"


# The staged whole-row GEMM (_matmul_prepacked_vnni_staged).
@pytest.mark.parametrize(
    ("threads", "m", "k", "panels", "panel", "expected"),
    [
        # L2/39-41: 128 whole-row tiles of 128 rows, two per thread.
        (64, 16384, 4096, 128, 32, (64, 2, 128, 2048, 2)),
        (2, 512, 4096, 2, 32, (2, 2, 128, 2048, 2)),
        (2, 1024, 4096, 2, 32, (2, 4, 128, 2048, 2)),
        # L2/37's shape (32768x1024x4096) at 16 and 32 threads: two and four
        # 512-row tiles per thread, but K = 1024, where staging wasn't measured
        # to help.
        (16, 32768, 1024, 128, 32, None),
        (32, 32768, 1024, 128, 32, None),
        # One whole-row tile per thread (L2/37's 32768x1024): nothing to reuse.
        (64, 8192, 4096, 128, 32, None),
        # Tiles that do not split evenly over the threads: no whole-row tiles.
        (64, 16384 + 128, 4096, 128, 32, None),
        # K in chunks (1 MiB panels past _SINGLE_CHUNK_K): not staged.
        (64, 16384, 8192, 128, 32, None),
        # K not whole copy steps of 512 pairs' worth (4032 = 63 x 64).
        (64, 16384, 4032, 128, 32, None),
        # Panels wider than one register block: not whole-row tiles.
        (64, 16384, 4096, 64, 64, None),
    ],
)
def test_staged_shape_rule(monkeypatch, threads, m, k, panels, panel, expected):
    monkeypatch.setenv("OMP_NUM_THREADS", str(threads))
    tile_m = _mm._prepacked_tile_m(m, panels, panel, k)
    assert _mm._staged_shape(m, k, panels, panel, tile_m) == expected


def test_staged_shape_needs_the_whole_row_tile(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "64")
    assert _mm._staged_shape(16384, 4096, 128, 32, 128) is not None
    assert _mm._staged_shape(16384, 4096, 128, 32, 64) is None


@kernel_test
@pytest.mark.parametrize("affine", [False, True])
def test_staged_matches_general_kernel_bitwise(monkeypatch, affine):
    """Staging A in a workspace moves data only: the result must equal the
    general kernel's bit for bit, over repeated calls with new inputs (the
    native call replays its plan after the first)."""
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    m, k, n = 512, 4096, 64
    gen = torch.Generator().manual_seed(0)
    w = torch.randn(n, k, generator=gen).to(torch.bfloat16) / 64
    bias = torch.randn(n, generator=gen).to(torch.bfloat16)
    scale = torch.randn(n, generator=gen) if affine else None
    xs = [torch.randn(m, k, generator=gen).to(torch.bfloat16) for _ in range(3)]
    b4 = _mm.pack_b_vnni_t(w, _mm.vnni_panel(m, n, k))
    assert _mm._staged_shape(
        m, k, n // 32, 32, _mm._prepacked_tile_m(m, n // 32, 32, k)
    )
    staged = _mm.prepacked_b_call(xs[0], b4, n, bias, scale=scale)
    monkeypatch.setattr(_mm, "_staged_shape", lambda *args: None)
    general = _mm.prepacked_b_call(xs[0], b4, n, bias, scale=scale)
    for x in xs:
        want = general(x).clone()
        got = staged(x)
        assert torch.equal(got, want)
        ref = torch.nn.functional.linear(x.float(), w.float(), bias.float())
        if scale is not None:
            ref = ref * scale
        assert (got.float() - ref).abs().max() / ref.abs().max() < 2e-2

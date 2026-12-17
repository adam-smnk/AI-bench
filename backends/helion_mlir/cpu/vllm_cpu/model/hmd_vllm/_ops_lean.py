"""HMD_VLLM_LEAN=1: hmd::rms_norm, hmd::fused_add_rms_norm, hmd::silu_and_mul and
hmd::rope_neox as torch.library.Library ops with CPU kernels (no torch.library.custom_op
wrapper, no per-call bookkeeping), same schemas and fake impls as ops.py's."""

import torch

_LIB = None


def register(qkv_of) -> None:
    global _LIB
    from helion_mlir_cpu_utils import vllm_norm
    from helion_mlir_cpu_utils import vllm_ops
    from helion_mlir_cpu_utils import vllm_rope

    rms = vllm_norm.rms_norm
    fadd = vllm_norm.fused_add_rms_norm
    act = vllm_ops.activation
    rope = vllm_rope.qk_norm_rope

    lib = _LIB = torch.library.Library("hmd", "FRAGMENT")
    lib.define(
        "rms_norm(Tensor x, Tensor? weight, float epsilon, int? variance_size) -> Tensor"
    )
    lib.define(
        "fused_add_rms_norm(Tensor x, Tensor x_residual, Tensor? weight, float epsilon, "
        "int? variance_size) -> (Tensor, Tensor)"
    )
    lib.define("silu_and_mul(Tensor x) -> Tensor")
    lib.define(
        "rope_neox(Tensor positions, Tensor query, Tensor key, Tensor cos_sin_cache, "
        "int q_heads, int kv_heads, int head_size) -> (Tensor, Tensor)"
    )

    def rms_norm(x, weight, epsilon, variance_size):
        return rms(x, weight, epsilon, variance_size)

    def fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size):
        return fadd(x, x_residual, weight, epsilon, variance_size)

    import os as _os

    if _os.environ.get("HMD_VLLM_PROBE_FADD"):
        # Diagnosis: every PROBE-th call with T >= 128 rows, time the call and
        # then the same call repeated 10 times on the same inputs (in the model process,
        # mid-prefill), plus the threads OpenMP would use; stats SUB probe.*|T.
        import time as _time

        from . import stats as _stats

        every = int(_os.environ["HMD_VLLM_PROBE_FADD"])
        seen = [0]

        def fused_add_rms_norm(x, x_residual, weight, epsilon, variance_size):  # noqa: F811
            t = x.shape[0] if x.dim() == 2 else x.numel() // x.shape[-1]
            if t < 128:
                return fadd(x, x_residual, weight, epsilon, variance_size)
            seen[0] += 1
            if seen[0] % every:
                return fadd(x, x_residual, weight, epsilon, variance_size)
            t0 = _time.perf_counter()
            out = fadd(x, x_residual, weight, epsilon, variance_size)
            t1 = _time.perf_counter()
            for _ in range(10):
                fadd(x, x_residual, weight, epsilon, variance_size)
            t2 = _time.perf_counter()
            _stats.sub("probe.fadd.first", t, t1 - t0)
            _stats.sub("probe.fadd.repeat", t, (t2 - t1) / 10)
            _stats.event(f"probe threads={torch.get_num_threads()}")
            return out

    def silu_and_mul(x):
        d = x.shape[-1] // 2
        if x.dim() == 2:
            out = x.new_empty((x.shape[0], d))
            act("silu_and_mul", out, x)
            return out
        x2 = x.reshape(-1, x.shape[-1])
        out = x.new_empty((x2.shape[0], d))
        act("silu_and_mul", out, x2)
        return out.view(*x.shape[:-1], d)

    def rope_neox(positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size):
        qw, kw = q_heads * head_size, kv_heads * head_size
        if query.dim() == 2 and key.dim() == 2 and positions.dim() == 1:
            # The compiled graph passes q and k as column views of one [T, q + 2 kv] tensor:
            # same row stride, k right after q, and q's storage holds every row (as_strided
            # checks the bound).
            tokens = query.shape[0]
            row = qw + 2 * kw
            st = query.stride()
            if (
                st[1] == 1
                and (st[0] == row or tokens == 1)
                and key.stride()[0] == st[0]
                and key.data_ptr() == query.data_ptr() + qw * query.element_size()
                and query.shape[1] == qw
                and key.shape[1] == kw
            ):
                try:
                    qkv = query.as_strided((tokens, row), (row, 1))
                except RuntimeError:
                    qkv = None
                if qkv is not None:
                    return rope(
                        qkv, positions, cos_sin_cache, q_heads, kv_heads, head_size
                    )
        tokens = positions.numel()
        q2 = query.reshape(tokens, qw) if query.dim() != 2 else query
        k2 = key.reshape(tokens, kw) if key.dim() != 2 else key
        qkv = qkv_of(q2, k2, qw, kw)
        if qkv is None:
            qkv = torch.cat([q2, k2, k2], dim=1)
        q, k = rope(
            qkv, positions.flatten(), cos_sin_cache, q_heads, kv_heads, head_size
        )
        return q.view(query.shape), k.view(key.shape)

    for name, fn in (
        ("rms_norm", rms_norm),
        ("fused_add_rms_norm", fused_add_rms_norm),
        ("silu_and_mul", silu_and_mul),
        ("rope_neox", rope_neox),
    ):
        lib.impl(name, fn, "CPU")

    @torch.library.register_fake("hmd::rms_norm", lib=lib)
    def _(x, weight, epsilon, variance_size):
        return torch.empty_like(x)

    @torch.library.register_fake("hmd::fused_add_rms_norm", lib=lib)
    def _(x, x_residual, weight, epsilon, variance_size):
        return torch.empty_like(x), torch.empty_like(x)

    @torch.library.register_fake("hmd::silu_and_mul", lib=lib)
    def _(x):
        return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))

    @torch.library.register_fake("hmd::rope_neox", lib=lib)
    def _(positions, query, key, cos_sin_cache, q_heads, kv_heads, head_size):
        return query.new_empty(query.shape), key.new_empty(key.shape)

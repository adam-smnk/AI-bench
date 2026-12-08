"""Sampling from the softmax of every row with the Gumbel-max trick.

The noise is that of vLLM's gumbel_sample: the hash functions and the mapping to
a uniform follow vllm/v1/worker/gpu/sample/gumbel.py (Apache-2.0, Copyright
contributors to the vLLM project; see references/vllm_cpu/NOTICE). Helion's
reference mode can't run the kernel on a CPU, where torch doesn't shift uint32.
"""

import helion
import helion.language as hl
import helion_mlir_backend  # noqa: F401
import torch
from torch import Tensor
import torch.nn as nn


def _rotl32(value: Tensor, shift: int) -> Tensor:
    return (value << shift) | (value >> (32 - shift))


def _murmur3_mix(h: Tensor, key: Tensor) -> Tensor:
    key = _rotl32(key * 0xCC9E2D51, 15) * 0x1B873593
    return _rotl32(h ^ key, 13) * 5 + 0xE6546B64


def _murmur3_fmix32(h: Tensor) -> Tensor:
    h = (h ^ (h >> 16)) * 0x85EBCA6B
    h = (h ^ (h >> 13)) * 0xC2B2AE35
    return h ^ (h >> 16)


def _uniform(seed: Tensor, pos: Tensor, token: Tensor) -> Tensor:
    """A uniform per token in (0, 1), from MurmurHash3 of all three."""
    h = (seed ^ seed).to(torch.uint32)
    h = _murmur3_mix(h, (seed & 0xFFFFFFFF).to(torch.uint32))
    h = _murmur3_mix(h, ((seed >> 32) & 0xFFFFFFFF).to(torch.uint32))
    h = _murmur3_mix(h, (pos & 0xFFFFFFFF).to(torch.uint32))
    h = _murmur3_fmix32(_murmur3_mix(h, token.to(torch.uint32)) ^ 16)
    high = (h >> 16).to(torch.int32).to(torch.float32)
    low = (h & 0xFFFF).to(torch.int32).to(torch.float32)
    return high * 2.0**-16 + (low + 0.5) * 2.0**-32


def _log1p_neg(value: Tensor) -> Tensor:
    """log(1 - value), with a series where the subtraction would round."""
    series = 1 / 7 + value / 8
    for n in (6, 5, 4, 3, 2, 1):
        series = 1 / n + value * series
    direct = torch.log(torch.clamp(1 - value, min=2.0**-24))
    return torch.where(value < 0.25, -value * series, direct)


def _first_max(x: Tensor, ids: Tensor) -> tuple[Tensor, Tensor]:
    """Maximum of every row and the smallest id that holds it. As torch.argmax,
    a NaN counts as the maximum."""
    top = torch.amax(x, dim=-1, keepdim=True)
    hit = (x == top) | (x != x)
    return top.squeeze(-1), torch.amin(torch.where(hit, ids, 2**31 - 1), dim=-1)


# A chunk of 4096 noised logits fits in L1, as it is read twice. Chunks of a row
# go to different threads: a step may have fewer rows than there are threads.
@helion.kernel(
    backend="mlir",
    config=helion.Config(block_sizes=[4096], pid_type="persistent_blocked"),
)
def gumbel_sample(
    logits: Tensor, idx_mapping: Tensor, temperature: Tensor, seeds: Tensor, pos: Tensor
) -> Tensor:
    rows, vocab = logits.shape
    chunk = hl.register_block_size(vocab)
    chunks = (vocab + chunk - 1) // chunk
    top = torch.empty([rows, chunks], dtype=torch.float32, device=logits.device)
    top_id = torch.empty([rows, chunks], dtype=torch.int32, device=logits.device)
    out = torch.empty([rows], dtype=torch.int64, device=logits.device)
    for r, v in hl.tile([rows, vocab], block_size=[1, chunk]):
        slot = idx_mapping[r]
        x = logits[r, v].to(torch.float32)
        u = _uniform(seeds[slot][:, None], pos[r][:, None], v.index[None, :])
        noised = x - torch.log(-_log1p_neg(u))
        x = torch.where(temperature[slot][:, None] == 0.0, x, noised)
        value, token = _first_max(x, v.index[None, :])
        top[r, v.id] = value
        top_id[r, v.id] = token.to(torch.int32)
    hl.barrier()
    for r in hl.tile(rows, block_size=1):
        _, best = _first_max(top[r, :], top_id[r, :])
        out[r] = best.to(torch.int64)
    return out


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature, seeds, pos):
        return gumbel_sample(logits, idx_mapping, temperature, seeds, pos)

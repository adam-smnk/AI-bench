"""Sampling from the softmax of every row with the Gumbel-max trick.

The sampled token is the argmax of logits + noise, where the noise is
-log(-log(u)) of a uniform u per token. u comes from MurmurHash3 of the
request's seed, the position and the token id, so that a request draws the same
tokens whatever its batch. The logits are already divided by the temperature;
temperature 0 stands for greedy sampling, without noise. idx_mapping holds the
state slot of every row.

The hash and the mapping to a uniform follow vLLM
(https://github.com/vllm-project/vllm), Apache-2.0, Copyright contributors to
the vLLM project; see NOTICE and LICENSE-vllm:
  vllm/v1/worker/gpu/sample/gumbel.py: murmur3_hash32, murmur3_uniform32,
  _log1p_neg_stable, gumbel_noised_argmax
Unsigned 32-bit values are held in int64.
"""

import torch
import torch.nn as nn

MASK = 0xFFFFFFFF


def rotl32(value, shift):
    return ((value << shift) | (value >> (32 - shift))) & MASK


def murmur3_mix(h, key):
    key = rotl32(key * 0xCC9E2D51 & MASK, 15) * 0x1B873593 & MASK
    return (rotl32(h ^ key, 13) * 5 + 0xE6546B64) & MASK


def murmur3_fmix32(h):
    h = (h ^ (h >> 16)) * 0x85EBCA6B & MASK
    h = (h ^ (h >> 13)) * 0xC2B2AE35 & MASK
    return h ^ (h >> 16)


def murmur3_uniform32(seed, pos, token):
    h = murmur3_mix(torch.zeros_like(seed), seed & MASK)
    h = murmur3_mix(h, (seed >> 32) & MASK)
    h = murmur3_mix(h, pos & MASK)
    h = murmur3_fmix32(murmur3_mix(h, token) ^ 16)
    high, low = (h >> 16).to(torch.float32), (h & 0xFFFF).to(torch.float32)
    return high * 2.0**-16 + (low + 0.5) * 2.0**-32


def log1p_neg(value):
    """log(1 - value), with a series where the subtraction would round."""
    series = torch.full_like(value, 1 / 8)
    for n in range(7, 0, -1):
        series = 1 / n + value * series
    direct = torch.log(torch.clamp(1 - value, min=2.0**-24))
    return torch.where(value < 0.25, -value * series, direct)


class Model(nn.Module):
    def forward(self, logits, idx_mapping, temperature, seeds, pos):
        token = torch.arange(logits.shape[1], device=logits.device)
        seed = seeds[idx_mapping][:, None]
        u = murmur3_uniform32(seed, pos[:, None], token)
        noised = logits.to(torch.float32) - torch.log(-log1p_neg(u))
        greedy = temperature[idx_mapping][:, None] == 0
        return torch.argmax(torch.where(greedy, logits, noised), dim=-1)

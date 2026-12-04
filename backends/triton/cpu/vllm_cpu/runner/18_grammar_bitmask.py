# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copied from vLLM (https://github.com/vllm-project/vllm), commit 302831b;
# the license is in references/vllm_cpu/LICENSE-vllm:
#   vllm/v1/worker/gpu/structured_outputs.py
# Changes: the import of triton, the block size of 1024
# that vllm/platforms/cpu.py sets for CPUs, and apply_grammar_bitmask() is the
# launch of StructuredOutputsWorker.apply_grammar_bitmask as a function of its own.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.heuristics({"BLOCK_SIZE": lambda args: 1024})
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    # Load the bitmask.
    block_id = tl.program_id(1)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < bitmask_stride,
    )
    # Unpack the bitmask.
    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)

    # Apply the bitmask to the logits.
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )


def apply_grammar_bitmask(
    logits: torch.Tensor,
    logits_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    bitmask: torch.Tensor,
    mask_stride: int,
) -> None:
    num_masks = bitmask.shape[0]
    vocab_size = logits.shape[-1]
    grid = lambda meta: (  # noqa: E731
        num_masks,
        triton.cdiv(vocab_size, meta["BLOCK_SIZE"]),
    )
    _apply_grammar_bitmask_kernel[grid](
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        bitmask,
        bitmask.stride(0),
        vocab_size,
        MASK_STRIDE=mask_stride,
    )


class Model(nn.Module):
    def forward(self, logits, logits_indices, cu_num_logits, bitmask):
        # One row of logits per request, as without speculative decoding.
        apply_grammar_bitmask(logits, logits_indices, cu_num_logits, bitmask, 1)
        return logits

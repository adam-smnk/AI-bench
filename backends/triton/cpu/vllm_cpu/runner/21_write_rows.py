# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copied from vLLM (https://github.com/vllm-project/vllm), commit 302831b;
# the license is in references/vllm_cpu/LICENSE-vllm:
#   vllm/v1/worker/gpu/buffer_utils.py
# Changes: the import of triton, and the launch of
# StagedWriteTensor.apply_write is a function of its own.

import torch
import torch.nn as nn
import triton
import triton.language as tl

_WRITE_BLOCK_SIZE = 1024


def _num_write_chunks(max_len: int) -> int:
    # One program per _WRITE_BLOCK_SIZE-element chunk.
    return max(triton.cdiv(max_len, _WRITE_BLOCK_SIZE), 1)


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit
def _apply_write_kernel(
    output_ptr,  # MULTI_GROUP: ptr-to-ptrs [num_groups]; else: data ptr
    output_stride,  # MULTI_GROUP: ptr-to-strides [num_groups]; else: row stride
    write_indices_ptr,
    write_starts_ptr,
    write_contents_ptr,
    write_cu_lens_ptr,
    write_group_ids_ptr,  # [num_writes], used only when MULTI_GROUP
    BLOCK_SIZE: tl.constexpr,
    MULTI_GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = tl.load(write_indices_ptr + pid).to(tl.int64)
    start_idx = tl.load(write_starts_ptr + pid)

    cu_start = tl.load(write_cu_lens_ptr + pid - 1) if pid > 0 else 0
    cu_end = tl.load(write_cu_lens_ptr + pid)
    content_len = cu_end - cu_start

    if MULTI_GROUP:
        # Each write targets a different output tensor (KV cache group);
        # resolve its base pointer and row stride per write.
        group_id = tl.load(write_group_ids_ptr + pid)
        row_ptr = _load_ptr(output_ptr + group_id, tl.int32)
        row_stride = tl.load(output_stride + group_id)
    else:
        row_ptr = output_ptr
        row_stride = output_stride
    row_ptr += row_idx * row_stride + start_idx

    block = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < content_len
    content = tl.load(write_contents_ptr + cu_start + block, mask=mask)
    tl.store(row_ptr + block, content, mask=mask)


def apply_write(
    output: torch.Tensor,
    indices: torch.Tensor,
    starts: torch.Tensor,
    contents: torch.Tensor,
    cu_lens: torch.Tensor,
    max_len: int,
) -> None:
    _apply_write_kernel[(indices.shape[0], _num_write_chunks(max_len))](
        output,
        output.stride(0),
        indices,
        starts,
        contents,
        cu_lens,
        None,
        BLOCK_SIZE=_WRITE_BLOCK_SIZE,
        MULTI_GROUP=False,
    )


class Model(nn.Module):
    def __init__(self, max_len):
        super().__init__()
        self.max_len = max_len

    def forward(self, output, indices, starts, contents, offsets):
        # vLLM passes the ends of the writes, without the 0 in front.
        apply_write(output, indices, starts, contents, offsets[1:], self.max_len)
        return output

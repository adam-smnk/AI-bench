# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copied from vLLM (https://github.com/vllm-project/vllm), commit 302831b;
# the license is in references/vllm_cpu/LICENSE-vllm:
#   vllm/v1/worker/gpu/block_table.py
#   vllm/v1/worker/gpu/buffer_utils.py (_load_ptr)
# Changes: the import of triton, and the launch of
# BlockTables.gather_block_tables is a class for one KV cache group without a
# sliding window. Like vLLM, it keeps the pointer tables across calls.

import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _load_ptr(ptr_to_ptr, elem_dtype):
    ptr = tl.load(ptr_to_ptr)
    ptr = tl.cast(ptr, tl.pointer_type(elem_dtype))
    return tl.multiple_of(ptr, 16)


@triton.jit(do_not_specialize=["num_reqs"])
def _gather_block_tables_kernel(
    batch_idx_to_req_idx,  # [batch_size]
    src_block_table_ptrs,  # [num_kv_cache_groups]
    dst_block_table_ptrs,  # [num_kv_cache_groups]
    block_table_strides,  # [num_kv_cache_groups]
    num_blocks_ptr,  # [num_kv_cache_groups, max_num_reqs]
    num_blocks_stride,
    num_reqs,  # actual number of requests (for padding)
    num_computed_tokens_ptr,  # [max_num_reqs]
    sliding_window_reach_ptr,  # [num_kv_cache_groups]
    block_sizes_ptr,  # [num_kv_cache_groups]
    MASK_SLIDING_WINDOW: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # kv cache group id
    group_id = tl.program_id(0)
    batch_idx = tl.program_id(1)

    stride = tl.load(block_table_strides + group_id)
    max_num_blocks = stride  # stride equals max_num_blocks for this group.
    dst_block_table_ptr = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
    dst_row_ptr = dst_block_table_ptr + batch_idx * stride

    if batch_idx >= num_reqs:
        # Zero out padded rows.
        for i in tl.range(0, max_num_blocks, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            tl.store(dst_row_ptr + offset, 0, mask=offset < max_num_blocks)
        return

    req_idx = tl.load(batch_idx_to_req_idx + batch_idx)
    group_num_blocks_ptr = num_blocks_ptr + group_id * num_blocks_stride
    num_blocks = tl.load(group_num_blocks_ptr + req_idx)

    src_block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
    src_row_ptr = src_block_table_ptr + req_idx * stride

    # Leading entries no query of this step can attend: null them (see
    # BlockTables.gather_block_tables).
    num_null = 0
    if MASK_SLIDING_WINDOW:
        reach = tl.load(sliding_window_reach_ptr + group_id)
        first_pos = tl.load(num_computed_tokens_ptr + req_idx)
        block_size = tl.load(block_sizes_ptr + group_id)
        num_null = tl.where(
            reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
        )

    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)


class BlockTables:
    """Pointer tables of one KV cache group."""

    def __init__(self, block_table: torch.Tensor, input_block_table: torch.Tensor):
        self.block_table_ptrs = self._make_ptr_tensor(block_table)
        self.input_block_table_ptrs = self._make_ptr_tensor(input_block_table)
        self.block_table_strides = torch.tensor(
            [block_table.stride(0)], dtype=torch.int64
        )
        self.block_sizes_tensor = torch.tensor([128], dtype=torch.int32)
        self.sliding_window_reach = torch.tensor([0], dtype=torch.int32)

    def _make_ptr_tensor(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor([x.data_ptr()], dtype=torch.uint64)

    def gather_block_tables(
        self, idx_mapping: torch.Tensor, num_blocks: torch.Tensor, num_rows: int
    ) -> None:
        _gather_block_tables_kernel[(1, num_rows)](
            idx_mapping,
            self.block_table_ptrs,
            self.input_block_table_ptrs,
            self.block_table_strides,
            num_blocks,
            num_blocks.shape[0],
            idx_mapping.shape[0],
            self.sliding_window_reach,
            self.sliding_window_reach,
            self.block_sizes_tensor,
            MASK_SLIDING_WINDOW=False,
            BLOCK_SIZE=1024,  # type: ignore
        )


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.key = None

    def forward(self, idx_mapping, table, num_blocks, batch):
        key = (table.data_ptr(), batch.data_ptr(), table.stride(0))
        if key != self.key:
            self.key = key
            self.tables = BlockTables(table, batch)
        self.tables.gather_block_tables(idx_mapping, num_blocks, batch.shape[0])
        return batch

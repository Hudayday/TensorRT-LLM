# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise in-place moves for MLA latent, block scale and indexer pages."""

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_mla(
    planes,
    slots,
    kept,
    lengths,
    prefixes,
    counts,
    offsets,
    POOL_STRIDE: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    KEEP: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    # A program owns its columns for the entire request. Strictly increasing
    # positions put every source at or after its destination. Read each tile
    # before writing it and process tiles in order, including the tail.
    request = tl.program_id(0)
    plane = planes + tl.program_id(1) * 4
    base = tl.load(plane).to(tl.pointer_type(tl.int32))
    stride = tl.load(plane + 1)
    width = tl.load(plane + 2)
    pool = tl.load(plane + 3)
    table = slots + pool * POOL_STRIDE + request * ROW_STRIDE
    prefix = tl.load(prefixes + request)
    length = tl.load(lengths + request)
    count = tl.load(counts + request)
    total = tl.load(offsets + request + 1) - tl.load(offsets + request)
    col = tl.program_id(2) * COLS
    if col < width:
        columns = col + tl.arange(0, COLS)
        for first in tl.range(0, total, ROWS, num_stages=1):
            row = first + tl.arange(0, ROWS)
            src = tl.load(kept + request * KEEP + row, mask=row < count, other=0)
            src = tl.where(row < count, src, length + row - count)
            dst = prefix + row
            tl.device_assert((row >= count) | ((src >= dst) & (src < length)), "Invalid MLA source")
            valid = (row < total) & (src > dst) & ((row >= count) | (src < length))
            src_slot = tl.load(table + src // PAGE_SIZE, mask=valid, other=0)
            dst_slot = tl.load(table + dst // PAGE_SIZE, mask=valid, other=0)
            src_base = src_slot * stride + (src % PAGE_SIZE) * width
            dst_base = dst_slot * stride + (dst % PAGE_SIZE) * width
            mask = valid[:, None] & (columns[None, :] < width)
            values = tl.load(base + src_base[:, None] + columns[None, :], mask=mask, other=0)
            tl.debug_barrier()
            tl.store(base + dst_base[:, None] + columns[None, :], values, mask=mask)
            tl.debug_barrier()


def compact_mla(
    planes: torch.Tensor,
    slots: torch.Tensor,
    kept: torch.Tensor,
    lengths: torch.Tensor,
    prefixes: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    tokens_per_block: int,
    request_count: int,
    max_words: int,
) -> None:
    """Copy all fields with the same decision and independent per-field slot strides."""
    columns = 64
    _compact_mla[(request_count, len(planes), triton.cdiv(max_words, columns))](
        planes,
        slots,
        kept,
        lengths,
        prefixes,
        counts,
        offsets,
        slots.stride(0),
        slots.stride(1),
        tokens_per_block,
        kept.shape[1],
        16,
        columns,
    )

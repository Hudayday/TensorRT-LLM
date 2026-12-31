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
    GROUP: tl.constexpr,
    PROTECTED: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    # A program owns its columns for the entire request. Strictly increasing
    # positions put every source at or after its destination. Read each tile
    # before writing it and process tiles in order, including the tail.
    request = tl.program_id(0)
    plane = planes + tl.program_id(1) * 9
    base = tl.load(plane).to(tl.pointer_type(tl.int32))
    stride = tl.load(plane + 1)
    width = tl.load(plane + 2)
    pool = tl.load(plane + 3)
    ratio = tl.load(plane + 4).to(tl.int32)
    window = tl.load(plane + 5).to(tl.int32)
    segment = tl.load(plane + 6).to(tl.int32)
    gap = tl.load(plane + 7)
    partial = tl.load(plane + 8).to(tl.int32)
    table = slots + pool * POOL_STRIDE + request * ROW_STRIDE
    prefix = tl.load(prefixes + request)
    length = tl.load(lengths + request)
    selected = tl.load(counts + request)
    total = tl.load(offsets + request + 1) - tl.load(offsets + request)
    removed = length - prefix - selected
    col = tl.program_id(2) * COLS
    if col >= width:
        return
    if GROUP:
        if removed == 0:
            return
        # The policy addresses whole groups. Completed compression rows
        # include the last verification write only if it closes a group.
        group_rows = GROUP // ratio
        tail_start = ((length - PROTECTED) // GROUP) * GROUP
        selected = (tail_start - prefix - removed) // ratio
        # A partially written opaque page already owns KV. Compressor rows
        # become valid only when all contributing tokens have arrived.
        total = (total + partial * (ratio - 1)) // ratio
        prefix = prefix // ratio
        page_rows = PAGE_SIZE // ratio
        tail_start = tail_start // ratio
        if window > 0:
            # Live SWA and compressor state slide as one contiguous suffix.
            tail_start = (length - window) // ratio
            total = total + prefix + removed // ratio - tail_start
            prefix = tail_start - removed // ratio
            selected = 0
    else:
        page_rows = PAGE_SIZE
        tail_start = length
    columns = col + tl.arange(0, COLS)
    for first in tl.range(0, total, ROWS, num_stages=1):
        row = first + tl.arange(0, ROWS)
        dst = prefix + row
        if GROUP:
            group = tl.load(kept + request * KEEP + row // group_rows, mask=row < selected, other=0)
            valid_group = (group >= 0) & (group < (tail_start - prefix) // group_rows)
            tl.device_assert((row >= selected) | valid_group, "Invalid MLA group ID")
            src = tl.where(valid_group, prefix + group * group_rows + row % group_rows, dst)
        else:
            src = tl.load(kept + request * KEEP + row, mask=row < selected, other=0)
        src = tl.where(row < selected, src, tail_start + row - selected)
        tl.device_assert(
            (row >= selected) | ((src >= dst) & (src < tail_start)), "Invalid MLA source"
        )
        valid = (row < total) & (src > dst) & ((row >= selected) | (src < tail_start))
        src_slot = tl.load(table + src // page_rows, mask=valid, other=0)
        dst_slot = tl.load(table + dst // page_rows, mask=valid, other=0)
        src_base = src_slot * stride + (src % page_rows) * width
        dst_base = dst_slot * stride + (dst % page_rows) * width
        if gap:
            src_base += (src % page_rows) // segment * gap
            dst_base += (dst % page_rows) // segment * gap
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
    granularity: int | None,
    protected_tokens: int,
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
        granularity or 0,
        protected_tokens,
        16,
        columns,
    )

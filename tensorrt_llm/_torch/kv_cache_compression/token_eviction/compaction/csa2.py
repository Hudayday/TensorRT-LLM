# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind the shared DeepSeek-V4.1 GLOBAL records and the private CSA2 windows."""

from __future__ import annotations

from math import lcm

from ....attention.backends.sparse.csa2.cache_manager import (
    INDEX_ROW_BYTES,
    MAIN_ROW_BYTES,
    CSA2CacheManager,
    CSA2CacheRole,
)
from ....attention.backends.sparse.csa2.quantization import INDEX_DATA_BYTES, INDEX_PAGE_ROWS
from .mla import MLALayout, _MLAPlanes


def build_csa2_layout(manager: CSA2CacheManager) -> MLALayout:
    """Preserve complete compressor groups, candidate blocks and every live SWA row."""
    if (
        manager.is_draft
        or manager.max_draft_len
        or manager._draft_layer_specs
        or manager._csa2_linear_speculation
    ):
        raise ValueError("CSA2 compaction does not support speculative decoding")
    if (
        manager.is_disagg
        or manager.context_swa_layer_limit is not None
        or manager.bounded_replay_on_generation
    ):
        raise ValueError("CSA2 compaction requires a local cache with all SWA layers")
    if manager.enable_block_reuse:
        raise ValueError("CSA2 compaction requires enable_block_reuse=False")

    layout = manager.layout
    if not layout.kv_source_layer_ids:
        raise ValueError("CSA2 compaction needs a GLOBAL owner")
    alignment = layout.candidate_block_size if layout.candidate_source_layer_id is not None else 1
    planes = _MLAPlanes(manager)
    # A Reindex layer publishes new selections over its owner's INDEX pages.
    # Only the physical map enumerates the owner's storage exactly once.
    for (local, role), (_, ratio, kind) in manager._physical_roles.items():
        if kind == CSA2CacheRole.SWA:
            # Local bounded prefill replay can reserve extra rows. Decode reads only the window.
            planes.add(local, role, manager.swa_row_bytes, tail_tokens=layout.window_size)
        elif kind == CSA2CacheRole.GLOBAL:
            alignment = lcm(alignment, ratio)
            planes.add(local, role, MAIN_ROW_BYTES, tokens_per_row=ratio)
        elif kind == CSA2CacheRole.INDEX:
            planes.add(
                local,
                role,
                INDEX_ROW_BYTES,
                tokens_per_row=ratio,
                split=INDEX_DATA_BYTES,
                segment_rows=INDEX_PAGE_ROWS,
            )
        elif kind in (CSA2CacheRole.COMPRESSOR_KV, CSA2CacheRole.COMPRESSOR_SCORE):
            # Preserve the raw FP32 pair even when only its first token has arrived.
            planes.add(local, role, manager.head_dim * 4, tail_tokens=ratio)
        else:
            raise ValueError(f"Unsupported CSA2 cache role {kind}")
    return planes.layout(required_alignment=alignment, protected_tokens=layout.window_size)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind DeepSeek-V4's token windows and completed compressor outputs for decode eviction."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm._utils import get_sm_version

from ....attention.backends.sparse.deepseek_v4 import footer_scale_kv
from ....attention.backends.sparse.deepseek_v4.cache_manager import (
    COMPRESS_BLOCK_SCALE_ROLE,
    NVFP4_VECTOR_SIZE,
)
from ....attention.backends.sparse.deepseek_v4.params import (
    DEEPSEEK_V4_SLIDING_ATTENTION,
    DeepseekV4AttentionType,
)
from .mla import MLALayout, _MLAPlanes

if TYPE_CHECKING:
    from ....attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager


_GROUP_TOKENS = 128


def build_deepseek_v4_layout(manager: DeepseekV4CacheManager) -> MLALayout:
    """Translate a shared 128-token decision to SWA, CSA and HCA storage rows."""
    if (
        manager._max_draft_len
        or manager.max_total_draft_tokens
        or manager.is_draft
        or manager.draft_layer_ids
    ):
        raise ValueError("DeepSeek-V4 compaction does not support speculative cache rewind")
    if manager.use_fp8_ds_mla and manager._use_nvfp4_compress:
        raise ValueError("DeepSeek-V4 footer scales and NVFP4 compression are incompatible")
    if manager._enable_kv_cache_offload or manager.mixed_precision_high_layers:
        raise ValueError("DeepSeek-V4 compaction requires device-resident single-tier KV")
    if manager._swa_window_size != _GROUP_TOKENS:
        raise ValueError("DeepSeek-V4 compaction requires a 128-token sliding window")

    # Hopper FlashMLA packs one SWA footer per KVCM block. FlashInfer packs one per 64 rows.
    swa_segment = 0
    if manager.use_fp8_ds_mla and get_sm_version() != 90:
        swa_segment = footer_scale_kv.PAGE_SIZE
    planes = _MLAPlanes(manager)
    # Each model layer can own several KVCM layers with different life cycles.
    # The SHARED pointer includes the layer offset even for a per-layer SWA table.
    for (layer, kind), local in manager._layer_attn_to_layer_id.items():
        pool = manager.layer_to_pool_mapping_dict[local]
        ratio = manager._compress_ratios[layer]
        if ratio not in (1, 4, 128):
            raise ValueError(f"Unsupported DeepSeek-V4 compression ratio {ratio}")
        page_bytes = manager._get_attn_bytes_per_block(kind, layer)
        split = 0
        if kind == DeepseekV4AttentionType.INDEXER_COMPRESS:
            split = manager._indexer_data_size
        elif manager.use_fp8_ds_mla and kind in (
            DeepseekV4AttentionType.SWA,
            DeepseekV4AttentionType.COMPRESS,
        ):
            # The compressor always writes one footer per compressed block.
            split = footer_scale_kv.DATA_ROW_BYTES
        if kind in DEEPSEEK_V4_SLIDING_ATTENTION:
            # In-flight reservations follow the confirmed window separately.
            window = manager._get_window_size(ratio, kind)
            assert window is not None
            planes.add(
                local,
                kind.role,
                page_bytes // manager.tokens_per_block,
                split=split,
                segment_rows=swa_segment if kind == DeepseekV4AttentionType.SWA else 0,
                tail_tokens=window,
                pool=pool,
            )
            continue

        rows = manager.compressed_block_sizes[layer]
        planes.add(
            local, kind.role, page_bytes // rows, split=split, tokens_per_row=ratio, pool=pool
        )
        if kind == DeepseekV4AttentionType.COMPRESS and manager._use_nvfp4_compress:
            planes.add(
                local,
                COMPRESS_BLOCK_SCALE_ROLE,
                (manager.head_dim + manager.nvfp4_residual_dim) // NVFP4_VECTOR_SIZE,
                tokens_per_row=ratio,
                pool=pool,
            )
    return planes.layout(required_alignment=_GROUP_TOKENS, protected_tokens=_GROUP_TOKENS)

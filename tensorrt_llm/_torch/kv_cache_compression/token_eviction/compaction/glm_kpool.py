# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind GLM-5.3-Flash latent and indexer fields to the same aligned pool decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm.bindings import DataType

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from ....pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

if TYPE_CHECKING:
    from ....attention.backends.sparse.glm_kpool.cache_manager import Glm5NextCacheManager
    from .mla import MLALayout


def build_glm_kpool_layout(manager: Glm5NextCacheManager) -> MLALayout:
    """Describe the token fields and complete pool keys. KDA slots remain with KVCM."""
    from ....attention.backends.sparse.glm_kpool.params import glm_kpool_cache_row_dim
    from ....modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode
    from .mla import _MLAPlanes

    if (
        manager.spec_config is not None
        or manager.kda_verify_mode != KDAVerifyMode.INTERMEDIATE
        or manager.draft_layer_ids
        or getattr(manager, "has_standalone_draft_cache", False)
    ):
        raise ValueError("GLM pool compaction does not support KDA replay or draft caches")
    tokens = manager.tokens_per_block
    group = manager.index_kpool
    head = manager.index_head_dim
    width = manager.index_state_dim
    packed = manager.kpool_index_layout == "pool_keys_first"
    if group != 4 or head != 128 or tokens % group:
        raise ValueError(
            "GLM compaction requires four-token pools aligned to pages and 128 index channels"
        )
    if packed:
        # The SM10x TP4 model stores 32 pooled keys, then 128 [k | gate] records.
        if tokens != 128 or width != 2 * head + head // group:
            raise ValueError("Invalid GLM pool-keys-first page geometry")
    elif manager.kpool_index_layout != "token_rows" or width != glm_kpool_cache_row_dim(head):
        raise ValueError("Unknown GLM indexer layout")

    if any(window is not None for window in manager.max_attention_window_vec or ()):
        raise ValueError("GLM pool compaction needs full attention pages")
    planes = _MLAPlanes(manager)
    expected = set()
    for layer in manager.pp_layers:
        local = manager.layer_offsets[layer]
        if manager.is_local_recurrent_layer(local):
            expected.update(((local, MambaRole.CONV_STATE), (local, MambaRole.SSM_STATE)))
            continue
        expected.update(((local, Role.KEY), (local, Role.INDEX_KEY)))
        dtype = manager.get_layer_dtype(layer)
        if (
            layer not in manager.sparse_layer_ids
            or local not in manager.layer_to_pool_mapping_dict
            or manager.num_kv_heads_per_layer[local] != 1
            or manager.head_dim_per_layer[local] != 512
            or dtype not in (DataType.BF16, DataType.FP8)
            or (packed and dtype != DataType.BF16)
        ):
            raise ValueError(f"Invalid GLM latent or indexer geometry at layer {layer}")
        planes.add(local, Role.KEY, manager.get_layer_bytes_per_token(local, Role.KEY))
        if packed:
            # A BF16 pool key occupies 256 bytes per four tokens at the page start.
            # Each token has a separate 512-byte [k | gate] record after those keys.
            planes.add(local, Role.INDEX_KEY, width * 2, split=head * 2 // group, split_group=group)
        else:
            # The first member holds the pool key. An aligned move preserves that anchor.
            planes.add(local, Role.INDEX_KEY, width * 2)
    if manager._buffer_roles != expected:
        raise ValueError("Unexpected buffer layout for GLM KDA and sparse attention layers")
    return planes.layout(required_alignment=group)

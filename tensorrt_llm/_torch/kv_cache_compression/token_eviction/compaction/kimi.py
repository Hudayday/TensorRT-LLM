# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Admission for the token-addressable MLA pools of Kimi hybrid managers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm.bindings import DataType

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from ....pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2


def is_kimi_mla(manager: KVCacheManagerV2) -> bool:
    """Accept K3 and K3.1 latent pages only when KDA owns separate state slots."""
    from ....modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from ....modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode

    if not isinstance(manager, KimiK3HybridCacheManager):
        return False
    if manager.fp4_mla_layout is not None:
        # V scales span 16 tokens. The partial group and rewind state live in a BF16 ring.
        raise ValueError("Kimi FP4 MLA compaction needs grouped V scales and a tail ring")
    if (
        manager.spec_config is not None
        or manager.kda_verify_mode != KDAVerifyMode.INTERMEDIATE
        or manager.draft_layer_ids
        or getattr(manager, "has_standalone_draft_cache", False)
    ):
        raise ValueError("Kimi MLA compaction does not support KDA replay or draft caches")

    # The hybrid manager uses local indices for both state and token buffers.
    # Only the indexer owners of a DSA model have a page of codes and scales.
    indexed = getattr(manager, "provides_dsa_indexer_k_cache", False)
    owners = getattr(manager, "indexer_k_cache_local_layer_mask", None) if indexed else None
    if indexed and (
        owners is None
        or getattr(manager, "indexer_k_dtype", None) not in ("fp8", "fp4")
        or getattr(manager, "index_head_dim", None) != 128
        or getattr(manager, "quant_block_size", None) != 128
    ):
        raise ValueError("Unknown Kimi DSA index encoding")

    expected = set()
    for layer in manager.pp_layers:
        local = manager.layer_offsets[layer]
        if manager.is_local_recurrent_layer(local):
            expected.add((local, MambaRole.CONV_STATE))
            expected.add((local, MambaRole.SSM_STATE))
            continue
        if manager.get_layer_dtype(layer) not in (DataType.BF16, DataType.FP8):
            raise ValueError("Kimi MLA compaction requires BF16 or FP8 latents")
        expected.add((local, Role.KEY))
        if owners is not None and owners[local]:
            expected.add((local, Role.INDEX_KEY))
    if manager._buffer_roles != expected:
        raise ValueError("Unexpected buffer layout for Kimi KDA and MLA layers")
    return True

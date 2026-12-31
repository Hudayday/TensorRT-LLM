# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kimi hybrid admission and page-aligned moves for the NVFP4 MLA cache."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tensorrt_llm.bindings import DataType

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from ....pyexecutor.kv_cache.mamba_cache_manager.common import MambaRole

if TYPE_CHECKING:
    from ....modules.kimi_kda.cache_manager import KDAReplayHost
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from .mla import MLALayout


def is_kimi_mla(manager: KVCacheManagerV2) -> bool:
    """Accept K3 and K3.1 latent pages only when KDA owns separate state slots."""
    from ....modules.kimi_kda.cache_manager import KimiK3HybridCacheManager

    if not isinstance(manager, KimiK3HybridCacheManager):
        return False
    if manager.fp4_mla_layout is not None:
        raise ValueError("Kimi FP4 MLA needs page-aligned tail ring compaction")
    check_kda_compaction(manager)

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


def check_kda_compaction(manager: KDAReplayHost) -> None:
    """Allow only KDA states that advance independently of the attention page count."""
    from ....modules.kimi_kda.kimi_k3_mamba_metadata import KDAVerifyMode
    from ....modules.kimi_kda.replay_region import KDA2Fp4LiveHistory

    # Ordinary 2FP4 decode keeps the unfinished history in a separate live
    # table. Its checkpoint and convolution state stay in the original slots.
    mode = manager.kda_verify_mode
    ordinary_replay = (
        mode == KDAVerifyMode.REPLAY_2FP4
        and isinstance(manager._kda_replay_region, KDA2Fp4LiveHistory)
        and not manager.commits_every_generation_step
    )
    if manager.spec_config is not None or (
        mode != KDAVerifyMode.INTERMEDIATE and not ordinary_replay
    ):
        raise ValueError("KDA compaction cannot move speculative replay or unknown history")
    if manager.draft_layer_ids or getattr(manager, "has_standalone_draft_cache", False):
        raise ValueError("KDA compaction does not support draft caches")


def build_kimi_fp4_layout(manager: KVCacheManagerV2) -> MLALayout:
    """Copy complete physical pages, including the page of the unfinished quantization tile."""
    from ....attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
    from ....attention.backends.fp4_mla.config import FP4_MLA_TOKENS_PER_BLOCK, HP_BLOCK_SIZE
    from ....modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from .mla import _MLAPlanes

    if isinstance(manager, KimiK3HybridCacheManager):
        check_kda_compaction(manager)
    elif not isinstance(manager, Fp4MlaKVCacheManagerV2):
        raise ValueError("Unknown NVFP4 MLA cache manager")
    layout = manager.fp4_mla_layout
    if (
        layout is None
        or layout.fp4_mla_context_only_cache
        or manager.is_draft
        or manager.max_total_draft_tokens
        or manager.draft_layer_ids
        or layout.fp4_mla_hp_pool_size != HP_BLOCK_SIZE
    ):
        raise ValueError("NVFP4 MLA compaction requires a decode cache without draft or rewind")
    tokens = manager.tokens_per_block
    if tokens != FP4_MLA_TOKENS_PER_BLOCK or tokens % HP_BLOCK_SIZE:
        raise ValueError("NVFP4 MLA compaction requires 128-token pages with aligned tail rings")
    if any(window is not None for window in manager.max_attention_window_vec or ()):
        raise ValueError("NVFP4 MLA compaction requires full attention pages")

    # K scales are swizzled, V scales span 16 tokens, and packed V is transposed.
    # Aligned moves preserve all three formats and the BF16 ring's position modulo 16.
    planes = _MLAPlanes(manager)
    expected = set()
    hp_layers = dict(
        zip(layout._cache_manager_layer_ids, layout._hp_manager_layer_ids, strict=True)
    )
    for layer in manager.pp_layers:
        local = manager.layer_offsets[layer]
        if manager.is_local_recurrent_layer(local):
            expected.update(((local, MambaRole.CONV_STATE), (local, MambaRole.SSM_STATE)))
            continue
        if (
            manager.num_kv_heads_per_layer[local] != 1
            or local not in manager.layer_to_pool_mapping_dict
        ):
            raise ValueError(f"Invalid NVFP4 MLA cache geometry at layer {layer}")
        roles = [Role.KEY]
        if local in hp_layers:
            roles.extend((Role.KEY_BLOCK_SCALE, Role.MLA_V_SCALE))
            if layout.mla_v_head_dim is not None:
                roles.append(Role.MLA_V_PACKED)
            hp = hp_layers[local]
            expected.add((hp, Role.MLA_HP_TAIL))
            planes.add(
                hp,
                Role.MLA_HP_TAIL,
                layout._hp_bytes_per_page(local),
                tokens_per_row=tokens,
                copy_partial_page=True,
                tail_tokens=HP_BLOCK_SIZE,
                pool=layout.get_fp4_mla_page_table_spec(layer).hp_pool_id,
            )
        elif local not in layout._fp8_mla_manager_layer_ids:
            raise ValueError(f"Unrecognized NVFP4 MLA layer {layer}")
        for role in roles:
            expected.add((local, role))
            planes.add(
                local,
                role,
                manager.get_layer_bytes_per_token(local, role) * tokens,
                tokens_per_row=tokens,
                copy_partial_page=True,
            )
    if manager._buffer_roles != expected:
        raise ValueError("Unsupported auxiliary buffers in NVFP4 MLA cache")
    return planes.layout(required_alignment=tokens, protected_tokens=HP_BLOCK_SIZE)

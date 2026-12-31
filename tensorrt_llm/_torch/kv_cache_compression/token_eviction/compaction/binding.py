# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve the policy's logical selections against the actual cache writers once per bind."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ....model_config import _get_kv_cache_layer_specs
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
from ....pyexecutor.resource_manager import cache_keeps_recurrent_state
from .dense_kv import DenseKVCompaction, KVLayout, build_dense_kv_layout
from .mla import MLAKVCompaction, build_mla_layout

if TYPE_CHECKING:
    from ...buffers import KVCCBuffers
    from ..manager import LayoutFamily, TokenEvictionManager


def _family(cache: KVCacheManagerV2) -> LayoutFamily:
    from ....attention.backends.fp4_mla.cache_manager import Fp4MlaKVCacheManagerV2
    from ....attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from ....attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from ....attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2
    from ....attention.backends.sparse.glm_kpool.cache_manager import Glm5NextCacheManager
    from ....modules.kimi_kda.cache_manager import KimiK3HybridCacheManager
    from ....pyexecutor.kv_cache.mamba_cache_manager.mamba_cache_manager_v2 import (
        MambaHybridCacheManagerV2,
    )

    if cache.enable_block_reuse:
        raise ValueError("Group eviction requires enable_block_reuse=False")
    # A cache subclass can add fields even if its primary K or KV shape is unchanged.
    if cache.kv_factor == 2 and type(cache) in (KVCacheManagerV2, MambaHybridCacheManagerV2):
        return "dense"
    if cache.kv_factor == 1 and (
        type(cache)
        in (
            KVCacheManagerV2,
            Fp4MlaKVCacheManagerV2,
            DSACacheManagerV2,
            Glm5NextCacheManager,
            DeepseekV4CacheManager,
            CSA2CacheManager,
        )
        or isinstance(cache, KimiK3HybridCacheManager)
    ):
        return "mla"
    raise ValueError(
        f"No group compaction for {type(cache).__name__} with KV factor {cache.kv_factor}"
    )


def find_vanilla_layer(*configs) -> int | None:
    """A layer may override the backend selected by its model."""
    from ....attention.backends import VanillaAttention

    for config in configs:
        for ref in getattr(config, "extra_attrs", {}).get("attn_layers", {}).values():
            layer = ref()
            name = getattr(layer, "attn_backend", None)
            if (name or "").upper() == "VANILLA" or isinstance(
                getattr(layer, "attn", None), VanillaAttention
            ):
                return layer.layer_idx
    return None


def resolve_attention_windows(model, text_config, specs) -> dict[int, int | None]:
    """Resolve per-layer overrides before falling back to the generic text configuration."""
    windows = {i: spec.attention_window for i, spec in enumerate(specs or ())}
    if getattr(text_config, "model_type", None) == "exaone_moe":
        from ....models.modeling_exaone_moe import get_exaone_attention_window

        n = text_config.num_hidden_layers
        total = n + len(getattr(text_config, "mtp_layer_types", None) or ())
        for i in range(total):
            windows[i] = get_exaone_attention_window(text_config, i, i >= n)

    config = getattr(model, "model_config", None)
    for ref in getattr(config, "extra_attrs", {}).get("attn_layers", {}).values():
        layer = ref()
        if hasattr(layer, "attention_window_size"):
            windows[layer.layer_idx] = layer.attention_window_size
        elif hasattr(layer, "sliding_window"):
            windows[layer.layer_idx] = layer.sliding_window

    # Modeling V2 GPT-OSS uses the same mask for prefill and decode.
    decoder = getattr(model, "model", None)
    sliding = getattr(decoder, "sliding", None)
    if isinstance(sliding, (list, tuple)) and hasattr(decoder, "window"):
        for i, enabled in enumerate(sliding):
            windows[i] = decoder.window if enabled else None
    return windows


def _dense_layout(cache: KVCacheManagerV2, model: object | None, granularity: int) -> KVLayout:
    config = getattr(model, "draft_config" if cache.is_draft else "model_config", None)
    pretrained = getattr(config, "pretrained_config", None)
    text = pretrained.get_text_config() if hasattr(pretrained, "get_text_config") else pretrained
    windows = resolve_attention_windows(
        None if cache.is_draft else model, text, _get_kv_cache_layer_specs(config)
    )
    if (getattr(config, "attn_backend", None) or "").upper() == "VANILLA" or find_vanilla_layer(
        config
    ) is not None:
        raise ValueError("Dense group eviction requires HND writers, got VANILLA")
    order = getattr(cache, "kv_layout", "HND")
    if order not in ("NHD", "HND"):
        raise ValueError(f"Unsupported dense KV writer layout {order}")
    layout = build_dense_kv_layout(
        cache,
        model_config=text,
        attention_windows=windows,
        writers=dict.fromkeys(cache.pp_layers, order),
        granularity=granularity,
    )
    for pool in layout.layer_pools:
        if (
            pool.dtype != torch.bfloat16
            or pool.shape[3] not in (32, 128)
            or pool.shape[3] != cache.tokens_per_block
            or pool.shape[4] not in (64, 128)
            or not pool.is_cuda
            or pool.device != cache._stream.device
        ):
            raise ValueError(
                "Dense group eviction requires CUDA BF16 KV, page size 32/128 and head size 64/128"
            )
    return layout


def bind_group_compaction(
    policy: TokenEvictionManager,
    buffers: KVCCBuffers,
    target: KVCacheManagerV2,
    draft: KVCacheManagerV2 | None,
    model: object | None,
) -> DenseKVCompaction | MLAKVCompaction:
    """Validate both caches before publishing history ownership or touching KV pages."""
    caps = policy.capabilities
    family = _family(target)
    if target.max_total_draft_tokens and not policy.supported_speculative_modes:
        raise ValueError("Policy does not support speculative decoding")
    if caps.layouts is not None and family not in caps.layouts:
        raise ValueError(f"Policy excludes {family} KV")
    managers = [target]
    if draft is not None:
        if (
            draft is target
            or _family(draft) != family
            or draft._stream.device != target._stream.device
        ):
            raise ValueError(
                "Target and draft need distinct caches in the same family on one device"
            )
        if cache_keeps_recurrent_state(target) or cache_keeps_recurrent_state(draft):
            raise ValueError("Hybrid eviction cannot compact a separate draft")
        managers.append(draft)
    if caps.selection != "shared" and (
        family == "mla" or draft is not None or target.draft_layer_ids
    ):
        raise ValueError("MLA and draft caches require shared selection")
    rows = 1
    if family == "dense":
        size = 1 if caps.granularity == "auto" else caps.granularity
        caches = [(c, _dense_layout(c, model, size)) for c in managers]
        layout = caches[0][1]
        if caps.selection != "shared":
            rows = layout.layer_pools[0].shape[2]
            if caps.selection == "per_layer_per_head":
                rows *= len(layout.dense_layers)
        mover = DenseKVCompaction
    else:
        caches = [(c, build_mla_layout(c, granularity=caps.granularity)) for c in managers]
        size = caches[0][1].required_alignment if caps.granularity == "auto" else caps.granularity
        mover = MLAKVCompaction
    width = max(1, target.max_seq_len // size)
    capacity = policy.max_requests_per_round
    limit = policy.max_keep_groups
    if (
        type(capacity) is not int
        or capacity <= 0
        or (limit is not None and (type(limit) is not int or limit <= 0))
    ):
        raise ValueError("Group eviction capacities must be positive integers")
    capacity = min(capacity, target.max_batch_size)
    width = min(width, limit) if limit is not None else width
    mover.reserve(buffers, caches, width, rows, capacity)
    buffers.reserve("kept_groups", (capacity * rows, width))
    buffers.allocate(target._stream.device)
    return mover(buffers, caches, buffers["kept_groups"])

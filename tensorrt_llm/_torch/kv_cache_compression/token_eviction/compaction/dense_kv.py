# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Bind dense KV storage and prepare per-request page tables and move ranges."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
    copy_batch_block_offsets_to_device,
)

from ....pyexecutor.config_utils import get_layer_attention_window
from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role, _check_page_table_is_gpu_addressable
from ...buffers import KVCCBuffers
from .batch import CompactionBatch, PageTable, check_granularity
from .dense_kv_kernels import build_compaction_params, compact, reserve_move_buffers

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


@dataclass(frozen=True)
class KVLayout:
    """Local cache pools and layer indices shared by scoring and compaction."""

    layer_pools: tuple[torch.Tensor, ...]
    layer_pool_ids: tuple[int, ...]
    dense_layers: tuple[int, ...]
    sliding_layers: dict[int, tuple[int, ...]] = field(default_factory=dict)
    global_layer_ids: tuple[int, ...] = ()
    granularity: int | None = None

    @property
    def protected_tokens(self) -> int:
        return max(self.sliding_layers, default=0) if self.granularity else 0

    @cached_property
    def move_groups(self) -> tuple[tuple[int | None, tuple[int, ...]], ...]:
        """Share the same layer order between pointer tables and native launches."""
        groups = {}
        for window, layers in ((None, self.dense_layers), *self.sliding_layers.items()):
            for layer in layers:
                pool = self.layer_pools[layer]
                key = window, self.layer_pool_ids[layer], pool.dtype, pool.device, pool.shape[1:]
                groups.setdefault(key, []).append(layer)
        return tuple((key[0], tuple(layers)) for key, layers in groups.items())


def build_dense_kv_layout(
    manager: KVCacheManagerV2,
    *,
    model_config: object | None = None,
    attention_windows: Mapping[int, int | None] | None = None,
    writers: Mapping[int, str | None] | None = None,
    granularity: int | None = None,
) -> KVLayout:
    """Map the global model configuration to local cache pools and attention layers."""
    check_granularity(granularity)
    if manager.kv_factor != 2:
        from ..manager import kv_layout_kind

        raise NotImplementedError(f"Unsupported KV layout: {kv_layout_kind(manager)}")
    # TODO: Map global positions to local rows before moving context-sharded caches.
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("Dense KV compaction requires a complete, unsharded token sequence")
    # TODO: Include host-resident tokens and both precision tiers in a single move.
    if manager._sparse_kv_offload is not None:
        raise ValueError("Dense KV compaction cannot move a host-backed sparse cache")
    if manager.mixed_precision_high_layers:
        raise ValueError("Dense KV compaction requires a single active cache representation")
    role = "draft" if manager.is_draft else "target"
    windows = manager.max_attention_window_vec
    if windows and len(windows) != len(manager.pp_layers):
        raise ValueError("KV retention windows must match the local layers")
    pools, pool_ids, layers, dense = [], [], [], []
    sliding: dict[int, list[int]] = {}
    for local, layer in enumerate(manager.pp_layers):
        if manager.is_local_recurrent_layer(local):
            continue
        if manager.get_layer_kv_factor(layer) != 2:
            raise ValueError(f"Dense KV compaction requires paired K/V pages at layer {layer}")
        if manager.has_buffer(local, Role.INDEX_KEY):
            raise ValueError("Dense KV compaction cannot leave a separate index behind")

        # Validate and reuse the writer's actual view. NHD can be head-major with one KV head.
        order = writers[layer] if writers is not None else "HND"
        pool = manager.get_buffers(layer, kv_layout=order or "HND")
        if pool is None or pool.ndim != 5 or pool.shape[1] != 2:
            raise ValueError(f"Expected paired K/V pages for {role} layer {layer}")
        if order == "NHD":
            pool = pool.transpose(2, 3)
        if not pool.is_contiguous() or (order is None and pool.shape[2] > 1):
            raise ValueError(
                f"Dense {role} KV needs HND storage at layer {layer}, got {order or 'unknown'}"
            )
        if pools and pool.shape[2] != pools[0].shape[2]:
            raise ValueError(f"Dense {role} KV layers require the same number of KV heads")

        pool_id = int(manager.layer_to_pool_mapping_dict[local])
        if (
            manager._use_per_layer_page_tables
            and manager.get_layer_page_index_scale(layer) != manager._index_scale_ints[pool_id]
        ):
            raise ValueError(f"Dense KV compaction needs a per-layer page table for layer {layer}")

        retained = windows[local] if windows else None
        if attention_windows is not None and layer in attention_windows:
            logical = attention_windows[layer]
        elif model_config is not None:
            logical = get_layer_attention_window(model_config, layer)
        else:
            logical = retained
        if retained is not None and (logical is None or retained < logical):
            raise ValueError(f"KV retention does not cover the attention window of layer {layer}")
        if logical is None:
            dense.append(len(pools))
        elif logical > 0:
            sliding.setdefault(logical, []).append(len(pools))
        else:
            raise ValueError(f"Invalid attention window {logical} for layer {layer}")
        pools.append(pool)
        pool_ids.append(pool_id)
        layers.append(int(layer))
    if not dense:
        raise ValueError("Dense KV compaction needs at least one full-attention layer")
    return KVLayout(
        tuple(pools),
        tuple(pool_ids),
        tuple(dense),
        {w: tuple(ids) for w, ids in sliding.items()},
        tuple(layers),
        granularity,
    )


@dataclass
class _DensePageTable(PageTable):
    """Expand slot IDs to the interleaved K/V page indices used by dense attention."""

    base_rows: torch.Tensor
    copy_indices: list[torch.Tensor]
    index_scales: torch.Tensor
    kv_offset: torch.Tensor

    def upload(
        self,
        batch: Sequence[EvictionRequest],
        destinations: Sequence[range],
        stream: torch.cuda.Stream,
    ) -> None:
        n = len(batch)
        if self.base_rows is not self.host_rows:
            copy_base_page_rows_to_device(self.host_rows, self.base_rows, n, stream.cuda_stream)
        copy_batch_block_offsets_to_device(
            self.base_rows,
            self.block_offsets,
            self.copy_indices[n],
            self.index_scales,
            self.kv_offset,
            stream.cuda_stream,
        )


class DenseKVCompaction(CompactionBatch):
    """Move selected positions in paired K/V pages. The caller owns the position rows."""

    @staticmethod
    def reserve(
        buffers: KVCCBuffers,
        caches: Sequence[tuple[KVCacheManagerV2, KVLayout]],
        keep_count: int,
        decision_rows: int,
        request_capacity: int,
    ) -> None:
        granularity = caches[0][1].granularity
        if any(layout.granularity != granularity for _, layout in caches):
            raise ValueError("Target and draft must use the same eviction granularity")
        size = granularity or 1
        token_capacity = keep_count * size + size - 1 + caches[0][1].protected_tokens
        shapes = CompactionBatch.reserve_batch(
            buffers,
            [cache for cache, _ in caches],
            tuple(caches[0][1].sliding_layers),
            token_capacity,
            decision_rows,
            request_capacity,
        )
        for index, (cache, local) in enumerate(caches):
            if index and local.sliding_layers:
                raise ValueError("Dense draft compaction requires full-attention layers")
            protected_tail_capacity = cache._generation_kv_capacity_headroom
            if cache.uses_device_page_table:
                buffers.reserve(("device_rows", index), shapes[index], alignment=16)
            host = not cache.uses_device_page_table
            buffers.reserve(("copy_indices", index), (request_capacity,), host=host)
            buffers.constant(("index_scales", index), cache.index_scales, host=host)
            buffers.constant(("kv_offset", index), cache.kv_offset, host=host)
            reserve_move_buffers(
                buffers,
                local,
                request_capacity,
                token_capacity,
                decision_rows,
                protected_tail_capacity,
                index,
            )

    def __init__(
        self,
        buffers: KVCCBuffers,
        caches: Sequence[tuple[KVCacheManagerV2, KVLayout]],
        kept_positions: torch.Tensor,
    ) -> None:
        """Build the mover once the policy and both caches have their final views."""
        target, self.layout = caches[0]
        super().__init__(
            buffers,
            kept_positions,
            tuple(self.layout.sliding_layers),
            self.layout.layer_pools[0].device,
            self.layout.granularity,
            self.layout.protected_tokens,
        )

        params = []
        for index, (cache, cache_layout) in enumerate(caches):
            offsets = buffers["block_offsets", index]
            host_rows = buffers["host_rows", index]
            indices = buffers["copy_indices", index]
            torch.arange(len(indices), device=indices.device, out=indices)
            base_rows = buffers.get(("device_rows", index), host_rows)
            if base_rows is host_rows:
                _check_page_table_is_gpu_addressable(host_rows=host_rows, copy_idx=indices)
            self.page_tables.append(
                _DensePageTable(
                    cache,
                    host_rows,
                    offsets,
                    base_rows,
                    [indices[:n] for n in range(len(indices) + 1)],
                    buffers["index_scales", index],
                    buffers["kv_offset", index],
                )
            )
            params.append(
                build_compaction_params(
                    cache_layout,
                    buffers=buffers,
                    cache_index=index,
                    block_offsets=offsets,
                    kept_ordinals=kept_positions,
                    selected_counts=self.selected_counts,
                    source_lengths=self.source_lengths,
                    dense_destination_bases=self.prefix_lengths,
                    dense_move_offsets=self.move_offsets[index],
                    protected_tail_capacity=cache._generation_kv_capacity_headroom,
                    protected_tokens=self.protected_tokens,
                    swa_move_offsets=self.swa_offsets if cache is target else None,
                    swa_destination_bases=self.swa_starts if cache is target else None,
                )
            )
        self._params = tuple(params)
        self.last_use.record(current_cuda_stream(kept_positions.device.index))

    def compact(self, request_count: int) -> None:
        """Apply the same retained positions to the target and any independent draft cache."""
        if self.granularity is not None:
            self._consume_batch(request_count)
        if request_count:
            compact(self._params, request_count)

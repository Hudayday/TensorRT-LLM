# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact MLA token rows, including their optional DSA index codes and scales."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole, PageIndexMode

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from ....pyexecutor.resource_manager import cache_keeps_recurrent_state
from ...buffers import KVCCBuffers
from .batch import CompactionBatch, PageTable
from .mla_kernels import compact_mla

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


class _Plane(NamedTuple):
    """A token field with a contiguous row in each slot. Strides count 32-bit words."""

    address: int
    slot_stride: int
    row_width: int
    pool: int


@dataclass(frozen=True)
class MLALayout:
    """The device fields of one KVCM binding, addressed by unscaled slot IDs."""

    manager: KVCacheManagerV2
    planes: tuple[_Plane, ...]
    slot_limits: tuple[int, ...]
    device: torch.device
    max_words: int


def build_mla_layout(manager: KVCacheManagerV2) -> MLALayout:
    """Bind token-addressable latent rows and only the index pages their layers own."""
    if manager.kv_factor != 1 or manager.max_beam_width != 1:
        raise ValueError("MLA compaction needs a single beam and a key-only cache")
    if cache_keeps_recurrent_state(manager):
        raise ValueError("MLA compaction does not manage recurrent state or replay")
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("MLA compaction requires an unsharded token sequence")
    if manager._sparse_kv_offload is not None or manager.mixed_precision_high_layers:
        raise ValueError("MLA compaction requires a single device-resident representation")
    if any(window is not None for window in manager.max_attention_window_vec or ()):
        raise ValueError("MLA compaction cannot move sliding-window pages")
    if manager.tokens_per_block != manager._ledger_tokens_per_block:
        raise ValueError("MLA compaction requires one slot per logical block")

    # One slot table can address several physical pools. SHARED bases include
    # the layer offset. Each role has its own scale, even within one layer.
    tokens = manager.tokens_per_block
    planes: list[_Plane] = []
    limits = [0] * manager.num_pools

    def add(local: int, role: DataRole, split: int = 0) -> None:
        pool = manager.layer_to_pool_mapping_dict[local]
        impl = manager.impl
        converter = impl.get_page_index_converter(local, role)
        scale = int(converter.scale)
        upper = int(impl.get_page_index_upper_bound(local, role))
        if int(converter.expansion) != 1 or scale <= 0 or upper <= 0:
            raise ValueError(f"Unsupported MLA page conversion at layer {local} for {role}")
        slots = (upper - 1) // scale + 1
        if limits[pool] and limits[pool] != slots:
            raise ValueError(f"Inconsistent MLA slot counts in pool {pool}")
        limits[pool] = slots
        address = int(impl.get_mem_pool_base_address(local, role, PageIndexMode.SHARED))
        stride = int(impl.get_page_stride(local, role))
        width = manager.get_layer_bytes_per_token(local, role)
        if not address or address % 4 or width <= 0 or width % 4 or stride != width * tokens:
            raise ValueError(f"Invalid MLA page geometry at layer {local} for {role}")
        step = stride * scale // 4
        if split:
            # DSA stores all the codes first, then all the scale words.
            if split % 4 or not 0 < split < width:
                raise ValueError("Invalid DSA index code width")
            planes.append(_Plane(address, step, split // 4, pool))
            address += tokens * split
            width -= split
        planes.append(_Plane(address, step, width // 4, pool))

    for layer in manager.pp_layers:
        local = manager.layer_offsets[layer]
        if (
            manager.is_local_recurrent_layer(local)
            or manager.get_layer_kv_factor(layer) != 1
            or manager.num_kv_heads_per_layer[local] != 1
            or not manager.has_buffer(local, Role.KEY)
            or local not in manager.layer_to_pool_mapping_dict
        ):
            raise ValueError(
                f"MLA compaction requires one shared latent per token at layer {layer}"
            )
        add(local, Role.KEY)
        if manager.has_buffer(local, Role.KEY_BLOCK_SCALE):
            add(local, Role.KEY_BLOCK_SCALE)
        if manager.has_buffer(local, Role.INDEX_KEY):
            from ....attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

            if not isinstance(manager, DSACacheManagerV2):
                raise ValueError("Unknown MLA index cache format")
            code_bytes = manager.index_head_dim // (2 if manager.use_fp4 else 1)
            add(local, Role.INDEX_KEY, code_bytes)

    if (
        not planes
        or not all(limits)
        or any(
            role not in (Role.KEY, Role.KEY_BLOCK_SCALE, Role.INDEX_KEY)
            for _, role in manager._buffer_roles
        )
    ):
        raise ValueError("Unsupported auxiliary state in MLA cache")
    return MLALayout(
        manager,
        tuple(planes),
        tuple(limits),
        manager._stream.device,
        max(p.row_width for p in planes),
    )


@dataclass
class _MLAPageTable(PageTable):
    layout: MLALayout
    planes: torch.Tensor
    is_draft: bool

    def upload(self, batch: Sequence[EvictionRequest], stream: torch.cuda.Stream) -> None:
        # Expanded attention tables can map an unassigned slot to zero. Validate
        # live raw IDs before the first write, ignoring padding beyond each tail.
        slots = self.host_rows.numpy()
        tokens = self.manager.tokens_per_block
        for row, item in enumerate(batch):
            tail = item.draft_tail_length if self.is_draft else item.target_tail_length
            blocks = (item.source_length + tail + tokens - 1) // tokens
            if blocks > slots.shape[-1]:
                raise ValueError("MLA source exceeds the page snapshot")
            for pool, limit in enumerate(self.layout.slot_limits):
                active = slots[pool, row, 0, :blocks]
                if blocks and (active.min() < 0 or active.max() >= limit):
                    raise ValueError("Invalid slot in live MLA page table")
        copy_base_page_rows_to_device(
            self.host_rows, self.block_offsets, len(batch), stream.cuda_stream
        )


class MLAKVCompaction(CompactionBatch):
    """Move one sorted int32 position row per request across all local MLA layers."""

    @staticmethod
    def reserve(
        buffers: KVCCBuffers,
        caches: Sequence[tuple[KVCacheManagerV2, MLALayout]],
        keep_count: int,
        decision_rows: int,
        request_capacity: int,
    ) -> None:
        if not caches or any(
            cache is not layout.manager or layout.device != caches[0][1].device
            for cache, layout in caches
        ):
            raise ValueError("MLA layouts must belong to the bound caches on one device")
        if decision_rows != 1:
            raise ValueError("MLA compaction requires one shared position row per request")
        CompactionBatch.reserve_batch(
            buffers, [cache for cache, _ in caches], (), keep_count, decision_rows, request_capacity
        )
        for index, (_, layout) in enumerate(caches):
            buffers.constant(("mla_planes", index), layout.planes, torch.int64)

    def __init__(
        self,
        buffers: KVCCBuffers,
        caches: Sequence[tuple[KVCacheManagerV2, MLALayout]],
        kept_positions: torch.Tensor,
    ) -> None:
        super().__init__(buffers, kept_positions, (), caches[0][1].device)
        if kept_positions.shape[0] != self.max_requests_per_round:
            raise ValueError("MLA compaction needs one row per request slot")
        self.kept_positions = kept_positions
        self._prepared = 0
        self._tables = tuple(
            _MLAPageTable(
                manager,
                buffers["host_rows", index],
                buffers["block_offsets", index],
                layout,
                buffers["mla_planes", index],
                bool(index),
            )
            for index, (manager, layout) in enumerate(caches)
        )
        self.page_tables.extend(self._tables)
        self.last_use.record(current_cuda_stream(kept_positions.device.index))

    def prepare_inputs(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: Sequence[range],
    ) -> None:
        """Protect the entire prompt even when its history has not been committed."""
        self._prepared = 0
        for item, destination in zip(batch, destinations, strict=True):
            if destination.start < item.request.py_prompt_len:
                raise ValueError("MLA compaction cannot shorten the prompt")
            if (item.draft_cache is not None) != (len(self._tables) == 2):
                raise ValueError("MLA draft reservation does not match the bound caches")
        super().prepare_inputs(batch, stream, destinations)
        self._prepared = len(batch)

    def compact(self, request_count: int) -> None:
        """Retain the selected decode positions, followed by each cache's protected tail."""
        if request_count != self._prepared:
            raise ValueError("MLA compaction requires the prepared request count")
        if not request_count:
            return
        self._prepared = 0
        for index, table in enumerate(self._tables):
            compact_mla(
                table.planes,
                table.block_offsets,
                self.kept_positions,
                self.source_lengths,
                self.prefix_lengths,
                self.selected_counts,
                self.move_offsets[index],
                table.manager.tokens_per_block,
                request_count,
                table.layout.max_words,
            )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compact MLA token rows, including their optional DSA index codes and scales."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

from tensorrt_llm._utils import current_cuda_stream
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_base_page_rows_to_device,
)
from tensorrt_llm.runtime.kv_cache_manager_v2 import DataRole, PageIndexMode

from ....pyexecutor.kv_cache.kv_cache_manager_v2 import Role
from ....pyexecutor.resource_manager import cache_keeps_recurrent_state
from ...buffers import KVCCBuffers
from .batch import CompactionBatch, PageTable, check_granularity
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
    tokens_per_row: int
    tail_tokens: int
    segment_rows: int
    segment_gap: int
    copy_partial_page: bool


@dataclass(frozen=True)
class MLALayout:
    """The device fields of one KVCM binding, addressed by unscaled slot IDs."""

    manager: KVCacheManagerV2
    planes: tuple[_Plane, ...]
    slot_limits: tuple[int, ...]
    device: torch.device
    required_alignment: int = 1
    protected_tokens: int = 0
    granularity: int | None = None


class _MLAPlanes:
    """Resolve one KVCM slot and byte layout per token field at bind time."""

    def __init__(self, manager: KVCacheManagerV2) -> None:
        self.manager = manager
        self.planes: list[_Plane] = []
        self.limits = [0] * manager.num_pools

    def add(
        self,
        local: int,
        role: DataRole,
        width: int,
        *,
        split: int = 0,
        split_group: int = 1,
        segment_rows: int = 0,
        copy_partial_page: bool = False,
        tokens_per_row: int = 1,
        tail_tokens: int = 0,
        pool: int | None = None,
    ) -> None:
        """Bind a role with width bytes per stored row, optionally split into two regions."""
        manager = self.manager
        if pool is None:
            pool = manager.layer_to_pool_mapping_dict[local]
        if tokens_per_row <= 0 or manager.tokens_per_block % tokens_per_row:
            raise ValueError("MLA page must contain a whole number of storage rows")
        rows = manager.tokens_per_block // tokens_per_row
        impl = manager.impl
        converter = impl.get_page_index_converter(local, role)
        scale = int(converter.scale)
        upper = int(impl.get_page_index_upper_bound(local, role))
        if int(converter.expansion) != 1 or scale <= 0 or upper <= 0:
            raise ValueError(f"Unsupported MLA page conversion at layer {local} for {role}")
        slots = (upper - 1) // scale + 1
        if self.limits[pool] and self.limits[pool] != slots:
            raise ValueError(f"Inconsistent MLA slot counts in pool {pool}")
        self.limits[pool] = slots
        # The shared pointer already includes the layer offset.
        address = int(impl.get_mem_pool_base_address(local, role, PageIndexMode.SHARED))
        stride = int(impl.get_page_stride(local, role))
        if not address or address % 4 or width <= 0 or width % 4 or stride != width * rows:
            raise ValueError(f"Invalid MLA page geometry at layer {local} for {role}")
        step = stride * scale // 4
        if copy_partial_page and (rows != 1 or split):
            raise ValueError("Partial page copies need one opaque row per page")
        # Each segment stores all data rows followed by all scale rows.
        # Each plane skips the other field before it reads the next segment.
        segment = segment_rows or rows
        if segment <= 0 or rows % segment or (segment_rows and not split):
            raise ValueError("Invalid MLA segment size")
        if split:
            if split % 4 or not 0 < split < width or split_group <= 0 or segment % split_group:
                raise ValueError("Invalid index code width")
            self.planes.append(
                _Plane(
                    address,
                    step,
                    split * split_group // 4,
                    pool,
                    tokens_per_row * split_group,
                    tail_tokens,
                    segment // split_group,
                    segment * (width - split) // 4 if segment < rows else 0,
                    False,
                )
            )
            address += segment * split
            width -= split
        self.planes.append(
            _Plane(
                address,
                step,
                width // 4,
                pool,
                tokens_per_row,
                tail_tokens,
                segment,
                segment * split // 4 if segment < rows else 0,
                copy_partial_page,
            )
        )

    def layout(self, required_alignment: int = 1, protected_tokens: int = 0) -> MLALayout:
        if not self.planes:
            raise ValueError("MLA compaction requires a local attention layer")
        for plane in self.planes:
            if (
                required_alignment % plane.tokens_per_row
                or not 0 <= plane.tail_tokens <= protected_tokens
            ):
                raise ValueError("Incompatible MLA group size or protected window")
            if plane.tail_tokens and plane.tokens_per_row != 1 and not plane.copy_partial_page:
                raise ValueError("Sliding MLA state must use token units")
        return MLALayout(
            self.manager,
            tuple(self.planes),
            tuple(self.limits),
            self.manager._stream.device,
            required_alignment,
            protected_tokens,
        )


def build_mla_layout(
    manager: KVCacheManagerV2, *, granularity: int | Literal["auto"] | None = None
) -> MLALayout:
    """Bind all token fields. Group widths count tokens in the uncompressed input."""
    from ....attention.backends.sparse.csa2.cache_manager import CSA2CacheManager
    from ....attention.backends.sparse.deepseek_v4.cache_manager import DeepseekV4CacheManager
    from ....attention.backends.sparse.glm_kpool.cache_manager import Glm5NextCacheManager

    if manager.kv_factor != 1 or manager.max_beam_width != 1:
        raise ValueError("MLA compaction needs a single beam and a key-only cache")
    if manager.mapping.cp_size > 1 or manager.mapping.helix_repurposed_cp_size > 1:
        raise ValueError("MLA compaction requires an unsharded token sequence")
    if manager._sparse_kv_offload is not None or getattr(
        manager, "_enable_kv_cache_offload", False
    ):
        raise ValueError("MLA compaction requires device-resident pages without sparse offload")
    if manager.mixed_precision_high_layers:
        raise ValueError("MLA compaction cannot move mixed precision tiers")
    if manager.tokens_per_block != manager._ledger_tokens_per_block:
        raise ValueError("MLA compaction requires one slot per logical block")
    if isinstance(manager, CSA2CacheManager):
        from .csa2 import build_csa2_layout

        layout = build_csa2_layout(manager)
    elif isinstance(manager, DeepseekV4CacheManager):
        from .deepseek_v4 import build_deepseek_v4_layout

        layout = build_deepseek_v4_layout(manager)
    elif isinstance(manager, Glm5NextCacheManager):
        from .glm_kpool import build_glm_kpool_layout

        layout = build_glm_kpool_layout(manager)
    elif getattr(manager, "fp4_mla_layout", None) is not None:
        from .kimi import build_kimi_fp4_layout

        layout = build_kimi_fp4_layout(manager)
    else:
        layout = _token_layout(manager)
    if granularity == "auto":
        granularity = layout.required_alignment
    check_granularity(granularity, layout.required_alignment)
    return replace(layout, granularity=granularity)


def _token_layout(manager: KVCacheManagerV2) -> MLALayout:
    hybrid = cache_keeps_recurrent_state(manager)
    if hybrid:
        from .kimi import is_kimi_mla

        if not is_kimi_mla(manager):
            raise ValueError("MLA compaction does not manage unknown recurrent state or replay")
    if any(window is not None for window in manager.max_attention_window_vec or ()):
        raise ValueError("MLA compaction cannot move sliding-window pages")
    planes = _MLAPlanes(manager)
    for layer in manager.pp_layers:
        local = manager.layer_offsets[layer]
        if hybrid and manager.is_local_recurrent_layer(local):
            continue
        if (
            manager.get_layer_kv_factor(layer) != 1
            or manager.num_kv_heads_per_layer[local] != 1
            or not manager.has_buffer(local, Role.KEY)
            or local not in manager.layer_to_pool_mapping_dict
        ):
            raise ValueError(
                f"MLA compaction requires one shared latent per token at layer {layer}"
            )
        planes.add(local, Role.KEY, manager.get_layer_bytes_per_token(local, Role.KEY))
        if manager.has_buffer(local, Role.KEY_BLOCK_SCALE):
            planes.add(
                local,
                Role.KEY_BLOCK_SCALE,
                manager.get_layer_bytes_per_token(local, Role.KEY_BLOCK_SCALE),
            )
        if manager.has_buffer(local, Role.INDEX_KEY):
            from ....attention.backends.sparse.dsa.cache_manager import DSACacheManagerV2

            width = manager.get_layer_bytes_per_token(local, Role.INDEX_KEY)
            if isinstance(manager, DSACacheManagerV2):
                code_bytes = manager.index_head_dim // (2 if manager.use_fp4 else 1)
            elif hybrid and width in (68, 132):
                # Both Kimi encodings have one scale word per 128 channels.
                code_bytes = width - 4
            else:
                raise ValueError("Unknown MLA index cache format")
            planes.add(local, Role.INDEX_KEY, width, split=code_bytes)
    if not hybrid and (
        not all(planes.limits)
        or any(
            role not in (Role.KEY, Role.KEY_BLOCK_SCALE, Role.INDEX_KEY)
            for _, role in manager._buffer_roles
        )
    ):
        raise ValueError("Unsupported auxiliary state in MLA cache")
    return planes.layout()


@dataclass
class _MLAPageTable(PageTable):
    layout: MLALayout
    planes: torch.Tensor
    is_draft: bool
    windows: tuple[tuple[int, int, int], ...]
    max_words: int

    def upload(
        self,
        batch: Sequence[EvictionRequest],
        destinations: Sequence[range],
        stream: torch.cuda.Stream,
    ) -> None:
        # Expanded attention tables can map an unassigned slot to zero. Validate
        # live raw IDs before the first write, ignoring padding beyond each tail.
        slots = self.host_rows.numpy()
        tokens = self.manager.tokens_per_block
        for row, item in enumerate(batch):
            if self.layout.granularity and destinations[row].stop == item.source_length:
                continue
            tail = item.draft_tail_length if self.is_draft else item.target_tail_length
            blocks = (item.source_length + tail + tokens - 1) // tokens
            if blocks > slots.shape[-1]:
                raise ValueError("MLA source exceeds the page snapshot")
            for pool, limit, window in self.windows:
                # A sliding pool may already have released older blocks.
                for end in (
                    (item.source_length, destinations[row].stop)
                    if window
                    else (item.source_length,)
                ):
                    start = max(0, end - window) if window else 0
                    active = slots[
                        pool, row, 0, start // tokens : (end + tail + tokens - 1) // tokens
                    ]
                    if active.size and (active.min() < 0 or active.max() >= limit):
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
        if any(layout.granularity != caches[0][1].granularity for _, layout in caches):
            raise ValueError("Target and draft must use the same eviction granularity")
        if len(caches) > 1 and any(
            layout.protected_tokens or cache_keeps_recurrent_state(cache)
            for cache, layout in caches
        ):
            raise ValueError(
                "Windowed or recurrent MLA compaction does not support a separate draft"
            )
        if decision_rows != 1:
            raise ValueError("MLA compaction requires one shared position row per request")
        size = caches[0][1].granularity or 1
        protected = max(layout.protected_tokens for _, layout in caches)
        CompactionBatch.reserve_batch(
            buffers,
            [cache for cache, _ in caches],
            (),
            keep_count * size + size - 1 + protected,
            decision_rows,
            request_capacity,
        )
        for index, (_, layout) in enumerate(caches):
            buffers.constant(("mla_planes", index), layout.planes, torch.int64)

    def __init__(
        self,
        buffers: KVCCBuffers,
        caches: Sequence[tuple[KVCacheManagerV2, MLALayout]],
        kept_positions: torch.Tensor,
    ) -> None:
        super().__init__(
            buffers,
            kept_positions,
            (),
            caches[0][1].device,
            caches[0][1].granularity,
            max(layout.protected_tokens for _, layout in caches),
        )
        if kept_positions.shape[0] != self.max_requests_per_round:
            raise ValueError("MLA compaction needs one row per request slot")
        self._tables = tuple(
            _MLAPageTable(
                manager,
                buffers["host_rows", index],
                buffers["block_offsets", index],
                layout,
                buffers["mla_planes", index],
                bool(index),
                tuple(
                    sorted(
                        {(p.pool, layout.slot_limits[p.pool], p.tail_tokens) for p in layout.planes}
                    )
                ),
                max(p.row_width for p in layout.planes),
            )
            for index, (manager, layout) in enumerate(caches)
        )
        self.page_tables.extend(self._tables)
        self.last_use.record(current_cuda_stream(kept_positions.device.index))

    def _stage(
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
        super()._stage(batch, stream, destinations)

    def compact(self, request_count: int) -> None:
        """Retain the selected decode positions, followed by each cache's protected tail."""
        self._consume_batch(request_count)
        if not request_count:
            return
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
                table.max_words,
                self.granularity,
                self.protected_tokens,
            )

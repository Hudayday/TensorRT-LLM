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

"""Common batch metadata, ordering and page snapshots for token eviction."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum, auto
from operator import index as integer_index
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import CUASSERT, cudart

from ....host_completion import host_completion_event
from ...buffers import KVCCBuffers

if TYPE_CHECKING:
    from ....pyexecutor.kv_cache.kv_cache_manager_v2 import KVCacheManagerV2
    from ..manager import EvictionRequest


def check_granularity(granularity: int | None, alignment: int = 1) -> None:
    """An omitted granularity preserves the absolute token API on single-row layouts."""
    if granularity is None and alignment == 1:
        return
    if (
        type(granularity) is not int
        or granularity <= 0
        or granularity >= 2**31
        or granularity % alignment
    ):
        raise ValueError(f"Eviction granularity must be a positive int32 multiple of {alignment}")


@dataclass(frozen=True)
class GroupRange:
    """Full candidate groups in current physical KV order. IDs are relative to start."""

    start: int
    count: int
    granularity: int

    @property
    def stop(self) -> int:
        return self.start + self.count * self.granularity


@dataclass
class PageTable(ABC):
    """Snapshot the KVCM slot IDs before the next scheduler pass can change them."""

    manager: KVCacheManagerV2
    host_rows: torch.Tensor
    block_offsets: torch.Tensor

    @abstractmethod
    def upload(
        self,
        batch: Sequence[EvictionRequest],
        destinations: Sequence[range],
        stream: torch.cuda.Stream,
    ) -> None:
        raise NotImplementedError


class _MetadataRow(IntEnum):
    """Shared row order for the host and device compaction metadata."""

    LOGICAL_LENGTH = 0
    SOURCE_LENGTH = auto()
    PREFIX_LENGTH = auto()
    SELECTED_COUNT = auto()
    DENSE_OFFSETS = auto()
    DRAFT_OFFSETS = auto()


_LENGTHS = slice(_MetadataRow.LOGICAL_LENGTH, _MetadataRow.DENSE_OFFSETS)
# Each distinct sliding window adds one cumulative offset row and one destination row.
_SLIDING_ROWS = slice(len(_MetadataRow), None)


class CompactionBatch:
    """Stage the same confirmed prefix, retained interval and protected tails for all layouts."""

    @staticmethod
    def reserve_batch(
        buffers: KVCCBuffers,
        managers: Sequence[KVCacheManagerV2],
        windows: tuple[int, ...],
        keep_count: int,
        decision_rows: int,
        request_capacity: int,
    ) -> list[tuple[int, int, int, int]]:
        if len(managers) not in (1, 2):
            raise ValueError("Expected a target cache and at most one draft cache")
        target = managers[0]
        if not 0 < request_capacity <= target.max_batch_size:
            raise ValueError("Invalid number of requests per compaction round")
        if (
            min(decision_rows, keep_count) <= 0
            or request_capacity * decision_rows * keep_count >= 2**31
        ):
            raise ValueError("Selected position rows must fit the positive int32 range")
        shape = (len(_MetadataRow) + 2 * len(windows), request_capacity + 1)
        buffers.reserve("move_metadata_device", shape)
        buffers.reserve("move_metadata_host", shape, host=True)
        table_shapes = []
        for index, cache in enumerate(managers):
            protected_tail_capacity = cache._generation_kv_capacity_headroom
            if request_capacity * (max((keep_count, *windows)) + protected_tail_capacity) >= 2**31:
                raise ValueError("KV compaction offsets exceed the int32 range")
            # Completion reservations can shorten max_seq_len after KVCM sized the live table.
            blocks_per_request = min(
                cache.max_blocks_per_seq, cache._get_max_blocks_per_seq(cache.max_seq_len)
            )
            if blocks_per_request <= 0:
                raise ValueError("KV compaction needs a nonempty page table")
            table_shape = (cache.num_pools, request_capacity, 2, blocks_per_request)
            table_shapes.append(table_shape)
            # The native page-table copy reads and writes int4, including mapped host rows.
            buffers.reserve(("block_offsets", index), table_shape, alignment=16)
            buffers.reserve(("host_rows", index), table_shape, host=True, alignment=16)
        return table_shapes

    def __init__(
        self,
        buffers: KVCCBuffers,
        kept_positions: torch.Tensor,
        windows: tuple[int, ...],
        device: torch.device,
        granularity: int | None = None,
        protected_tokens: int = 0,
    ) -> None:
        self.granularity = granularity
        self.protected_tokens = protected_tokens
        self._prepared = 0
        self.swa_windows = windows
        request_capacity = buffers["move_metadata_device"].shape[1] - 1
        if kept_positions.ndim != 2 or kept_positions.device != device:
            raise ValueError("Position rows must be a matrix on the KV device")
        if kept_positions.dtype != torch.int32 or not kept_positions.is_contiguous():
            raise ValueError("Expected contiguous int32 position rows")
        self.kept_positions = kept_positions
        self.position_capacity = kept_positions.shape[1]
        self.max_requests_per_round = request_capacity
        self.metadata_device = rows = buffers["move_metadata_device"].zero_()
        self.metadata_host = buffers["move_metadata_host"].zero_()
        self.metadata_host_np = self.metadata_host.numpy()
        self.logical_lengths = rows[_MetadataRow.LOGICAL_LENGTH, :request_capacity]
        self.source_lengths = rows[_MetadataRow.SOURCE_LENGTH, :request_capacity]
        self.prefix_lengths = rows[_MetadataRow.PREFIX_LENGTH, :request_capacity]
        self.selected_counts = rows[_MetadataRow.SELECTED_COUNT, :request_capacity]
        self.move_offsets = (rows[_MetadataRow.DENSE_OFFSETS], rows[_MetadataRow.DRAFT_OFFSETS])
        self.page_tables: list[PageTable] = []
        self.block_offsets = buffers["block_offsets", 0]
        self.swa_offsets, self.swa_starts = rows[_SLIDING_ROWS].view(
            2, len(self.swa_windows), request_capacity + 1
        )
        self.last_use = torch.cuda.Event()
        self.host_copy_done = host_completion_event("fence")

    def groups(self, item: EvictionRequest) -> GroupRange:
        """Protect partial boundary groups, committed history and the required recent window."""
        size = self.granularity
        if size is None:
            raise ValueError("Declare granularity when building a grouped layout")
        if item.request.py_num_compressed_tokens % size:
            raise ValueError("Past eviction does not preserve the group alignment")
        first = max(item.request.py_prompt_len, item.target_cache.history_length)
        if item.draft_cache is not None:
            first = max(first, item.draft_cache.history_length)
        start = (first + size - 1) // size * size
        stop = (item.source_length - self.protected_tokens) // size * size
        if stop <= start:
            return GroupRange(item.source_length, 0, size)
        return GroupRange(start, (stop - start) // size, size)

    def prepare_groups(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        keep_counts: Sequence[int],
    ) -> list[range]:
        """Prepare relative group IDs. Return token destinations for commit_eviction.

        Supply one host count per request. All decision rows of the request keep
        that count. The mover appends protected rows after the selected groups.
        """
        self._prepared = 0
        destinations = []
        for item, count in zip(batch, keep_counts, strict=True):
            groups = self.groups(item)
            if isinstance(count, (bool, torch.Tensor)):
                raise ValueError("Group counts must be host integers")
            count = integer_index(count)
            if not 0 <= count <= min(groups.count, self.position_capacity):
                raise ValueError(f"Invalid keep count {count} for {groups.count} eligible groups")
            dropped = (groups.count - count) * groups.granularity
            destinations.append(range(groups.start, item.source_length - dropped))
        self._stage(batch, stream, destinations)
        return destinations

    def prepare_inputs(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: Sequence[range],
    ) -> None:
        """Prepare absolute token positions for an ungrouped layout."""
        self._prepared = 0
        if self.granularity is not None:
            raise ValueError("Use prepare_groups with relative group IDs on grouped layouts")
        self._stage(batch, stream, destinations)

    def _stage(
        self,
        batch: Sequence[EvictionRequest],
        stream: torch.cuda.Stream,
        destinations: Sequence[range],
    ) -> None:
        """Stage one [prefix, retained length) interval per request, excluding reservations."""
        self._prepared = 0
        if not batch and not destinations:
            return
        if len(batch) > self.max_requests_per_round:
            raise ValueError("Request count exceeds compaction capacity")
        # CUDA stream waits cannot stop the CPU from overwriting a pinned row.
        self.host_copy_done.synchronize()
        host = self.metadata_host_np
        logical = host[_MetadataRow.LOGICAL_LENGTH]
        sources = host[_MetadataRow.SOURCE_LENGTH]
        prefixes = host[_MetadataRow.PREFIX_LENGTH]
        counts = host[_MetadataRow.SELECTED_COUNT]
        dense_offsets = host[_MetadataRow.DENSE_OFFSETS]
        swa_offsets, swa_starts = host[_SLIDING_ROWS].reshape(
            2, len(self.swa_windows), host.shape[1]
        )
        draft_offsets = host[_MetadataRow.DRAFT_OFFSETS]
        ids = []
        selected_total = tail_total = draft_tail_total = 0
        for i, (item, destination) in enumerate(zip(batch, destinations, strict=True)):
            if (item.draft_cache is not None) != (len(self.page_tables) == 2):
                raise ValueError("Draft reservation does not match the bound caches")
            start, end = destination.start, destination.stop
            count = end - start
            if destination.step != 1 or not 0 <= start <= end <= item.source_length:
                raise ValueError(
                    f"Invalid KV destination {destination} for source length {item.source_length}"
                )
            if self.granularity is None and count > self.position_capacity:
                raise ValueError(f"Selection of {count} exceeds row width {self.position_capacity}")
            # The first write, including any moved tail, must follow committed history.
            history = item.target_cache.history_length
            if start < history or (
                item.draft_cache is not None and start < item.draft_cache.history_length
            ):
                raise ValueError("KV compaction would overwrite committed history")
            ids.append(item.request.py_request_id)
            logical[i] = item.logical_length
            sources[i], prefixes[i], counts[i] = item.source_length, start, count
            selected_total += count
            tail_total += item.target_tail_length
            dense_offsets[i + 1] = selected_total + tail_total
            for group, window in enumerate(self.swa_windows):
                if self.granularity and end == item.source_length:
                    swa_offsets[group, i + 1] = swa_offsets[group, i]
                    swa_starts[group, i] = 0
                    continue
                if end - window < history:
                    raise ValueError("Sliding window would overwrite committed history")
                swa_offsets[group, i + 1] = swa_offsets[group, i] + window + item.target_tail_length
                swa_starts[group, i] = end - window
            if item.draft_cache is not None:
                draft_tail_total += item.draft_tail_length
                draft_offsets[i + 1] = selected_total + draft_tail_total
        n = len(batch)
        # Native copy launches cover the full capacity. Padded requests have zero moves.
        if n < len(self.source_lengths):
            host[_LENGTHS, n:] = 0
            offsets = host[_MetadataRow.DENSE_OFFSETS : len(_MetadataRow) + len(self.swa_windows)]
            offsets[:, n + 1 :] = offsets[:, n : n + 1]
            swa_starts[:, n:] = 0

        try:
            for table in self.page_tables:
                cache = table.manager
                # Overlap can update the live table before the GPU consumes it.
                cache.index_mapper.gather_k_block_offsets(
                    cache.host_kv_cache_block_offsets,
                    table.host_rows,
                    ids,
                    table.block_offsets.shape[-1],
                )
                table.upload(batch, destinations, stream)
            CUASSERT(
                cudart.cudaMemcpyAsync(
                    self.metadata_device.data_ptr(),
                    self.metadata_host.data_ptr(),
                    self.metadata_host.nbytes,
                    cudart.cudaMemcpyKind.cudaMemcpyHostToDevice,
                    stream.cuda_stream,
                )
            )
        finally:
            self.host_copy_done.record(stream)
        self._prepared = n

    def _consume_batch(self, request_count: int) -> None:
        if request_count != self._prepared:
            raise ValueError("Compaction requires the prepared request count")
        self._prepared = 0

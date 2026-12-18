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

"""Select and compact confirmed KV tokens on request from a compression policy."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import triton

from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import (
    KVCacheManagerV2,
    _check_page_table_is_gpu_addressable,
)
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.bindings.internal.batch_manager.kv_cache_manager_v2_utils import (
    copy_batch_block_offsets_to_device,
)
from tensorrt_llm.logger import logger

from ...distributed import allgather
from ...distributed.communicator import Distributed
from ...modules.top_k import TopK, TopKImplementation
from ...pyexecutor import device_copy
from ...pyexecutor.resource_manager import KVCacheCompressionManager
from ..buffers import CompressionBuffers
from .compaction import build_compaction_params, compact
from .selection import fold_union_ranks, settle_ties

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping
    from tensorrt_llm.runtime.kv_cache_manager_v2 import _KVCache

    from ...pyexecutor.llm_request import LlmRequest


class _EvictionRequest(NamedTuple):
    """One due request and the cache state needed by its eviction round."""

    request: LlmRequest
    target_cache: _KVCache
    draft_cache: _KVCache | None
    source_length: int
    target_tail_length: int


_BLOCK_OFFSET_ALIGNMENT = 4


def _allocate_block_offset_snapshot(
    manager: KVCacheManagerV2,
    anchor_pool: torch.Tensor,
    *,
    request_capacity: int,
    token_capacity: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate the bounded V2 page-table snapshot used by an eviction round."""
    required_blocks = triton.cdiv(token_capacity, int(manager.tokens_per_block))
    staged_blocks = min(
        triton.cdiv(required_blocks, _BLOCK_OFFSET_ALIGNMENT) * _BLOCK_OFFSET_ALIGNMENT,
        int(manager.max_blocks_per_seq),
    )
    snapshot_shape = (int(manager.num_pools), request_capacity, 2, staged_blocks)
    block_offsets_host = torch.empty(
        snapshot_shape, dtype=torch.int32, device="cpu", pin_memory=prefer_pinned()
    )
    if not manager.uses_device_page_table:
        _check_page_table_is_gpu_addressable(host_rows=block_offsets_host)
    block_offsets_device = torch.empty(snapshot_shape, dtype=torch.int32, device=anchor_pool.device)
    return block_offsets_host, block_offsets_device


class TokenEvictionManager(KVCacheCompressionManager):
    """Keep the prompt, a fixed budget of decode tokens and the in-flight tail.

    Host selectors return ascending positions. Device selectors write absolute cache
    positions into the resident int32 rows before compaction.
    """

    budget: int
    _selection_width_capacity: int
    _score_scratch: torch.Tensor | None = None
    _batch_workspace_attempts = 0
    _batch_workspace_ooms = 0
    _host_indices: np.ndarray | None = None
    _compaction_done_event: torch.cuda.Event | None = None
    _union_tp_mapping: Mapping | None = None

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManagerV2 | None = None,
    ) -> None:
        """Finalize state whose geometry is owned by the constructed KVCMs."""
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        self._num_extra_kv_tokens = int(kv_cache_manager.num_extra_kv_tokens)
        self._overlap_tail_length = 1 + int(kv_cache_manager._kv_reserve_draft_tokens)
        self._protected_tail_capacity = self._num_extra_kv_tokens + self._overlap_tail_length
        self._draft_protected_tail_capacity = 0
        if draft_kv_cache_manager is not None:
            self._draft_protected_tail_capacity = (
                int(draft_kv_cache_manager.num_extra_kv_tokens)
                + int(draft_kv_cache_manager._kv_reserve_draft_tokens)
                + 1
            )
        max_tail_capacity = max(
            self._protected_tail_capacity,
            self._draft_protected_tail_capacity,
        )
        if int(kv_cache_manager.max_batch_size) * (self.budget + max_tail_capacity) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        self._global_layers = [int(layer) for layer in kv_cache_manager.pp_layers]
        (
            self._dense_layers,
            self._swa_layers,
            self._swa_window,
        ) = self._resolve_attention_layers()
        self._initialize_eviction_state()

    def _resolve_attention_layers(self) -> tuple[list[int], list[int], int | None]:
        return list(range(len(self._global_layers))), [], None

    def _initialize_eviction_state(self) -> None:
        """Bind both layouts before any selector captures cache pointers."""
        self._target_layout = self._create_kv_layout()
        self._draft_layout = (
            self._create_kv_layout(draft=True) if self.has_independent_draft_kv_cache else None
        )
        dense_layer = self._target_layout["dense_layers"][0]
        anchor_pool = self._target_layout["layer_pools"][dense_layer]
        self.round_buffers = CompressionBuffers(
            int(self.kv_cache_manager.max_batch_size), anchor_pool.device
        )
        self._bind_selector(anchor_pool)

    def _bind_selector(self, anchor_pool: torch.Tensor) -> None:
        """Pack fixed positions with the existing length upload."""
        self._allocate_round_metadata(host_indices=True)
        self._bind_compaction()

    def _allocate_round_metadata(self, *, host_indices: bool = False) -> None:
        """Bind six rows for lengths and offsets. Only host policies upload positions."""
        device = self.round_buffers.device
        request_capacity = self.round_buffers.capacity
        row_count = 6
        if host_indices:
            row_count += self.budget + int(self._swa_window is not None)
        self._request_metadata_host = torch.empty(
            (row_count, request_capacity + 1),
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._request_metadata_host_np = self._request_metadata_host.numpy()
        self._identity_copy_indices_host = torch.arange(
            request_capacity,
            dtype=torch.int32,
            device="cpu",
            pin_memory=prefer_pinned(),
        )
        self._request_metadata_device = torch.zeros(
            (row_count, request_capacity + 1), dtype=torch.int32, device=device
        )
        self._logical_source_lengths_device = self._request_metadata_device[0, :request_capacity]
        self._source_lengths_device = self._request_metadata_device[1, :request_capacity]
        self._prompt_lengths_device = self._request_metadata_device[2, :request_capacity]
        self._dense_move_offsets_device = self._request_metadata_device[3]
        self._swa_move_offsets_device = self._request_metadata_device[4]
        self._draft_move_offsets_device = self._request_metadata_device[5]

        self._swa_destination_bases = None
        if host_indices:
            # The offset rows have one extra column. Leave its equivalent final row unused.
            indices = slice(6, 6 + self.budget)
            self._host_indices = self._request_metadata_host_np[indices].reshape(-1, self.budget)[
                :-1
            ]
            self._kept_ordinal_rows = self._request_metadata_device[indices].view(-1, self.budget)[
                :-1
            ]
            if self._swa_window is not None:
                self._swa_destination_bases = self._request_metadata_device[-1, :request_capacity]
        elif self._swa_window is not None:
            self._swa_destination_bases = self.round_buffers.allocate(dtype=torch.int32)
        self._swa_rebase_delta = (
            self.budget - self._swa_window if self._swa_window is not None else 0
        )
        self._staging_reuse_event = torch.cuda.Event()
        self._staging_reuse_event.record(torch.cuda.current_stream(device))
        self._compaction_done_event = torch.cuda.Event()

    def shutdown(self) -> None:
        # The allocator cannot see CUDA copies that use raw host addresses.
        if self._compaction_done_event is not None:
            self._compaction_done_event.synchronize()
        super().shutdown()

    def _bind_compaction(self) -> None:
        dense_layer = self._target_layout["dense_layers"][0]
        anchor_pool = self._target_layout["layer_pools"][dense_layer]
        request_capacity = self.round_buffers.capacity
        block_offsets_host, block_offsets_device = _allocate_block_offset_snapshot(
            self.kv_cache_manager,
            anchor_pool,
            request_capacity=request_capacity,
            token_capacity=int(self.kv_cache_manager.max_seq_len) + self._protected_tail_capacity,
        )
        draft_block_offsets_host = None
        draft_block_offsets_device = None
        if self._draft_layout is not None:
            draft_anchor_pool = self._draft_layout["layer_pools"][0]
            draft_block_offsets_host, draft_block_offsets_device = _allocate_block_offset_snapshot(
                self.draft_kv_cache_manager,
                draft_anchor_pool,
                request_capacity=request_capacity,
                token_capacity=int(self.draft_kv_cache_manager.max_seq_len)
                + self._draft_protected_tail_capacity,
            )

        compaction_params = [
            build_compaction_params(
                self._target_layout,
                block_offsets=block_offsets_device,
                kept_ordinals=self._kept_ordinal_rows,
                source_lengths=self._source_lengths_device,
                dense_destination_bases=self._prompt_lengths_device,
                dense_move_offsets=self._dense_move_offsets_device,
                protected_tail_capacity=self._protected_tail_capacity,
                swa_move_offsets=self._swa_move_offsets_device,
                swa_destination_bases=self._swa_destination_bases,
            )
        ]
        if self._draft_layout is not None:
            compaction_params.append(
                build_compaction_params(
                    self._draft_layout,
                    block_offsets=draft_block_offsets_device,
                    kept_ordinals=self._kept_ordinal_rows,
                    source_lengths=self._source_lengths_device,
                    dense_destination_bases=self._prompt_lengths_device,
                    dense_move_offsets=self._draft_move_offsets_device,
                    protected_tail_capacity=self._draft_protected_tail_capacity,
                )
            )

        self._block_offsets_host = block_offsets_host
        self._block_offsets_device = block_offsets_device
        self._draft_block_offsets_host = draft_block_offsets_host
        self._draft_block_offsets_device = draft_block_offsets_device
        self._compaction_params = tuple(compaction_params)

    def _create_kv_layout(self, *, draft: bool = False) -> dict[str, object]:
        """Resolve one manager-lifetime V2 pool layout."""
        manager = self.draft_kv_cache_manager if draft else self.kv_cache_manager

        if draft:
            global_layers = [int(layer) for layer in manager.pp_layers]
            # The draft is never scored: all draft layers compact as dense.
            dense_layers: list[int] = list(range(len(global_layers)))
            swa_layers: list[int] = []
            swa_window: int | None = None
        else:
            global_layers = self._global_layers
            dense_layers = self._dense_layers
            swa_layers = self._swa_layers
            swa_window = self._swa_window
        layer_pools = [manager.get_buffers(layer, kv_layout="HND") for layer in global_layers]
        # Canonical pool IDs come from V2; its lookup errors are the precise ones.
        layer_offsets = manager.layer_offsets
        layer_to_pool = manager.layer_to_pool_mapping_dict
        layer_pool_ids = tuple(
            int(layer_to_pool[layer_offsets[global_layer]]) for global_layer in global_layers
        )
        return dict(
            layer_pools=layer_pools,
            dense_layers=dense_layers,
            swa_layers=swa_layers,
            swa_window=swa_window,
            layer_pool_ids=layer_pool_ids,
        )

    def _eviction_due(self, request: LlmRequest, decode_width: int) -> bool:
        return decode_width > self.budget

    def select_tokens(self, prompt_length: int, source_length: int) -> Sequence[int]:
        """Return increasing absolute positions in [prompt_length, source_length)."""
        raise NotImplementedError

    def _stage_positions(self, prompt: int, source: int, row: int) -> None:
        positions = self.select_tokens(prompt, source)
        if (
            len(positions) != self.budget
            or not all(isinstance(position, (int, np.integer)) for position in positions)
            or positions[0] < prompt
            or positions[-1] >= source
            or any(left >= right for left, right in pairwise(positions))
        ):
            raise ValueError("Kept ordinals must increase within the confirmed decode interval")
        self._host_indices[row] = positions
        if self._swa_window is not None:
            self._request_metadata_host_np[-1, row] = prompt + self._swa_rebase_delta

    def evict(self, requests: Iterable[LlmRequest], *, reserved_ids: Collection[int] = ()) -> None:
        """Compact live caches when the policy has a confirmed source interval.

        The caller must order cache writes before this call. Include the next step's
        reservations in reserved_ids. Ranks sharing scores must call together, even
        when their local request list is empty.
        """
        if self._union_tp_mapping is None:
            due = self._collect_eviction_requests(requests, reserved_ids)
        else:
            due = self._shared_eviction_requests(requests, reserved_ids)
        if due:
            self._run_eviction(due)

    def _collect_eviction_requests(
        self, requests: Iterable[LlmRequest], reserved_ids: Collection[int]
    ) -> list[_EvictionRequest]:
        manager = self.kv_cache_manager
        eviction_requests: list[_EvictionRequest] = []
        for request in requests:
            if request.is_dummy:
                continue
            request_id = request.py_request_id
            target_cache = manager.kv_cache_map.get(request_id)
            if target_cache is None or not target_cache.is_active:
                # Overlap scheduling may suspend a cache mid-flight; defer
                # this request (pre-launch) instead of failing the batch.
                continue
            draft_cache = None
            if self.has_independent_draft_kv_cache:
                # A missing draft cache is a wiring bug: keep the precise KeyError.
                draft_cache = self.draft_kv_cache_manager.kv_cache_map[request_id]
                if not draft_cache.is_active:
                    continue
            target_tail_length = self._num_extra_kv_tokens + (
                self._overlap_tail_length if request_id in reserved_ids else 0
            )
            source_length = int(target_cache.capacity) - target_tail_length
            if source_length < target_cache.history_length:
                raise RuntimeError(
                    f"Request {request_id} KV length {source_length} is below "
                    f"finalized history {target_cache.history_length}"
                )
            if not self._eviction_due(request, source_length - int(request.py_prompt_len)):
                continue
            eviction_requests.append(
                _EvictionRequest(
                    request=request,
                    target_cache=target_cache,
                    draft_cache=draft_cache,
                    source_length=source_length,
                    target_tail_length=target_tail_length,
                )
            )
        return eviction_requests

    def _shared_eviction_requests(
        self, candidates: Iterable[LlmRequest], reserved_ids: Collection[int]
    ) -> list[_EvictionRequest]:
        """Agree on the row order before any rank enters a score collective."""
        group = Distributed.get(self._union_tp_mapping)
        try:
            requests = self._collect_eviction_requests(candidates, reserved_ids)
        except (KeyError, RuntimeError, ValueError):
            # Peers must leave the count exchange even if local validation failed.
            group.tp_allgather_int64([-1], prefer_cpu=True)
            raise
        count = len(requests)
        counts = group.tp_allgather_int64([count], prefer_cpu=True)
        if (counts != count).any():
            raise RuntimeError("TP ranks disagree on eviction request count")
        if not count:
            return requests

        # Preserve all 64 bits of unsigned request IDs on the int64 transport.
        rows = [
            (
                item.request.py_request_id,
                item.request.py_prompt_len,
                item.request.py_num_compressed_tokens,
                item.source_length,
                item.target_tail_length,
                self.budget,
            )
            for item in requests
        ]
        plan = np.asarray(rows, dtype=np.uint64).view(np.int64).ravel()
        if (group.tp_allgather_int64(plan, prefer_cpu=True) != plan).any():
            raise RuntimeError("TP ranks disagree on eviction requests or lengths")
        return requests

    def _try_score_workspace(self, request_count: int) -> torch.Tensor | None:
        # All TP peers must run the same number of score collectives.
        if request_count <= 1 or self._union_tp_mapping is not None or self._score_scratch is None:
            return None
        # Only an allocation failure before scoring can use the serial fallback.
        self._batch_workspace_attempts += 1
        try:
            return self.round_buffers.batch_workspace(self._score_scratch, request_count)
        except torch.OutOfMemoryError:
            self._batch_workspace_ooms += 1
            logger.warning_once(
                "Could not allocate batch score workspace. Use serial "
                f"eviction for {request_count} requests "
                f"(required bytes: {self._score_scratch.nbytes * request_count})",
                key="token_eviction_batch_workspace_oom",
            )
            return None

    def _run_eviction(self, requests: list[_EvictionRequest]) -> None:
        if self._host_indices is None and len(requests) > 1:
            workspace = self._try_score_workspace(len(requests))
            if workspace is None:
                for item in requests:
                    single = [item]
                    self._execute_eviction_round(single)
                    self._publish_eviction(single)
                return
            self._execute_eviction_round(requests, score_workspace=workspace)
        else:
            self._execute_eviction_round(requests)
        self._publish_eviction(requests)

    def _publish_eviction(self, eviction_requests: Sequence[_EvictionRequest]) -> None:
        """Publish completed compactions before another cohort can fail."""
        for item in eviction_requests:
            evicted = item.source_length - int(item.request.py_prompt_len) - self.budget
            # The manager's only channel to the runtime (feeds num_cached_tokens_per_seq).
            item.request.py_num_compressed_tokens += evicted
        self._resize_compacted_caches(eviction_requests)

    def _execute_eviction_round(
        self,
        eviction_requests: Sequence[_EvictionRequest],
        *,
        score_workspace: torch.Tensor | None = None,
    ) -> None:
        """Stage a request group, select positions and compact the bound caches."""
        manager = self.kv_cache_manager
        draft_manager = self.draft_kv_cache_manager
        stream = torch.cuda.current_stream(self._block_offsets_device.device)
        # PyExecutor already joins its execution stream before the final
        # compression resource update, so the round can use caller current.
        try:
            self._staging_reuse_event.synchronize()
            request_ids = self._stage_request_metadata(eviction_requests)
            try:
                self._stage_block_offset_snapshot(
                    manager,
                    request_ids,
                    self._block_offsets_host,
                    self._block_offsets_device,
                )
                if draft_manager is not None:
                    self._stage_block_offset_snapshot(
                        draft_manager,
                        request_ids,
                        self._draft_block_offsets_host,
                        self._draft_block_offsets_device,
                    )
                device_copy.copy_rows(
                    device_copy.CopySite.KVCC_METADATA,
                    self._request_metadata_device,
                    self._request_metadata_host,
                    stream=stream,
                )
            finally:
                self._staging_reuse_event.record(stream)

            request_count = len(eviction_requests)
            if self._host_indices is None:
                self._score_requests(request_count, score_workspace)
                if self._union_tp_mapping is not None:
                    gathered = allgather(
                        self._selection_scores_rows[:request_count], self._union_tp_mapping, dim=0
                    )
                    fold_union_ranks(
                        gathered, self._selection_scores_rows, request_count=request_count
                    )
                self._select_kept_ordinals(request_count)
            compact(self._compaction_params, request_count)
        finally:
            # Target and draft V2 managers share this execution stream.
            self._compaction_done_event.record(stream)
            if manager._stream != stream:
                manager._stream.wait_event(self._compaction_done_event)

    def _stage_request_metadata(self, requests: Sequence[_EvictionRequest]) -> list[int]:
        """Write lengths and cumulative move offsets into the reusable pinned rows."""
        logical, sources, prompts, dense, swa, draft = self._request_metadata_host_np[:6]
        request_ids = []
        dense_end = swa_end = draft_end = 0
        dense[0] = swa[0] = draft[0] = 0
        for row, item in enumerate(requests):
            request_ids.append(item.request.py_request_id)
            logical[row] = item.source_length + int(item.request.py_num_compressed_tokens)
            sources[row] = item.source_length
            prompt = int(item.request.py_prompt_len)
            prompts[row] = prompt
            if self._host_indices is not None:
                self._stage_positions(prompt, item.source_length, row)
            dense_end += self.budget + item.target_tail_length
            dense[row + 1] = dense_end
            if self._swa_window is not None:
                swa_end += self._swa_window + item.target_tail_length
                swa[row + 1] = swa_end
            if self.has_independent_draft_kv_cache:
                draft_end += self.budget + self._draft_protected_tail_capacity
                draft[row + 1] = draft_end

        # The native mover reads the full capacity. Padded rows must have zero moves.
        count = len(requests)
        self._request_metadata_host_np[:3, count:] = 0
        dense[count + 1 :] = dense_end
        if self._swa_window is not None:
            swa[count + 1 :] = swa_end
        if self.has_independent_draft_kv_cache:
            draft[count + 1 :] = draft_end
        return request_ids

    def _stage_block_offset_snapshot(
        self,
        manager: KVCacheManagerV2,
        request_ids: list[int],
        host_block_offsets: torch.Tensor,
        device_block_offsets: torch.Tensor,
    ) -> None:
        """Snapshot host block offsets before their asynchronous device copy."""
        if manager.uses_device_page_table:
            manager.materialize_block_offsets_snapshot(
                device_block_offsets,
                request_ids,
                host_staging=host_block_offsets,
                stream=torch.cuda.current_stream(device_block_offsets.device),
            )
        else:
            manager.index_mapper.gather_k_block_offsets(
                manager.host_kv_cache_block_offsets,
                host_block_offsets,
                request_ids,
                host_block_offsets.shape[-1],
            )
            copy_batch_block_offsets_to_device(
                host_block_offsets,
                device_block_offsets,
                self._identity_copy_indices_host[: len(request_ids)],
                manager.index_scales,
                manager.kv_offset,
                torch.cuda.current_stream(device_block_offsets.device).cuda_stream,
            )

    def _resize_compacted_caches(self, eviction_requests: Sequence[_EvictionRequest]) -> None:
        for item in eviction_requests:
            target_capacity = (
                int(item.request.py_prompt_len) + self.budget + item.target_tail_length
            )
            if not item.target_cache.resize(target_capacity, None):
                raise RuntimeError(
                    "Failed to resize compacted target KV cache for "
                    f"request {item.request.py_request_id} to "
                    f"{target_capacity} tokens"
                )
        if self.draft_kv_cache_manager is None:
            return
        for item in eviction_requests:
            draft_capacity = (
                int(item.request.py_prompt_len) + self.budget + self._draft_protected_tail_capacity
            )
            if not item.draft_cache.resize(draft_capacity, None):
                raise RuntimeError(
                    "Failed to resize compacted draft KV cache for "
                    f"request {item.request.py_request_id} to "
                    f"{draft_capacity} tokens"
                )

    def _bind_top_k(self, rows_per_request: int, tp_size: int) -> None:
        self._selection_rows_per_request = rows_per_request
        width = self._selection_width_capacity
        buffers = self.round_buffers
        if max(rows_per_request, tp_size) * buffers.capacity * width >= 2**31:
            raise ValueError("Selection rectangle overflows 32-bit indexing")
        self._selection_top_k = TopK(
            self.budget, decode_implementation=TopKImplementation.CUTE_DSL_RADIX
        )
        self._selection_scores_rows = buffers.allocate(
            width, dtype=torch.float32, rows_per_request=rows_per_request
        )
        self._selection_row_lengths = buffers.allocate(
            dtype=torch.int32, rows_per_request=rows_per_request, fill=width
        )
        self._provisional_rows = buffers.allocate(
            self.budget, dtype=torch.int32, rows_per_request=rows_per_request, fill=0
        )
        self._kept_ordinal_rows = buffers.allocate(
            self.budget, dtype=torch.int32, rows_per_request=rows_per_request
        )

    def _score_requests(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        """Write local scores, row lengths and any SWA destination bases."""
        raise NotImplementedError

    def _select_kept_ordinals(self, request_count: int) -> None:
        """Select top-k tokens and settle score ties into kept-ordinal rows."""
        rows = request_count * self._selection_rows_per_request
        # The trailing 1 is next_n: decode scores one query token per request.
        if request_count == 1:
            # Pin the warmed resident path to this specialization: caller-owned
            # outputs and REREAD need no spill buffer or adaptive kernel dispatch.
            from ...custom_ops.cute_dsl_custom_ops import CuteDSLTopKDecodeSingleCTARunner

            CuteDSLTopKDecodeSingleCTARunner.forward(
                input_values=self._selection_scores_rows[:rows],
                seq_lens=self._selection_row_lengths[:rows],
                top_k=self.budget,
                next_n=1,
                output_indices=self._provisional_rows[:rows],
                overflow_policy="REREAD",
            )
        else:
            self._selection_top_k(
                self._selection_scores_rows[:rows],
                self._provisional_rows[:rows],
                is_prefill=False,
                sequence_lengths=self._selection_row_lengths[:rows],
                scan_lengths=self._selection_row_lengths[:rows],
                next_n=1,
            )
        settle_ties(
            self._selection_scores_rows,
            self._selection_row_lengths,
            self._prompt_lengths_device,
            self._provisional_rows,
            self._kept_ordinal_rows,
            request_count=request_count,
            selection_rows_per_request=self._selection_rows_per_request,
        )

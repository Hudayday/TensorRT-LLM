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

"""Keep a fixed number of decode positions per decision row during generation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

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

from ..distributed import allgather
from ..distributed.communicator import Distributed
from ..pyexecutor.llm_request import LlmRequestState
from ..pyexecutor.resource_manager import KVCacheCompressionManager
from .compaction import build_compaction_params, compact
from .selection import fold_union_ranks, settle_ties

if TYPE_CHECKING:
    from tensorrt_llm.mapping import Mapping

    from ..modules.top_k import TopK
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.scheduler import ScheduledRequests


class _EvictionRequest(NamedTuple):
    """One due request and the cache state needed by its eviction round."""

    request: LlmRequest
    target_cache: object
    draft_cache: object | None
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


class EvictionManager(KVCacheCompressionManager):
    """Keep the prompt, a fixed budget of decode tokens and the in-flight tail.

    A policy sets its decode budget before binding. It writes ascending, absolute
    cache ordinals into the resident int32 rows before compaction.
    """

    budget: int
    _prepared_generation_batch: ScheduledRequests | None = None
    _union_tp_mapping: Mapping | None = None

    def bind_kv_cache_managers(
        self,
        kv_cache_manager: KVCacheManagerV2,
        draft_kv_cache_manager: KVCacheManagerV2 | None = None,
    ) -> None:
        """Finalize state whose geometry is owned by the constructed KVCMs."""
        super().bind_kv_cache_managers(kv_cache_manager, draft_kv_cache_manager)
        # Manager-lifetime constants.
        self._num_extra_kv_tokens = int(kv_cache_manager.num_extra_kv_tokens)
        self._protected_tail_capacity = (
            self._num_extra_kv_tokens + int(kv_cache_manager._kv_reserve_draft_tokens) + 1
        )
        self._draft_protected_tail_capacity = 0
        if draft_kv_cache_manager is not None:
            self._draft_protected_tail_capacity = (
                int(draft_kv_cache_manager.num_extra_kv_tokens)
                + int(draft_kv_cache_manager._kv_reserve_draft_tokens)
                + 1
            )
        # The next-step reservation size is fixed; overlap only changes which
        # requests have it.
        self._overlap_tail_length = 1 + int(kv_cache_manager._kv_reserve_draft_tokens)
        self._request_capacity = int(kv_cache_manager.max_batch_size)
        max_tail_capacity = max(
            self._protected_tail_capacity,
            self._draft_protected_tail_capacity,
        )
        if self._request_capacity * (self.budget + max_tail_capacity) >= 2**31:
            raise ValueError("KV compaction offsets exceed the int32 range")
        # Manager-lifetime layer facts, resolved once: V2 fixes pp_layers at
        # construction and the model config is immutable on disk.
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
        """Bind the single-row direct selector without score storage."""
        self._target_layout = self._create_kv_layout()
        self._draft_layout = (
            self._create_kv_layout(draft=True) if self.has_independent_draft_kv_cache else None
        )
        device = self._target_layout["layer_pools"][self._dense_layers[0]].device
        self._allocate_round_metadata(device, self._request_capacity)
        self._kept_ordinal_rows = torch.empty(
            (self._request_capacity, self.budget), dtype=torch.int32, device=device
        )
        self._bind_compaction()

    def _allocate_round_metadata(self, device: torch.device, request_capacity: int) -> None:
        """Allocate fixed manager-lifetime host staging and device metadata."""
        row_count = 6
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

        self._swa_destination_bases = (
            torch.empty_like(self._prompt_lengths_device) if self._swa_window is not None else None
        )
        self._staging_reuse_event = torch.cuda.Event()
        self._staging_reuse_event.record(torch.cuda.current_stream(device))
        self._compaction_done_event = torch.cuda.Event()
        self._compaction_done_event.record(torch.cuda.current_stream(device))

    def _bind_compaction(self) -> None:
        dense_layer = self._target_layout["dense_layers"][0]
        anchor_pool = self._target_layout["layer_pools"][dense_layer]
        request_capacity = self._request_capacity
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

    def select_tokens(
        self,
        prompt_lengths: torch.Tensor,
        source_lengths: torch.Tensor,
        kept_ordinals: torch.Tensor,
    ) -> None:
        """Fill int32 [requests, budget] from int32 [requests] lengths.

        Each row must increase strictly within [prompt_length, source_length).
        The source length excludes the protected tail.
        """
        raise NotImplementedError

    def _decide(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        prompts = self._prompt_lengths_device[:request_count]
        sources = self._source_lengths_device[:request_count]
        kept = self._kept_ordinal_rows[:request_count]
        if self._swa_destination_bases is not None:
            torch.add(
                prompts,
                self.budget - self._swa_window,
                out=self._swa_destination_bases[:request_count],
            )
        self.select_tokens(prompts, sources, kept)
        valid = (kept[:, 0] >= prompts) & (kept[:, -1] < sources)
        if not (valid.all() & (kept[:, 1:] > kept[:, :-1]).all()):
            raise ValueError("Kept ordinals must increase within the confirmed decode interval")

    def on_generation_step_begin(self, scheduled_batch: ScheduledRequests, **kwargs) -> None:
        """Remember the next batch: overlap prepares it before updating the previous batch."""
        self._prepared_generation_batch = scheduled_batch

    def on_generation_step_end(self, scheduled_batch: ScheduledRequests, **kwargs) -> None:
        """Compact after native KV-cache updates finalize the iteration.

        KVCacheManagerV2 must run first so capacity includes the written token and any rewind.
        """
        self._evict_due_requests(scheduled_batch)

    # ---- eviction round ----

    def _collect_eviction_requests(
        self, scheduled_batch: ScheduledRequests
    ) -> list[_EvictionRequest]:
        manager = self.kv_cache_manager
        eviction_requests: list[_EvictionRequest] = []
        # With overlap, the next batch reserves KV before the previous batch is
        # compacted. Those reserved slots are a byte-preserved tail, not score input.
        prepared_batch = self._prepared_generation_batch
        overlap_request_ids = (
            {request.py_request_id for request in prepared_batch.generation_requests}
            if prepared_batch is not None and prepared_batch is not scheduled_batch
            else set()
        )
        for request in scheduled_batch.generation_requests:
            if request.is_dummy or request.state in (
                LlmRequestState.GENERATION_COMPLETE,
                LlmRequestState.CONTEXT_INIT,
            ):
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
                self._overlap_tail_length if request_id in overlap_request_ids else 0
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

    def _evict_due_requests(self, scheduled_batch: ScheduledRequests) -> None:
        requests = self._collect_eviction_requests(scheduled_batch)
        if self._union_tp_mapping is not None:
            # Empty ranks must participate before a peer can enter a score collective.
            plan = [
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
            plans = Distributed.get(self._union_tp_mapping).tp_allgather(plan, small_payload=True)
            if any(other != plan for other in plans):
                raise RuntimeError("TP ranks disagree on eviction requests or lengths")
        if requests:
            self._run_eviction(requests)

    def _run_eviction(self, requests: list[_EvictionRequest]) -> None:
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
            request_ids = [item.request.py_request_id for item in eviction_requests]
            logical_source_lengths = [
                item.source_length + int(item.request.py_num_compressed_tokens)
                for item in eviction_requests
            ]
            prompt_lengths = [int(item.request.py_prompt_len) for item in eviction_requests]
            source_lengths = [item.source_length for item in eviction_requests]
            dense_move_offsets, swa_move_offsets, draft_move_offsets = (
                self._compute_compaction_move_offsets(eviction_requests)
            )
            metadata_rows = (
                logical_source_lengths,
                source_lengths,
                prompt_lengths,
                dense_move_offsets,
                swa_move_offsets,
                draft_move_offsets,
            )
            # CPU may rewrite pinned staging only after its prior H2D completes.
            self._staging_reuse_event.synchronize()
            host_table = self._request_metadata_host_np
            for row, values in enumerate(metadata_rows):
                if values is not None:
                    host_table[row, : len(values)] = values
            # Native compaction keeps fixed-capacity metadata views; make
            # their unused request rows explicit no-ops.
            host_table[:3, len(eviction_requests) :] = 0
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
                self._request_metadata_device.copy_(self._request_metadata_host, non_blocking=True)
            finally:
                self._staging_reuse_event.record(stream)

            request_count = len(eviction_requests)
            self._decide(request_count, score_workspace)
            compact(self._compaction_params, request_count)
        finally:
            # Target and draft V2 managers share this execution stream.
            self._compaction_done_event.record(stream)
            if manager._stream != stream:
                manager._stream.wait_event(self._compaction_done_event)

    def _compute_compaction_move_offsets(
        self,
        eviction_requests: Sequence[_EvictionRequest],
    ) -> tuple[list[int], list[int] | None, list[int] | None]:
        """Build padded cumulative dense, SWA, and draft move offsets."""

        def cumulative_offsets(move_counts: list[int]) -> list[int]:
            offsets = [0]
            for count in move_counts:
                offsets.append(offsets[-1] + count)
            offsets.extend(offsets[-1:] * (self._request_capacity - len(move_counts)))
            return offsets

        tails = [int(item.target_tail_length) for item in eviction_requests]
        dense_offsets = cumulative_offsets([self.budget + tail for tail in tails])
        swa_offsets = None
        if self._swa_window is not None:
            swa_offsets = cumulative_offsets([self._swa_window + tail for tail in tails])
        draft_offsets = None
        if self.has_independent_draft_kv_cache:
            draft_offsets = cumulative_offsets(
                [self.budget + self._draft_protected_tail_capacity] * len(eviction_requests)
            )
        return dense_offsets, swa_offsets, draft_offsets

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


class TopKEvictionManager(EvictionManager):
    """Reduce local scores when ranks share a decision, then select stable top-k rows."""

    _selection_rows_per_request: int
    _selection_scores_rows: torch.Tensor
    _selection_row_lengths: torch.Tensor
    _provisional_rows: torch.Tensor
    _selection_top_k: TopK

    def _run_eviction(self, eviction_requests: list[_EvictionRequest]) -> None:
        score_workspace = self._try_score_workspace(len(eviction_requests))
        if score_workspace is None:
            for item in eviction_requests:
                self._execute_eviction_round([item])
                self._publish_eviction([item])
        else:
            self._execute_eviction_round(eviction_requests, score_workspace=score_workspace)
            self._publish_eviction(eviction_requests)

    def _try_score_workspace(self, request_count: int) -> torch.Tensor | None:
        # All ranks must issue one score collective per request regardless of free memory.
        if request_count <= 1 or self._union_tp_mapping is not None:
            return None
        return self._allocate_score_workspace(request_count)

    def _allocate_score_workspace(self, request_count: int) -> torch.Tensor | None:
        raise NotImplementedError

    def _score_requests(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        """Write local scores, row lengths and any SWA destination bases."""
        raise NotImplementedError

    def _decide(self, request_count: int, score_workspace: torch.Tensor | None) -> None:
        self._score_requests(request_count, score_workspace)
        if self._union_tp_mapping is not None:
            gathered = allgather(
                self._selection_scores_rows[:request_count], self._union_tp_mapping, dim=0
            )
            fold_union_ranks(gathered, self._selection_scores_rows, request_count=request_count)
        self._select_kept_ordinals(request_count)

    def _select_kept_ordinals(self, request_count: int) -> None:
        """Select top-k tokens and settle score ties into kept-ordinal rows."""
        rows = request_count * self._selection_rows_per_request
        # The trailing 1 is next_n: decode scores one query token per request.
        if request_count == 1:
            # Pin the warmed resident path to this specialization: caller-owned
            # outputs and REREAD need no spill buffer or adaptive kernel dispatch.
            from ..custom_ops.cute_dsl_custom_ops import CuteDSLTopKDecodeSingleCTARunner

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

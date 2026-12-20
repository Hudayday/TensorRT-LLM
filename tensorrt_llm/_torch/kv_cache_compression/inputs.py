# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the last computed prefill queries for each local request."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING

import torch

from tensorrt_llm._utils import prefer_pinned

from ..pyexecutor import device_copy
from ..pyexecutor.ced_replay import encoder_replay_tokens
from ..pyexecutor.resource_manager import BaseResourceManager
from ..utils import get_model_extra_attrs
from .buffers import use_buffers
from .query_sources import QuerySource, query_sources

if TYPE_CHECKING:
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine
    from ..pyexecutor.scheduler import ScheduledRequests


@dataclass(frozen=True)
class QueryWindowSpec:
    """Request up to width tokens from each listed decoder layer."""

    layers: tuple[int, ...]
    width: int

    def __post_init__(self) -> None:
        layers = set(self.layers)
        if self.width <= 0 or min(layers, default=-1) < 0 or len(layers) != len(self.layers):
            raise ValueError("Query capture needs a positive width and distinct layers")


@dataclass
class _Window:
    request: LlmRequest
    end: int
    slot: int
    # Prefill advances in order. A gap or a change of format leaves the window incomplete.
    written: dict[int, tuple[torch.Tensor, int]] = field(default_factory=dict)


class QueryWindows(BaseResourceManager):
    """Own one slot per request. Reuse storage only after the last read on any stream."""

    def __init__(
        self, width: int, capacity: int, sources: dict[int, QuerySource], device="cuda"
    ) -> None:
        self.width, self.capacity = width, capacity
        self._owners: dict[int, _Window] = {}
        self._batch: dict[int, LlmRequest] = {}
        self._spans = None
        self._storage: dict[tuple[int, torch.dtype], tuple[torch.Tensor, ...]] = {}
        self._events: dict[int, torch.cuda.Event | None] = {}
        pinned = torch.device(device).type == "cpu" and prefer_pinned()
        with ExitStack() as stack:
            for i, source in sources.items():
                heads, dim, dtype = source.geometry
                rows = torch.empty(
                    (capacity, width, heads, dim), dtype=dtype, device=device, pin_memory=pinned
                )
                # Keep one full-width view per slot across request lifetimes.
                self._storage[i, dtype] = rows.unbind(0)
                if source.unit_fp8:
                    # Reuse the first half of each slot for unit-scale FP8.
                    fp8 = torch.float8_e4m3fn
                    fp8_rows = rows.view(fp8).view(capacity, -1, heads, dim)
                    self._storage[i, fp8] = fp8_rows[:, :width].unbind(0)
                self._events[i] = (
                    torch.cuda.current_stream(rows.device).record_event() if rows.is_cuda else None
                )
                source.subscribe(stack, partial(self.record, i))
            self._subscriptions = stack.pop_all()

    @classmethod
    def bind(
        cls, spec: QueryWindowSpec, model_engine: ModelEngine, *, capacity: int
    ) -> QueryWindows | None:
        """Subscribe once at startup. Do not change graph, compilation or fusion settings."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        args, mapping = model_engine.llm_args, model_engine.mapping
        if (
            mapping.cp_size != 1
            or getattr(mapping, "helix_repurposed_cp_size", 1) > 1
            or model_engine.spec_config is not None
            or args.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or args.torch_compile_config is not None
        ):
            return None
        # Pipeline stages subscribe only to the global layer IDs they actually own.
        sources = query_sources(model_engine.model, spec.layers)
        return cls(spec.width, capacity, sources) if sources else None

    def get_max_resource_count(self) -> int:
        return self.capacity

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        return 0

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        self._spans = None
        self._batch = {r.py_request_id: r for r in scheduled_batch.context_requests}
        for req in self._batch.values():
            if req.is_dummy or not req.is_first_context_chunk:
                continue
            slot = req.py_seq_slot
            if slot is None or not 0 <= slot < self.capacity:
                raise ValueError("Invalid query capture slot")
            self._owners[slot] = _Window(req, req.prompt_len, slot)

    def free_resources(self, request: LlmRequest) -> None:
        if self._batch.get(request.py_request_id) is request:
            del self._batch[request.py_request_id]
            self._spans = None
        window = self._owners.get(request.py_seq_slot)
        if window is not None and window.request is request:
            del self._owners[request.py_seq_slot]

    def shutdown(self) -> None:
        self._subscriptions.close()
        for event in self._events.values():
            if event is not None:
                event.synchronize()
        self._events.clear()
        self._owners.clear()
        self._batch.clear()
        self._spans = None
        self._storage.clear()

    def _owner(self, request: LlmRequest) -> _Window:
        window = self._owners.get(request.py_seq_slot)
        if window is None or window.request is not request or window.end != request.prompt_len:
            raise RuntimeError("Query window does not belong to this request or prefill")
        return window

    def _prompt_spans(self, md):
        """Map the decoder's final packed order to prompt tails once per batch."""
        ids, lengths, n = md.request_ids, md.prompt_lens, md.num_contexts
        # Incomplete or foreign metadata can precede the local forward. Retry on the next call.
        if not ids or not lengths or n != len(self._batch) or min(len(ids), len(lengths)) < n:
            return None
        spans, offset = [], 0
        for i in range(n):
            req = self._batch.get(ids[i])
            if req is None:
                return None
            if encoder_replay_tokens(req):
                # Decoder layers can drop the replay rows. No single offset plan covers them.
                return []
            count = lengths[i]
            offset += count  # Dummy rows also occupy space in Q.
            if req.is_dummy:
                continue
            if count != req.context_chunk_size:
                raise ValueError("Query plan does not match packed context rows")
            window = self._owner(req)
            begin = req.context_current_position
            end = begin + count
            if not 0 <= begin <= end <= window.end:
                raise ValueError("Context rows outside the query window's prompt")
            first = max(0, window.end - self.width)
            length = min(count, end - first)
            if length > 0:
                spans.append((window, offset - length, max(0, begin - first), length))
        return spans

    def record(self, layer: int, query: torch.Tensor) -> None:
        """Copy only Q rows that the native forward already produced."""
        if not self._batch:
            return
        ref = (get_model_extra_attrs() or {}).get("attention_metadata")
        md = ref() if ref else None
        if md is None or md.is_cuda_graph or not md.num_contexts:
            return
        slots = self._storage.get((layer, query.dtype))
        if slots is None or (query.is_cuda and torch.cuda.is_current_stream_capturing()):
            return
        if self._spans is None:
            self._spans = self._prompt_spans(md)
        if not self._spans:
            return

        _, last, _, count = self._spans[-1]
        if query.ndim not in (2, 3) or len(query) < last + count:
            return
        site = device_copy.CopySite.KVCC_QUERY
        if layer not in self._events:
            raise RuntimeError("Query buffer already in use")
        with use_buffers(self._events[layer]) as stream:
            for window, src, dst, count in self._spans:
                rows, filled = window.written.get(layer, (slots[window.slot], 0))
                if rows.dtype != query.dtype or filled != dst:
                    continue
                if device_copy.copy_rows(
                    site, rows, query, stream, src_start=src, dst_start=dst, count=count
                ):
                    window.written[layer] = rows, dst + count

    @contextmanager
    def query_window(self, request: LlmRequest, layer: int) -> Iterator[torch.Tensor | None]:
        """Borrow a complete [tokens, local heads, head dim] window on the caller stream."""
        window = self._owner(request)
        rows, filled = window.written.get(layer, (None, 0))
        if rows is None or filled != min(window.end, self.width):
            yield None
            return
        if layer not in self._events:
            raise RuntimeError("Query buffer already in use")
        event = self._events.pop(layer)
        try:
            with use_buffers(event):
                # Narrow short prompts only when a consumer actually borrows them.
                yield rows if filled == self.width else rows[:filled]
        finally:
            self._events[layer] = event

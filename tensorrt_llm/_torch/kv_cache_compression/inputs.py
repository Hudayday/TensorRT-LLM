# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped compression inputs for the PyTorch decoder."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import torch

from ..pyexecutor import device_copy
from ..pyexecutor.ced_replay import encoder_replay_tokens
from ..pyexecutor.resource_manager import BaseResourceManager
from ..utils import get_model_extra_attrs
from .buffers import CompressionBuffers

if TYPE_CHECKING:
    from ..attention.attention import Attention
    from ..attention.backends.interface import AttentionMetadata
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine
    from ..pyexecutor.scheduler import ScheduledRequests


@dataclass(frozen=True)
class QueryWindowSpec:
    """Request the tail of the current prefill, including tokens replayed after a pause."""

    layers: tuple[int, ...]
    width: int

    def __post_init__(self) -> None:
        ids = set(self.layers)
        if self.width <= 0 or not ids or min(ids) < 0 or len(ids) != len(self.layers):
            raise ValueError("Query capture needs a positive width and distinct layers")


@dataclass(eq=False)
class _Window:
    request: LlmRequest
    slot: int
    end: int
    rows: dict[int, torch.Tensor]
    # Each set bit identifies a row written for this request and layer.
    coverage: dict[int, int] = field(default_factory=dict)


class _Span(NamedTuple):
    window: _Window
    source: int
    destination: int
    count: int
    mask: int


class QueryWindows(BaseResourceManager):
    """Keep a prompt tail per request and layer across prefill chunks."""

    def __init__(self, spec: QueryWindowSpec, buffers: CompressionBuffers, geometry) -> None:
        self.buffers = buffers
        self.width = spec.width
        self._subscriptions = ExitStack()
        self._pending: dict[int, LlmRequest] = {}
        self._spans: list[_Span] | None = None
        self._owners: dict[int, _Window] = {}
        self.layers = {
            i: buffers.allocate(heads, dim, rows_per_request=self.width, dtype=dtype, ordered=True)
            for i, (heads, dim, dtype) in geometry.items()
        }

    @classmethod
    def bind(
        cls, spec: QueryWindowSpec, model_engine: ModelEngine, *, capacity: int
    ) -> QueryWindows | None:
        """Subscribe only to layers that materialize local Q during eager prefill."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        from ..attention.attention import Attention

        args, mapping = model_engine.llm_args, model_engine.mapping
        if (
            mapping.cp_size != 1
            or mapping.pp_size != 1
            or model_engine.spec_config is not None
            or args.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or args.torch_compile_config is not None
        ):
            return None

        # An ambiguous layer cannot own a single window.
        candidates = {i: [] for i in spec.layers}
        for layer in model_engine.model.modules():
            if (
                isinstance(layer, Attention)
                and layer.layer_idx in candidates
                and layer.register_to_config
                and not layer.rope_fusion
                and layer.rotary_emb is not None
                and not getattr(layer, "skip_rope", False)
                and "preprocess_qkv" not in vars(layer)
            ):
                candidates[layer.layer_idx].append(layer)
        layers = [v[0] for v in candidates.values() if len(v) == 1]
        if not layers:
            return None
        geometry = {m.layer_idx: (m.num_heads, m.head_dim, m.qkv_proj.dtype) for m in layers}
        windows = cls(spec, CompressionBuffers(capacity, torch.device("cuda")), geometry)
        with ExitStack() as stack:
            for layer in layers:
                stack.enter_context(layer.observe_queries(windows._observe))
            windows._subscriptions = stack.pop_all()
        return windows

    def get_max_resource_count(self) -> int:
        return self.buffers.capacity

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        return 0

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        self._spans = None
        self._pending.clear()
        for req in scheduled_batch.context_requests:
            self._pending[req.py_request_id] = req
            if req.is_dummy or not req.is_first_context_chunk:
                continue
            slot = req.py_seq_slot
            if slot is None or not 0 <= slot < self.buffers.capacity:
                raise ValueError("Invalid query capture slot")
            start = slot * self.width
            end = start + min(self.width, req.prompt_len)
            views = {i: rows[start:end] for i, rows in self.layers.items()}
            self._owners[slot] = _Window(req, slot, req.prompt_len, views)

    def free_resources(self, request: LlmRequest) -> None:
        rid = request.py_request_id
        if self._pending.get(rid) is request:
            del self._pending[rid]
            self._spans = None
        window = self._owners.get(request.py_seq_slot)
        if window is not None and window.request is request:
            del self._owners[window.slot]

    def shutdown(self) -> None:
        self._subscriptions.close()
        self.buffers.close()
        self._spans = None
        self._pending.clear()
        self._owners.clear()
        self.layers.clear()

    def _owner(self, request: LlmRequest) -> _Window:
        owner = self._owners.get(request.py_seq_slot)
        if owner is None or owner.request is not request or owner.end != request.prompt_len:
            raise RuntimeError("Query window does not belong to this request or prefill")
        return owner

    def _observe(self, layer: Attention, query: torch.Tensor, positions, append) -> None:
        if not self._pending or positions is None or getattr(append, "fold", None) is not None:
            return
        # ModelCaller publishes the final packed order. A graph never writes a window.
        attrs = get_model_extra_attrs()
        ref = attrs.get("attention_metadata") if attrs else None
        md = ref() if ref is not None else None
        if md is None or md.is_cuda_graph or not md.num_contexts:
            return
        if query.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if self._spans is None:
            self._spans = self._plan(md)
        if self._spans:
            self._copy(layer.layer_idx, query, self._spans)

    def _plan(self, metadata: AttentionMetadata) -> list[_Span] | None:
        """Count dummy rows in the source offsets. Only live requests contribute Q."""
        ids, lengths, n = metadata.request_ids, metadata.prompt_lens, metadata.num_contexts
        if not ids or not lengths or n != len(self._pending) or min(len(ids), len(lengths)) < n:
            return None
        spans = []
        offset = 0
        for i in range(n):
            req = self._pending.get(ids[i])
            if req is None or encoder_replay_tokens(req):
                return None
            count = lengths[i]
            offset += count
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
            length = end - max(begin, first)
            if length > 0:
                col = end - length - first
                dst = window.slot * self.width + col
                mask = ((1 << length) - 1) << col
                spans.append(_Span(window, offset - length, dst, length, mask))
        return spans

    def _copy(self, layer: int, query: torch.Tensor, spans: list[_Span]) -> None:
        rows = self.layers[layer]
        last = spans[-1]
        if not device_copy.can_copy_rows(rows, query) or query.shape[0] < last.source + last.count:
            return
        with self.buffers.access(rows) as stream:
            site = device_copy.CopySite.KVCC_QUERY
            for window, source, dest, count, mask in spans:
                if self._owners.get(window.slot) is not window:
                    raise RuntimeError("Stale query capture plan")
                device_copy.copy_rows(
                    site, rows, query, stream, src_start=source, dst_start=dest, count=count
                )
                window.coverage[layer] = window.coverage.get(layer, 0) | mask

    @contextmanager
    def query_window(self, request: LlmRequest, layer: int) -> Iterator[torch.Tensor | None]:
        """Borrow complete [tokens, local heads, head dim] rows on the caller stream."""
        if layer in self.layers:
            owner = self._owner(request)
            rows = owner.rows[layer]
            if owner.coverage.get(layer) == (1 << rows.shape[0]) - 1:
                with self.buffers.access(self.layers[layer]):
                    yield rows
                return
        yield None

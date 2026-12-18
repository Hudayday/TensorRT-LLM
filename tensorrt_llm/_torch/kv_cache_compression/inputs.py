# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped compression inputs for the PyTorch decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from ..pyexecutor import device_copy
from ..pyexecutor.ced_replay import encoder_replay_tokens
from ..pyexecutor.resource_manager import BaseResourceManager
from ..utils import get_model_extra_attrs
from .buffers import CompressionBuffers

if TYPE_CHECKING:
    from ..attention.attention import Attention
    from ..attention.backends.fmha.gqa_decode import KvAppendPlan
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine
    from ..pyexecutor.scheduler import ScheduledRequests


@dataclass(frozen=True)
class QueryWindowSpec:
    """Request the tail of the current prefill, including tokens replayed after a pause."""

    layers: tuple[int, ...]
    width: int

    def __post_init__(self) -> None:
        if (
            self.width <= 0
            or not self.layers
            or min(self.layers) < 0
            or len(set(self.layers)) != len(self.layers)
        ):
            raise ValueError("Query capture needs a positive width and distinct layers")


def _has_visible_rope(layer: Attention) -> bool:
    """A backend that owns RoPE receives an unrotated projection."""
    return (
        layer.register_to_config
        and not layer.rope_fusion
        and layer.rotary_emb is not None
        and not getattr(layer, "skip_rope", False)
    )


@dataclass(eq=False)
class _Window:
    request: LlmRequest
    slot: int
    end: int
    rows: dict[int, torch.Tensor]
    # Each set bit identifies a row written for this request and layer.
    coverage: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _Span:
    window: _Window
    source: int
    destination: int
    count: int
    mask: int


@dataclass(frozen=True)
class QueryCapture:
    """The writable slices for one packed context batch."""

    windows: QueryWindows
    spans: tuple[_Span, ...]

    def record_post_rope(self, layer: int, query: torch.Tensor) -> None:
        """Read materialized Q or the leading Q columns of a packed projection."""
        rows = self.windows.layers.get(layer)
        if rows is None or query.dtype != rows.dtype or query.device != rows.device:
            return
        matrix = self.windows.matrices[layer]
        # A packed projection can have trailing K/V, gate and index columns.
        # A head view must describe the full main query, with no per-head padding.
        if query.ndim == 3:
            if query.shape[1:] != rows.shape[2:] or query.stride(1) != query.shape[2]:
                return
        elif query.ndim != 2 or query.shape[1] < matrix.shape[1]:
            return
        tail = self.spans[-1]
        if (
            query.stride(-1) != 1
            or query.stride(0) < matrix.shape[1]
            or query.shape[0] < tail.source + tail.count
        ):
            return
        with self.windows.buffers.access(rows) as stream:
            for span in self.spans:
                window = span.window
                if self.windows.owners[window.slot] is not window:
                    raise RuntimeError("Stale query capture plan")
                device_copy.copy_rows(
                    device_copy.CopySite.KVCC_QUERY,
                    matrix,
                    query,
                    src_start=span.source,
                    dst_start=span.destination,
                    count=span.count,
                    stream=stream,
                )
                window.coverage[layer] = window.coverage.get(layer, 0) | span.mask


class QueryWindows(BaseResourceManager):
    """Hold query rows across chunks. A new window object starts a new slot generation."""

    def __init__(
        self,
        spec: QueryWindowSpec,
        buffers: CompressionBuffers,
        geometry: dict[int, tuple[int, int, torch.dtype]],
    ) -> None:
        self.spec = spec
        self._subscriptions = ExitStack()
        self._pending: dict[int, LlmRequest] = {}
        self._capture: QueryCapture | None = None
        self.owners: list[_Window | None] = [None] * buffers.capacity if geometry else []
        self.buffers = buffers
        self.layers = {
            layer: buffers.allocate(spec.width, heads, dim, dtype=dtype, ordered=True)
            for layer, (heads, dim, dtype) in geometry.items()
        }
        # Prepare the DMA views once. Observation must not dispatch tensor operations.
        self.matrices = {
            layer: rows.view(buffers.capacity * spec.width, -1)
            for layer, rows in self.layers.items()
        }

    @classmethod
    def bind(
        cls,
        spec: QueryWindowSpec,
        model_engine: ModelEngine,
        *,
        capacity: int,
    ) -> QueryWindows:
        """Bind local heads without changing the model's execution path."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        from ..attention.attention import Attention

        args = model_engine.llm_args
        mapping = model_engine.mapping
        # Each rank observes its own rows and heads. No communication or replay is added.
        eligible = (
            mapping.cp_size == 1
            and mapping.pp_size == 1
            and model_engine.spec_config is None
            and args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
            and args.torch_compile_config is None
        )
        sources = {}
        if eligible:
            requested = set(spec.layers)
            for module in model_engine.model.modules():
                if not isinstance(module, Attention) or module.layer_idx not in requested:
                    continue
                if not _has_visible_rope(module) or "preprocess_qkv" in vars(module):
                    continue
                layer = module.layer_idx
                if layer in sources:
                    del sources[layer]
                    requested.remove(layer)
                else:
                    sources[layer] = module
        geometry = {i: (m.num_heads, m.head_dim, m.qkv_proj.dtype) for i, m in sources.items()}
        windows = cls(spec, CompressionBuffers(capacity, torch.device("cuda")), geometry)
        with ExitStack() as stack:
            for module in sources.values():
                stack.enter_context(module.observe_queries(windows._observe))
            windows._subscriptions = stack.pop_all()
        return windows

    def get_max_resource_count(self) -> int:
        return self.buffers.capacity

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        return 0

    def prepare_resources(self, scheduled_batch: ScheduledRequests) -> None:
        """The decoder can reorder the requests after resource preparation."""
        self._capture = None
        self._pending.clear()
        for request in scheduled_batch.context_requests:
            if not request.is_dummy:
                if request.is_first_context_chunk:
                    self.start(request)
                self._pending[request.py_request_id] = request

    def _observe(
        self,
        layer: Attention,
        query: torch.Tensor,
        positions: torch.Tensor | None,
        append: KvAppendPlan | None,
    ) -> None:
        if not self._pending or positions is None or not _has_visible_rope(layer):
            return
        if append is not None and append.fold is not None:
            return
        # ModelCaller already publishes the packed metadata for this forward.
        attrs = get_model_extra_attrs()
        ref = attrs.get("attention_metadata") if attrs is not None else None
        metadata = ref() if ref is not None else None
        if metadata is None or metadata.is_cuda_graph or not metadata.num_contexts:
            return
        if query.is_cuda and torch.cuda.is_current_stream_capturing():
            return
        if self._capture is None:
            ids, lengths = metadata.request_ids, metadata.prompt_lens
            if ids is None or lengths is None or metadata.num_contexts != len(self._pending):
                return
            order = ids[: metadata.num_contexts]
            if any(i not in self._pending for i in order):
                return
            self._capture = self.plan([self._pending[i] for i in order], order, lengths)
            if self._capture is None:
                self._pending.clear()
                return
        self._capture.record_post_rope(layer.layer_idx, query)

    def start(self, request: LlmRequest) -> None:
        if not self.layers:
            return
        slot = request.py_seq_slot
        if slot is None or not 0 <= slot < len(self.owners):
            raise ValueError("Invalid query capture slot")
        # The live prompt can include replayed tokens after preemption.
        end = request.prompt_len
        width = min(self.spec.width, end)
        rows = {layer: tensor[slot, :width] for layer, tensor in self.layers.items()}
        self.owners[slot] = _Window(request, slot, end, rows)

    def shutdown(self) -> None:
        self._subscriptions.close()
        self._capture = None
        self._pending.clear()
        self.buffers.close()
        self.owners.clear()
        self.matrices.clear()
        self.layers.clear()

    def free_resources(self, request: LlmRequest) -> None:
        if self._pending.get(request.py_request_id) is request:
            del self._pending[request.py_request_id]
            self._capture = None
        slot = request.py_seq_slot
        if slot is not None and 0 <= slot < len(self.owners):
            owner = self.owners[slot]
            if owner is not None and owner.request is request:
                self.owners[slot] = None

    def _owner(self, request: LlmRequest) -> _Window:
        slot = request.py_seq_slot
        owner = self.owners[slot] if slot is not None and 0 <= slot < len(self.owners) else None
        if owner is None or owner.request is not request or owner.end != request.prompt_len:
            raise RuntimeError("Query window does not belong to this request or prefill")
        return owner

    def plan(
        self, requests: Sequence[LlmRequest], request_ids: Sequence[int], lengths: Sequence[int]
    ) -> QueryCapture | None:
        """Intersect each packed context chunk with its own prompt tail."""
        if not self.layers:
            return None
        spans = []
        offset = 0
        for index, request in enumerate(requests):
            count = lengths[index]
            # Encoder replay can narrow the packed rows between layers.
            if encoder_replay_tokens(request):
                return None
            if request.py_request_id != request_ids[index] or count != request.context_chunk_size:
                raise ValueError("Query plan does not match packed context rows")
            if not request.is_dummy:
                window = self._owner(request)
                # A reused prefix contributes no Q. Only computed rows count toward coverage.
                begin = request.context_current_position
                end = begin + count
                if not 0 <= begin <= end <= window.end:
                    raise ValueError("Context rows outside the query window's prompt")
                first = max(0, window.end - self.spec.width)
                start = max(begin, first)
                if start < end:
                    length = end - start
                    column = start - first
                    spans.append(
                        _Span(
                            window,
                            offset + start - begin,
                            window.slot * self.spec.width + column,
                            length,
                            ((1 << length) - 1) << column,
                        )
                    )
            offset += count
        return QueryCapture(self, tuple(spans)) if spans else None

    @contextmanager
    def query_window(self, request: LlmRequest, layer: int) -> Iterator[torch.Tensor | None]:
        """Borrow complete [tokens, local heads, head dim] rows, or yield None if unavailable."""
        buffer = self.layers.get(layer)
        if buffer is None:
            yield None
            return
        owner = self._owner(request)
        width = min(self.spec.width, owner.end)
        if owner.coverage.get(layer, 0) != (1 << width) - 1:
            yield None
            return
        with self.buffers.access(buffer):
            yield owner.rows[layer]

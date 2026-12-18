# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped compression inputs for the PyTorch decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

import torch

from ..pyexecutor import device_copy
from ..pyexecutor.ced_replay import encoder_replay_tokens
from .buffers import CompressionBuffers

if TYPE_CHECKING:
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine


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


@dataclass(frozen=True)
class SparseSelectionSpec:
    """Describe a logical sparse selection. No backend exports selections yet."""

    layers: tuple[int, ...]
    unit: Literal["token", "compressed_row", "block"]
    phase: Literal["context", "generation"]
    required: bool = False

    def availability(self) -> Literal["unavailable", "borrowed", "summary"]:
        if self.required:
            raise ValueError(f"No sparse selection provider for {self.phase} {self.unit} indices")
        return "unavailable"


@runtime_checkable
class QueryProvider(Protocol):
    """Declare local prefill queries that can be published after RoPE and before absorption."""

    def post_rope_query_layouts(self) -> dict[int, tuple[int, int, torch.dtype]]:
        """Map decoder layer IDs to local head count, head width and dtype."""
        ...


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
        buffer = self.windows.layers.get(layer)
        if buffer is None or query.dtype != buffer.matrix.dtype:
            return
        # A packed projection can have trailing K/V, gate and index columns.
        # A head view must describe the full main query, with no per-head padding.
        if query.ndim == 3:
            if query.shape[1:] != buffer.rows.shape[2:] or query.stride(1) != query.shape[2]:
                return
        elif query.ndim != 2 or query.shape[1] < buffer.matrix.shape[1]:
            return
        tail = self.spans[-1]
        if (
            query.stride(-1) != 1
            or query.stride(0) < buffer.matrix.shape[1]
            or query.shape[0] < tail.source + tail.count
        ):
            return
        with buffer.access() as stream:
            for span in self.spans:
                window = span.window
                if self.windows.owners[window.slot] is not window:
                    raise RuntimeError("Stale query capture plan")
                device_copy.copy_rows(
                    device_copy.CopySite.KVCC_QUERY,
                    buffer.matrix,
                    query,
                    src_start=span.source,
                    dst_start=span.destination,
                    count=span.count,
                    stream=stream,
                )
                window.coverage[layer] = window.coverage.get(layer, 0) | span.mask


class QueryWindows:
    """Hold query rows across chunks. A new window object starts a new slot generation."""

    def __init__(
        self,
        spec: QueryWindowSpec,
        buffers: CompressionBuffers,
        geometry: dict[int, tuple[int, int, torch.dtype]],
    ) -> None:
        self.spec = spec
        self.owners: list[_Window | None] = [None] * buffers.capacity if geometry else []
        self.layers = {
            layer: buffers.allocate_window(spec.width, heads, dim, dtype=dtype)
            for layer, (heads, dim, dtype) in geometry.items()
        }

    @classmethod
    def bind(
        cls,
        spec: QueryWindowSpec,
        model_engine: ModelEngine,
        *,
        capacity: int,
        is_disagg: bool,
    ) -> QueryWindows:
        """Bind only requested layers with a declared source. Never change model dispatch."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        args = model_engine.llm_args
        mapping = model_engine.mapping
        # Each rank observes its own rows and heads. No communication or replay is added.
        eligible = (
            mapping.cp_size == 1
            and mapping.pp_size == 1
            and not is_disagg
            and model_engine.spec_config is None
            and args.prefill_cuda_graph_backend == PrefillCudaGraphBackend.DISABLED
            and args.torch_compile_config is None
        )
        geometry = {}
        if eligible:
            requested = set(spec.layers)
            for module in model_engine.model.modules():
                if not isinstance(module, QueryProvider):
                    continue
                for layer, layout in module.post_rope_query_layouts().items():
                    if layer not in requested:
                        continue
                    if layer in geometry:
                        # Never mix coverage from different producers for one logical layer.
                        del geometry[layer]
                        requested.remove(layer)
                    else:
                        geometry[layer] = layout
        buffers = CompressionBuffers(capacity, torch.device("cuda"))
        return cls(spec, buffers, geometry)

    def start(self, request: LlmRequest) -> None:
        if not self.layers:
            return
        slot = request.py_seq_slot
        if slot is None or not 0 <= slot < len(self.owners):
            raise ValueError("Invalid query capture slot")
        # The live prompt can include replayed tokens after preemption.
        end = request.prompt_len
        width = min(self.spec.width, end)
        rows = {layer: buffer.rows[slot, :width] for layer, buffer in self.layers.items()}
        self.owners[slot] = _Window(request, slot, end, rows)

    def close(self) -> None:
        for buffer in self.layers.values():
            buffer.close()

    def release(self, request: LlmRequest) -> None:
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
        with buffer.access():
            yield owner.rows[layer]

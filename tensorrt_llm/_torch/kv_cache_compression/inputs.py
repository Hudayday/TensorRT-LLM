# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Request-scoped compression inputs for the PyTorch decoder."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import torch

from ..pyexecutor import device_copy
from .buffers import CompressionBuffers, RequestBuffer

if TYPE_CHECKING:
    from ..pyexecutor.llm_request import LlmRequest
    from ..pyexecutor.model_engine import ModelEngine


@dataclass(frozen=True)
class QueryWindowSpec:
    """Request the tail of the current prefill, including tokens replayed after a pause."""

    layers: tuple[int, ...]
    width: int
    required: bool = True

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
    required: bool = True

    def availability(self) -> Literal["unavailable", "borrowed", "summary"]:
        if self.required:
            raise ValueError(f"No sparse selection provider for {self.phase} {self.unit} indices")
        return "unavailable"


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

    def record(self, layer: int, query: torch.Tensor, *, has_positions: bool) -> None:
        """Copy the Q columns of packed [tokens, Q] or [tokens, Q+K+V] rows."""
        buffer = self.windows.layers.get(layer)
        if buffer is None:
            return
        if not has_positions:
            raise ValueError("Query capture requires post-RoPE positions")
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
        self.owners: list[_Window | None] = [None] * buffers.capacity
        self.layers = {
            layer: RequestBuffer(buffers.allocate(spec.width, heads, dim, dtype=dtype))
            for layer, (heads, dim, dtype) in geometry.items()
        }

    @classmethod
    def bind(
        cls,
        spec: QueryWindowSpec,
        model_engine: ModelEngine,
        *,
        capacity: int,
        block_reuse: bool,
        is_disagg: bool,
    ) -> QueryWindows:
        """Admit dense attention layers that expose their final Q after preprocessing."""
        from tensorrt_llm.llmapi.llm_args import PrefillCudaGraphBackend

        from ..attention.attention import Attention
        from ..attention.qk_norm_attention import QKNormRoPEAttention

        if (
            model_engine.mapping.world_size != 1
            or block_reuse
            or is_disagg
            or model_engine.spec_config is not None
        ):
            raise ValueError(
                "Query capture requires one rank without block reuse, disaggregation or speculative decoding"
            )
        args = model_engine.llm_args
        if (
            args.prefill_cuda_graph_backend != PrefillCudaGraphBackend.DISABLED
            or args.torch_compile_config is not None
        ):
            raise ValueError("Query capture requires eager prefill")
        geometry = {}
        for module in model_engine.model.modules():
            if not isinstance(module, Attention) or module.layer_idx not in spec.layers:
                continue
            layer = module.layer_idx
            if layer in geometry:
                raise ValueError(f"Ambiguous query capture layer {layer}")
            if (
                module.sparse_attn_hooks is not None
                or module.rope_fusion
                or module.rotary_emb is None
                or type(module).forward is not Attention.forward
                or (isinstance(module, QKNormRoPEAttention) and module.skip_rope)
                or type(module).apply_rope
                not in (Attention.apply_rope, QKNormRoPEAttention.apply_rope)
                or type(module).preprocess_qkv
                not in (Attention.preprocess_qkv, QKNormRoPEAttention.preprocess_qkv)
            ):
                raise ValueError(f"Layer {layer} does not expose dense post-RoPE Q")
            geometry[layer] = module.num_heads, module.head_dim, module.qkv_proj.dtype
        missing = set(spec.layers) - geometry.keys()
        if missing:
            raise ValueError(f"No standard attention for query capture layers {sorted(missing)}")
        return cls(
            spec,
            CompressionBuffers(capacity, torch.device("cuda", torch.cuda.current_device())),
            geometry,
        )

    def start(self, request: LlmRequest) -> None:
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
        spans = []
        offset = 0
        for index, request in enumerate(requests):
            count = lengths[index]
            if request.py_request_id != request_ids[index] or count != request.context_chunk_size:
                raise ValueError("Query plan does not match packed context rows")
            if not request.is_dummy:
                window = self._owner(request)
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
        """Borrow [min(width, prompt length), local heads, head dim] on the current stream."""
        owner = self._owner(request)
        buffer = self.layers[layer]
        width = min(self.spec.width, owner.end)
        if owner.coverage.get(layer, 0) != (1 << width) - 1:
            if self.spec.required:
                raise RuntimeError(f"Incomplete post-RoPE query window for layer {layer}")
            yield None
            return
        with buffer.access():
            yield owner.rows[layer]

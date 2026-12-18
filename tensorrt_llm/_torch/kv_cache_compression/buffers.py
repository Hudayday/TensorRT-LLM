# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded storage for compression inputs and score workspaces."""

from collections.abc import Iterator
from contextlib import contextmanager

import torch


class CompressionBuffers:
    """Allocate resident rows and order access to tensors that cross CUDA streams."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._last_use: dict[torch.Tensor, torch.cuda.Event | None] = {}

    def allocate(
        self,
        *shape: int,
        dtype: torch.dtype,
        rows_per_request: int = 1,
        fill: int | None = None,
        ordered: bool = False,
    ) -> torch.Tensor:
        """Return a tensor. Ordered tensors use access() for cross-stream reads and writes."""
        size = (self.capacity * rows_per_request, *shape)
        if fill is None:
            rows = torch.empty(size, dtype=dtype, device=self.device)
        else:
            rows = torch.full(size, fill, dtype=dtype, device=self.device)
        if ordered:
            stream = torch.cuda.current_stream(rows.device) if rows.is_cuda else None
            self._last_use[rows] = stream.record_event() if stream is not None else None
        return rows

    def batch_workspace(self, resident: torch.Tensor, count: int) -> torch.Tensor:
        """Keep the compiled single-request workspace intact during batch allocation."""
        if count > self.capacity:
            raise ValueError("Score workspace exceeds batch capacity")
        return torch.empty(resident.numel() * count, dtype=resident.dtype, device=self.device)

    @contextmanager
    def access(self, rows: torch.Tensor) -> Iterator[torch.cuda.Stream | None]:
        """Order each allocation independently. Views expire on exit."""
        if rows not in self._last_use:
            raise RuntimeError("Unordered compression buffer or buffer already in use")
        stream = torch.cuda.current_stream(rows.device) if rows.is_cuda else None
        event = self._last_use[rows]
        if event is not None:
            stream.wait_event(event)
        del self._last_use[rows]
        try:
            yield stream
        finally:
            self._last_use[rows] = event
            if event is not None:
                event.record(stream)

    def close(self) -> None:
        """Wait for outstanding copies and borrowed views at shutdown."""
        for event in self._last_use.values():
            if event is not None:
                event.synchronize()
        self._last_use.clear()

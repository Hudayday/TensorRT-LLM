# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded storage for compression inputs and score workspaces."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch


class CompressionBuffers:
    """Allocate resident rows and order access to tensors that cross CUDA streams."""

    def __init__(self, capacity: int, device: torch.device) -> None:
        self.capacity = capacity
        self.device = device
        self._last_use: dict[torch.Tensor, torch.cuda.Event | None] = {}
        self._in_use: set[torch.Tensor] = set()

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
            event = torch.cuda.Event() if rows.is_cuda else None
            if event is not None:
                event.record(torch.cuda.current_stream(rows.device))
            self._last_use[rows] = event
        return rows

    def batch_workspace(self, resident: torch.Tensor, count: int) -> torch.Tensor:
        """Keep the compiled single-request workspace intact during batch allocation."""
        if count > self.capacity:
            raise ValueError("Score workspace exceeds batch capacity")
        return torch.empty(resident.numel() * count, dtype=resident.dtype, device=self.device)

    @contextmanager
    def access(self, rows: torch.Tensor) -> Iterator[torch.cuda.Stream | None]:
        """Order each allocation independently. Views expire on exit."""
        if rows in self._in_use:
            raise RuntimeError("Compression buffer already in use")
        event = self._last_use[rows]
        stream = torch.cuda.current_stream(rows.device) if event is not None else None
        if stream is not None:
            stream.wait_event(event)
        self._in_use.add(rows)
        try:
            yield stream
        finally:
            self._in_use.remove(rows)
            if event is not None:
                event.record(stream)

    def close(self) -> None:
        """Wait for outstanding copies and borrowed views at shutdown."""
        for event in self._last_use.values():
            if event is not None:
                event.synchronize()
        self._last_use.clear()

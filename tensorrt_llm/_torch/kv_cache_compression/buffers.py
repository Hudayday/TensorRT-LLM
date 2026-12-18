# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded storage for compression inputs and score workspaces."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class CompressionBuffers:
    """Allocate distinct resident rows for a fixed number of requests or sequence slots."""

    capacity: int
    device: torch.device

    def allocate(
        self,
        *shape: int,
        dtype: torch.dtype,
        rows_per_request: int = 1,
        fill: int | None = None,
    ) -> torch.Tensor:
        """Bind independent rows for the full capacity before compilation."""
        size = (self.capacity * rows_per_request, *shape)
        if fill is None:
            return torch.empty(size, dtype=dtype, device=self.device)
        return torch.full(size, fill, dtype=dtype, device=self.device)

    def allocate_window(self, width: int, *shape: int, dtype: torch.dtype) -> _WindowBuffer:
        """Give each request a fixed window with ordered access across streams."""
        return _WindowBuffer(self.allocate(width, *shape, dtype=dtype))

    def batch_workspace(self, resident: torch.Tensor, count: int) -> torch.Tensor:
        """Keep the compiled single-request workspace intact during batch allocation."""
        if count > self.capacity:
            raise ValueError("Score workspace exceeds batch capacity")
        return torch.empty(resident.numel() * count, dtype=resident.dtype, device=self.device)


class _WindowBuffer:
    """Reuse slot storage only after the previous writer or reader has finished."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows
        self.matrix = rows.view(rows.shape[0] * rows.shape[1], -1)
        self._last_use = torch.cuda.Event() if rows.is_cuda else None
        if self._last_use is not None:
            self._last_use.record(torch.cuda.current_stream(rows.device))
        self._in_use = False

    @contextmanager
    def access(self) -> Iterator[torch.cuda.Stream | None]:
        """Order reads and writes on the caller's stream. Views expire on exit."""
        if self._in_use:
            raise RuntimeError("Compression buffer already in use")
        event = self._last_use
        stream = torch.cuda.current_stream(self.rows.device) if event is not None else None
        if stream is not None:
            stream.wait_event(event)
        self._in_use = True
        try:
            yield stream
        finally:
            self._in_use = False
            if event is not None:
                event.record(stream)

    def close(self) -> None:
        """Wait for outstanding copies and borrowed views at shutdown."""
        if self._last_use is not None:
            self._last_use.synchronize()

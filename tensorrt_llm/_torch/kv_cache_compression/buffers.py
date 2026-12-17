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

    def allocate(self, *shape: int, dtype: torch.dtype, rows_per_request: int = 1) -> torch.Tensor:
        """Bind [capacity * rows_per_request, *shape] before kernel compilation."""
        return torch.empty(
            (self.capacity * rows_per_request, *shape), dtype=dtype, device=self.device
        )

    @staticmethod
    def batch_workspace(resident: torch.Tensor, request_count: int) -> torch.Tensor:
        """Extend a flat single-request workspace without replacing its compiled address."""
        return torch.empty(
            resident.numel() * request_count, dtype=resident.dtype, device=resident.device
        )


class RequestBuffer:
    """Reuse slot storage only after the previous writer or reader has finished."""

    def __init__(self, rows: torch.Tensor) -> None:
        self._rows = rows
        self._last_use = torch.cuda.Event() if rows.is_cuda else None
        if self._last_use is not None:
            self._last_use.record(torch.cuda.current_stream(rows.device))
        self._in_use = False

    @contextmanager
    def access(self) -> Iterator[torch.Tensor]:
        """Order reads and writes on the caller's stream. Views expire on exit."""
        if self._in_use:
            raise RuntimeError("Compression buffer already in use")
        event = self._last_use
        stream = torch.cuda.current_stream(self._rows.device) if event is not None else None
        if stream is not None:
            stream.wait_event(event)
        self._in_use = True
        try:
            yield self._rows
        finally:
            self._in_use = False
            if event is not None:
                event.record(stream)

"""Bounded host staging shared by weight transfers and training updates."""
from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Mapping


@dataclass
class HostBatch:
    tensors: dict[str, Any]
    nbytes: int
    pool: "PinnedPool"
    released: bool = False

    def release(self) -> None:
        """Call on CPU only after every transfer using these buffers completed."""
        with self.pool.lock:
            if self.released:
                return
            self.tensors.clear()
            self.pool.used_bytes -= self.nbytes
            self.released = True


class PinnedPool:
    """Bounded, explicitly leased host staging; persistent storage is pageable.

    Allocations fail rather than silently pinning unbounded host memory. The
    task compiler must gate prefetch according to this budget. CPU execution
    uses ordinary host buffers and the same accounting.
    """

    def __init__(self, capacity_bytes: int, *, pin: bool) -> None:
        if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes <= 0:
            raise ValueError("Pinned staging capacity must be a positive integer")
        self.capacity_bytes = capacity_bytes
        self.pin = pin
        self.used_bytes = 0
        self.peak_bytes = 0
        self.lock = RLock()

    def allocate(self, templates: Mapping[str, Any], *, copy: bool = False) -> HostBatch:
        import torch

        size = sum(t.numel() * t.element_size() for t in templates.values())
        with self.lock:
            if size > self.capacity_bytes - self.used_bytes:
                raise MemoryError(
                    f"Host staging needs {size} bytes; {self.used_bytes}/{self.capacity_bytes} "
                    "already leased. Increase the budget or reduce prefetch concurrency."
                )
            buffers: dict[str, Any] = {}
            for name, template in templates.items():
                if copy and template.device.type != "cpu":
                    raise ValueError("CPU staging may only copy from a completed CPU tensor")
                buffers[name] = torch.empty(
                    tuple(template.shape), dtype=template.dtype, device="cpu", pin_memory=self.pin
                )
                if copy:
                    buffers[name].copy_(template)
            self.used_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.used_bytes)
            return HostBatch(buffers, size, self)

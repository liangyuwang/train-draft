"""Explicit shared host arenas for unrelated training rank processes.

The mapping is shared, not pinned. Each GPU uses its own bounded pinned D2H
slots; CPU accumulation enters the arena lock after DMA completion. No tensor
package is imported until storage is constructed.
"""
from __future__ import annotations

from contextlib import contextmanager
import mmap
import os
import struct
import tempfile
import threading
from typing import Any, ContextManager, Iterator, Mapping, Protocol

from ..core.topology import MemoryDomain


class SharedArena(Protocol):
    """Coherent CPU-addressable storage and a domain-wide lock/version epoch.

    Each participating rank maps the same allocation. Unlocking makes writes
    visible to later locked readers; epoch changes and zeroing are shared.
    The provider owns mapping lifetime, and callers retire every tensor view
    before closing. Fast transport alone does not satisfy this contract.
    """

    tensor: Any

    def lock(self) -> ContextManager[None]: ...
    def ensure_version(self, version: int) -> None: ...
    def reset_version(self, version: int = -1) -> None: ...
    def close(self) -> None: ...


class SharedMemoryBackend(Protocol):
    """Explicit storage capability for a declared shared-memory domain.

    validate() performs local setup checks without allocating or entering a
    subgroup collective. create() is called by all members of the bucket's
    replica-group/domain intersection; it must coordinate allocation failures
    before any participant returns or raises. The result is a contiguous 1-D
    CPU tensor of the requested numel/dtype with SharedArena's coherence,
    locking and epoch semantics, locally accessible by every participant.
    """

    def validate(self, domain: MemoryDomain, rank_hosts: Mapping[int, int]) -> None: ...
    def create(
        self, numel: int, dtype: Any, *, domain: MemoryDomain,
        rank: int, owner: int, group: Any,
    ) -> SharedArena: ...


class PosixSharedMemoryBackend:
    """Ordinary single-host coherent memory, implemented by mmap and flock."""

    def validate(self, domain: MemoryDomain, rank_hosts: Mapping[int, int]) -> None:
        if not isinstance(domain, MemoryDomain):
            raise TypeError("Shared storage requires a MemoryDomain")
        if os.name != "posix":
            raise RuntimeError("POSIX shared memory requires mmap and file-lock support")
        if len(domain.ranks) > 1:
            if set(domain.ranks) - rank_hosts.keys():
                raise ValueError("POSIX shared memory requires physical-host metadata for every domain member")
            if len({rank_hosts[rank] for rank in domain.ranks}) != 1:
                raise ValueError("POSIX shared memory cannot span physical hosts; declare a capable custom backend")

    def create(
        self, numel: int, dtype: Any, *, domain: MemoryDomain,
        rank: int, owner: int, group: Any,
    ) -> SharedArena:
        if rank not in domain.ranks or owner not in domain.ranks:
            raise ValueError("Shared allocation participants must belong to its memory domain")
        return HostArena.create(numel, dtype, rank=rank, owner=owner, group=group)


class HostArena:
    """One host's flat tensor, shared epoch and process/thread write exclusion.

    All local members call ``create`` in the same order during initialization.
    The temporary path is unlinked once every member mapped it; open mapping
    and lock descriptors keep it alive without a resource-tracker process.
    Callers must retire all tensor views before closing the arena.
    """

    _HEADER_BYTES = 64

    def __init__(self, tensor: Any, mapping: mmap.mmap, descriptor: int) -> None:
        self.tensor = tensor
        self._mapping = mapping
        self._descriptor = descriptor
        self._thread_lock = threading.RLock()
        self._lock_depth = 0
        self._closed = False

    @classmethod
    def create(
        cls, numel: int, dtype: Any, *, rank: int = 0, owner: int = 0, group: Any = None,
    ) -> HostArena:
        """Create one shared allocation; ``owner`` is a global rank in ``group``.

        ``group=None`` means a local singleton, never the default world group.
        Distributed groups must contain only ranks on the same physical host.
        File creation/mapping failures are exchanged before any member returns.
        """
        import torch

        if os.name != "posix":
            raise RuntimeError("Shared host accumulation requires POSIX mmap and file locks")
        if type(numel) is not int or numel <= 0:
            raise ValueError("Shared host arena size must be a positive integer")
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        if dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
            raise ValueError("Shared host arenas require a supported floating dtype")
        if group is None and rank != owner:
            raise ValueError("A singleton host arena must be owned by its local rank")
        size = cls._HEADER_BYTES + numel * torch.empty((), dtype=dtype).element_size()
        dist = None
        if group is not None:
            import torch.distributed as dist

        path: str | None = None
        descriptor = -1
        mapping = None
        tensor = None
        creation_error = None
        if rank == owner:
            try:
                descriptor, path = tempfile.mkstemp(prefix="tierweave-host-")
                os.ftruncate(descriptor, size)
                os.pwrite(descriptor, struct.pack("q", -1), 0)
            except Exception as error:
                creation_error = f"{type(error).__name__}: {error}"
        payload: list[Any] = [(path, creation_error, numel, str(dtype))]
        try:
            if dist is not None:
                dist.broadcast_object_list(payload, src=owner, group=group)
            path, creation_error, expected_numel, expected_dtype = payload[0]
            if creation_error is not None:
                raise RuntimeError(f"Cannot create shared host arena: {creation_error}")
            error_message = None
            try:
                if (numel, str(dtype)) != (expected_numel, expected_dtype):
                    raise ValueError("Local host arena size/dtype differs between ranks")
                if descriptor < 0:
                    descriptor = os.open(path, os.O_RDWR | getattr(os, "O_NOFOLLOW", 0))
                if os.fstat(descriptor).st_size != size:
                    raise ValueError("Local host arena size/dtype differs between ranks")
                mapping = mmap.mmap(descriptor, size, access=mmap.ACCESS_WRITE)
                tensor = torch.frombuffer(mapping, dtype=dtype, count=numel, offset=cls._HEADER_BYTES)
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}"
            errors = [error_message]
            if dist is not None:
                errors = [None] * dist.get_world_size(group)
                dist.all_gather_object(errors, error_message, group=group)
            if any(error is not None for error in errors):
                raise RuntimeError(f"Cannot map shared host arena on all local ranks: {errors}")
            return cls(tensor, mapping, descriptor)
        except BaseException:
            tensor = None
            if mapping is not None:
                mapping.close()
            if descriptor >= 0:
                os.close(descriptor)
            raise
        finally:
            if rank == owner and path is not None:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Serialize CPU writers across both processes and local worker threads."""
        import fcntl

        with self._thread_lock:
            if self._closed:
                raise RuntimeError("Shared host arena is closed")
            if self._lock_depth == 0:
                fcntl.flock(self._descriptor, fcntl.LOCK_EX)
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
                if self._lock_depth == 0:
                    fcntl.flock(self._descriptor, fcntl.LOCK_UN)

    def ensure_version(self, version: int) -> None:
        """Under ``lock``, clear once before the first contribution of a step."""
        if type(version) is not int or version < 0:
            raise ValueError("Gradient version must be a nonnegative integer")
        # RLock ownership is kept explicit rather than relying on a private
        # threading API. Each caller enters this method inside its lock scope.
        with self._thread_lock:
            if self._closed or self._lock_depth == 0:
                raise RuntimeError("Gradient epoch changes require the host arena lock")
            epoch = struct.unpack_from("q", self._mapping)[0]
            if epoch > version:
                raise RuntimeError("A stale gradient contribution cannot overwrite a newer step")
            if epoch < version:
                self.tensor.zero_()
                struct.pack_into("q", self._mapping, 0, version)

    def close(self) -> None:
        """Close after DMA, collectives, CPU readers and all tensor views retire."""
        with self._thread_lock:
            if self._closed:
                return
            if self._lock_depth:
                raise RuntimeError("Cannot close a locked host arena")
            self.tensor = None
            self._mapping.close()
            os.close(self._descriptor)
            self._closed = True

    def reset_version(self, version: int = -1) -> None:
        """Reset a drained accumulator during coordinated checkpoint restore.

        The caller holds ``lock`` and has retired all prior-step producers and
        communication. Restore must complete on every local rank before any
        new contribution is admitted; this is not an asynchronous step reset.
        """
        if type(version) is not int or version < -1:
            raise ValueError("Reset gradient epoch must be -1 or a nonnegative integer")
        with self._thread_lock:
            if self._closed or self._lock_depth == 0:
                raise RuntimeError("Gradient epoch changes require the host arena lock")
            self.tensor.zero_()
            struct.pack_into("q", self._mapping, 0, version)


__all__ = ["HostArena", "SharedArena", "SharedMemoryBackend", "PosixSharedMemoryBackend"]

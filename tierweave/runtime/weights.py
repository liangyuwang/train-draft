"""Weight storage, transfer leases and versioned publication.

This runtime layer owns only compute-weight copies. It has no gradient, master
parameter, optimizer or model dependencies. The caller establishes task ordering
and waits for transfer completion before CPU reads, releases and commits.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from threading import RLock
from typing import Any, Iterable, Mapping

from ..core import TaskContext
from .memory import HostBatch, PinnedPool

DEFAULT_MAX_PINNED_BYTES = 1 << 30


class Residency(str, Enum):
    RESIDENT = "resident"
    STREAMED = "streamed"


@dataclass(frozen=True)
class WeightSpec:
    """Compute-weight identity and the global rank that supplies publications."""

    key: str
    owner_rank: int = 0
    residency: Residency = Residency.RESIDENT
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("A weight needs a nonempty string identity")
        if isinstance(self.owner_rank, bool) or not isinstance(self.owner_rank, int) or self.owner_rank < 0:
            raise ValueError("A weight owner must be a nonnegative global rank")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("Unsupported weight dtype")
        if not isinstance(self.residency, Residency):
            raise TypeError("residency must be a Residency enum")


@dataclass
class WeightEntry:
    spec: WeightSpec
    backing: Any
    version: int = 0
    backing_version: int = 0
    gpu_version: int = 0
    gpu_weight: Any = None
    active_leases: int = 0
    pending_version: int | None = None


@dataclass
class WeightStaging:
    keys: tuple[str, ...]
    version: int
    host: HostBatch

    def release(self) -> None:
        self.host.release()


@dataclass
class WeightLease:
    tensors: dict[str, Any]
    keys: tuple[str, ...]
    version: int
    released: bool = False
    buffers: HostBatch | None = None


@dataclass
class PublicationStaging:
    key: str
    version: int
    host: HostBatch

    def release(self) -> None:
        self.host.release()


@dataclass
class HostPublication:
    key: str
    version: int
    tensor: Any
    host: HostBatch
    consumed: bool = False


class WeightStore:
    """One rank's CPU backing and optional resident device weight copies.

    Registration allocates compute-dtype weights only. Publication is explicit:
    the source prepares the next backing version, replicas receive it, and each
    rank commits after D2H completion and old-reader retirement. A pending
    publication blocks new readers on sources and receiving replicas alike.
    """

    def __init__(self, device: Any = "cuda", rank: int = 0, max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES) -> None:
        import torch

        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("rank must be a nonnegative integer")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.rank = rank
        self.entries: dict[str, WeightEntry] = {}
        self.pool = PinnedPool(max_pinned_bytes, pin=self.device.type == "cuda")
        self.device_pool: PinnedPool | None = None
        self.slots_configured = False
        self.lock = RLock()

    def register(self, spec: WeightSpec, initial: Any) -> WeightEntry:
        import torch

        with self.lock, torch.no_grad():
            if not isinstance(spec, WeightSpec):
                raise TypeError("spec must be a WeightSpec")
            if spec.key in self.entries:
                raise ValueError(f"Duplicate weight identity: {spec.key}")
            if not isinstance(initial, torch.Tensor) or initial.device.type != "cpu" or not initial.is_floating_point():
                raise ValueError("Register floating CPU tensors before device execution starts")
            if initial.numel() == 0:
                raise ValueError("Empty weights are unsupported")
            backing = initial.detach().to(dtype=getattr(torch, spec.dtype)).clone(memory_format=torch.contiguous_format)
            entry = WeightEntry(
                spec, backing,
                gpu_weight=backing.to(self.device, copy=True) if spec.residency == Residency.RESIDENT else None,
            )
            self.entries[spec.key] = entry
            return entry

    def require_version(self, version: int) -> None:
        """Require an idle, published weight version before starting new work."""
        with self.lock:
            for entry in self.entries.values():
                if (entry.version != version or entry.backing_version != version
                        or entry.active_leases or entry.pending_version is not None):
                    raise RuntimeError("Weights have stale versions, active readers or a pending publication")

    def require_drained(self) -> None:
        """Check transfer/reader retirement without implicitly synchronizing CUDA."""
        with self.lock:
            if (self.pool.active_leases or (self.device_pool is not None and self.device_pool.active_leases)
                    or any(entry.active_leases for entry in self.entries.values())):
                raise RuntimeError("Weight operation requires a drained runtime and no staging leases")

    def stage_weights(self, keys: Iterable[str], version: int) -> WeightStaging:
        """CPU task: copy streamed weights into bounded pinned staging."""
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            for key in keys:
                entry = self.entries[key]
                if entry.version != version or entry.backing_version != version:
                    raise RuntimeError(f"Stale backing version for {key}: expected {version}")
                if entry.pending_version is not None:
                    raise RuntimeError(f"Cannot read {key} while a new publication is pending")
            templates = {
                key: self.entries[key].backing for key in keys
                if self.entries[key].spec.residency == Residency.STREAMED
            }
            return WeightStaging(keys, version, self.pool.allocate(
                templates, copy=True, group="weights" if self.slots_configured and templates else None))

    def load_weights(self, staging: WeightStaging, ctx: TaskContext) -> WeightLease:
        """H2D task: create a lease usable after this task's completion event."""
        if staging.host.released:
            raise RuntimeError("Weight staging has already been released")
        tensors: dict[str, Any] = {}
        buffers = None
        with self.lock:
            streamed = {key: staging.host.tensors[key] for key in staging.keys
                        if self.entries[key].spec.residency == Residency.STREAMED}
            if streamed and self.device_pool is not None:
                buffers = self.device_pool.allocate(streamed, group="weights")
            for key in staging.keys:
                entry = self.entries[key]
                if (entry.version != staging.version or entry.backing_version != staging.version
                        or entry.pending_version is not None):
                    raise RuntimeError(f"Weight version changed while staging {key}")
                if entry.spec.residency == Residency.RESIDENT:
                    if entry.gpu_version != staging.version:
                        raise RuntimeError(f"GPU publication not committed for {key}")
                    tensors[key] = entry.gpu_weight
                else:
                    if buffers is None:
                        tensors[key] = staging.host.tensors[key].to(self.device, non_blocking=True, copy=True)
                    else:
                        tensors[key] = buffers.tensors[key]
                        tensors[key].copy_(staging.host.tensors[key], non_blocking=True)
            for key in staging.keys:
                self.entries[key].active_leases += 1
        lease = WeightLease(tensors, staging.keys, staging.version, buffers=buffers)
        ctx.retain(staging, lease)
        return lease

    def release_weights(self, lease: WeightLease) -> None:
        """CPU task after all consumers complete, including saved-tensor users."""
        with self.lock:
            if lease.released:
                return
            if any(self.entries[key].active_leases < 1 for key in lease.keys):
                raise RuntimeError("Weight lease accounting underflow")
            for key in lease.keys:
                self.entries[key].active_leases -= 1
            lease.tensors.clear()
            if lease.buffers is not None:
                lease.buffers.release()
            lease.released = True

    def prepare_publication(self, key: str, value: Any, version: int) -> None:
        """Replace the source's CPU backing; readers stay blocked until commit.

        The caller owns the numerical update and provides its completed CPU
        value. Conversion to the registered compute dtype happens here.
        """
        import torch

        with self.lock, torch.no_grad():
            entry = self.entries[key]
            if self.rank != entry.spec.owner_rank:
                raise RuntimeError("Only the publication source may replace CPU backing")
            if (entry.active_leases or entry.pending_version is not None
                    or version != entry.version + 1 or entry.backing_version != entry.version):
                raise RuntimeError("Publication preparation conflicts with readers or version ordering")
            if (not isinstance(value, torch.Tensor) or value.device.type != "cpu"
                    or not value.is_floating_point() or value.shape != entry.backing.shape):
                raise ValueError("Publication source must be a matching floating CPU tensor")
            entry.backing.copy_(value)
            entry.backing_version = version
            entry.pending_version = version

    def publication_stage(self, key: str, version: int) -> PublicationStaging:
        """CPU task: stage source weights and mark replicas as pending readers."""
        with self.lock:
            entry = self.entries[key]
            if version != entry.version + 1 or entry.pending_version not in (None, version):
                raise RuntimeError("Publication must advance exactly one weight version")
            if self.rank == entry.spec.owner_rank:
                if entry.backing_version != version or entry.pending_version != version:
                    raise RuntimeError("Prepare source backing before publication")
                templates = {key: entry.backing}
            else:
                templates = {}
            host = self.pool.allocate(templates, copy=True)
            entry.pending_version = version
            return PublicationStaging(key, version, host)

    def load_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        """H2D task: return a source payload or matching replica receive buffer."""
        import torch

        with self.lock:
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            entry = self.entries[staging.key]
            if staging.version != entry.version + 1 or entry.pending_version != staging.version:
                raise RuntimeError("Publication staging has a stale version")
            if entry.active_leases:
                raise RuntimeError("Publication must wait for old readers to retire")
            if entry.spec.residency is Residency.RESIDENT:
                tensor = entry.gpu_weight
            else:
                tensor = torch.empty(entry.backing.shape, dtype=entry.backing.dtype, device=self.device)
            if self.rank == entry.spec.owner_rank:
                tensor.copy_(staging.host.tensors[staging.key], non_blocking=True)
        ctx.retain(staging, tensor)
        return tensor

    def copy_publication_to_cpu(self, key: str, version: int, tensor: Any, ctx: TaskContext) -> HostPublication:
        """D2H task after broadcast; refresh each replica's CPU backing copy."""
        with self.lock:
            entry = self.entries[key]
            if version != entry.version + 1 or entry.pending_version not in (None, version):
                raise RuntimeError("Published tensor has a stale version")
            if self.rank == entry.spec.owner_rank and entry.backing_version != version:
                raise RuntimeError("Source backing does not match the publication version")
            if tuple(tensor.shape) != tuple(entry.backing.shape) or tensor.dtype != entry.backing.dtype:
                raise ValueError("Published tensor shape/dtype differs from the registered weight")
            if entry.spec.residency is Residency.RESIDENT and tensor is not entry.gpu_weight:
                raise ValueError("Resident publication must use the registered device storage")
            host = self.pool.allocate({key: tensor})
            host.tensors[key].copy_(tensor, non_blocking=True)
            entry.pending_version = version
        result = HostPublication(key, version, tensor, host)
        ctx.retain(result)
        return result

    def commit_publication(self, publication: HostPublication) -> int:
        """CPU task after copy completion; permit the next version's readers."""
        import torch

        with self.lock, torch.no_grad():
            entry = self.entries[publication.key]
            if publication.consumed or publication.host.released:
                raise RuntimeError("Publication already consumed")
            if (entry.active_leases or publication.version != entry.version + 1
                    or entry.pending_version != publication.version):
                raise RuntimeError("Publication conflicts with active readers or version ordering")
            if self.rank == entry.spec.owner_rank and entry.backing_version != publication.version:
                raise RuntimeError("Source backing and publication versions disagree")
            entry.backing.copy_(publication.host.tensors[publication.key])
            if entry.spec.residency == Residency.RESIDENT:
                entry.gpu_version = publication.version
            entry.version = publication.version
            entry.backing_version = publication.version
            entry.pending_version = None
            publication.tensor = None
            publication.host.release()
            publication.consumed = True
            return entry.version

    def commit_local_publication(self, key: str, version: int, tensor: Any = None) -> int:
        """Commit the source backing when the caller proved it has no replicas.

        Streamed weights need no device publication. Resident weights supply
        the completed H2D tensor; the CPU task must wait for that transfer before
        calling this method. Neither path reads a redundant D2H copy of the
        source backing that ``prepare_publication`` already updated.
        """
        import torch

        with self.lock:
            entry = self.entries[key]
            if self.rank != entry.spec.owner_rank:
                raise RuntimeError("Only the publication source may commit a local publication")
            if (entry.active_leases or version != entry.version + 1
                    or entry.pending_version != version or entry.backing_version != version):
                raise RuntimeError("Local publication conflicts with readers or version ordering")
            if entry.spec.residency == Residency.RESIDENT:
                if (not isinstance(tensor, torch.Tensor) or tensor.device != entry.gpu_weight.device
                        or tensor.shape != entry.backing.shape or tensor.dtype != entry.backing.dtype
                        or tensor is not entry.gpu_weight):
                    raise ValueError("Resident publication requires its matching completed device tensor")
                entry.gpu_version = version
            elif tensor is not None:
                raise ValueError("Streamed local publication does not require a device tensor")
            entry.version = version
            entry.pending_version = None
            return entry.version

    def restore(self, key: str, backing: Any, version: int) -> None:
        """Restore one weight at an explicitly drained initialization boundary."""
        self.restore_many({key: (backing, version)})

    def restore_many(self, values: Mapping[str, tuple[Any, int]]) -> None:
        """Validate a complete restore payload before replacing any weight.

        Check reader/transfer retirement once for the store, so restoring P
        parameters remains O(P). Resident copies refresh synchronously; pending
        publication state is cleared only for restored keys.
        """
        import torch

        with self.lock, torch.no_grad():
            self.require_drained()
            payload = dict(values)
            for key, (backing, version) in payload.items():
                entry = self.entries[key]
                if isinstance(version, bool) or not isinstance(version, int) or version < 0:
                    raise ValueError("Weight versions must be nonnegative integers")
                if (not isinstance(backing, torch.Tensor) or backing.device.type != "cpu"
                        or backing.shape != entry.backing.shape or backing.dtype != entry.backing.dtype):
                    raise ValueError(f"Restored weight shape, dtype, or device mismatch for {key}")
            for key, (backing, version) in payload.items():
                entry = self.entries[key]
                entry.backing.copy_(backing)
                entry.version = version
                entry.backing_version = version
                entry.pending_version = None
                if entry.spec.residency == Residency.RESIDENT:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.gpu_version = version

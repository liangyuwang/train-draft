"""Weight storage, transfer leases and versioned publication.

This runtime layer owns only compute-weight copies. It has no gradient, master
parameter, optimizer or model dependencies. The caller establishes task ordering
and waits for transfer completion before CPU reads, releases and commits.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from threading import RLock
from weakref import WeakMethod, ref
from typing import Any, Iterable, Mapping, TypeVar

from ..core import TaskContext
from ..core.precision import DEFAULT_WEIGHT_DTYPE
from ..core.weights import WEIGHT_STORAGE_DTYPES
from ..core.cache import VersionedDict
from ..core.parameter_layout import ParameterLayoutIndex
from .memory import HostBatch, PinnedPool
from .backends.device import prepare_device_operations
from .parameter_layout import (
    allocate_layout_batch, complete_layouts, copy_layout_tensors, packed_view, split_packed,
)
from .profiling import profile_lock

DEFAULT_MAX_PINNED_BYTES = 1 << 30
_CONVERTIBLE_DTYPES = frozenset({"float16", "bfloat16", "float32"})


def _validate_source(value: Any, spec: WeightSpec, shape: Any = None, *,
                     device: Any = None, exact: bool = False) -> None:
    """Validate physical storage without interpreting encoded bytes or scales."""
    import torch

    if (not isinstance(value, torch.Tensor) or value.is_nested or value.layout != torch.strided
            or value.is_quantized or value.numel() == 0
            or (value.device.type != "cpu" if device is None else value.device != device)):
        location = "CPU" if device is None else str(device)
        raise ValueError(f"Weight sources must be nonempty dense strided {location} tensors")
    if shape is not None and tuple(value.shape) != tuple(shape):
        raise ValueError("Weight source shape differs from the registered physical tensor")
    if exact or spec.dtype not in _CONVERTIBLE_DTYPES:
        if str(value.dtype).removeprefix("torch.") != spec.dtype:
            raise ValueError("Weight sources must match the registered dtype; raw storage is never quantized")
    elif not value.is_floating_point():
        raise ValueError("Floating compute weights require a floating source")


class Residency(str, Enum):
    RESIDENT = "resident"
    STREAMED = "streamed"


@dataclass(frozen=True)
class WeightSpec:
    """Physical compute-weight tensor and its publication source.

    Encoded payloads and scales have separate ordinary tensor identities. Their
    mathematical grouping and interpretation belong to the computation adapter.
    """

    key: str
    owner_rank: int = 0
    residency: Residency = Residency.RESIDENT
    dtype: str = DEFAULT_WEIGHT_DTYPE

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("A weight needs a nonempty string identity")
        if isinstance(self.owner_rank, bool) or not isinstance(self.owner_rank, int) or self.owner_rank < 0:
            raise ValueError("A weight owner must be a nonnegative global rank")
        if self.dtype not in WEIGHT_STORAGE_DTYPES:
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
    # The weight and its training bucket share one reservation. A prepared
    # owner can have a pending version before choosing a transfer path.
    _publication: _PublicationTransfer | None = field(default=None, init=False, repr=False, compare=False)

    def _require_publication(self, path: str) -> _PublicationTransfer:
        if self._publication is None or self._publication.path != path:
            raise RuntimeError("Publication must use its original transfer path")
        return self._publication

    def bind_storage_guard(self, notify: Any) -> None:
        """Invalidate an owner's views on replacement through either entry."""
        self._storage_changed = WeakMethod(notify)

    def __setattr__(self, name: str, value: Any) -> None:
        changed = (name in {"backing", "gpu_weight"} and name in self.__dict__
                   and self.__dict__[name] is not value)
        object.__setattr__(self, name, value)
        if changed:
            reference = getattr(self, "_storage_changed", None)
            notify = None if reference is None else reference()
            if notify is not None:
                notify()


_Handle = TypeVar("_Handle", bound="_WeightHandle")


class _WeightHandle:
    """Only the original handle may retire a reader or transfer at its issuer."""

    _owner: ref | None = None

    def _issued_by(self: _Handle, owner: Any) -> _Handle:
        # A copied record must not acquire a second right to retire the same
        # reader. Weak references keep completed handles from pinning a store.
        if self._owner is not None:
            raise RuntimeError("Weight handle already has an owner")
        self._owner = ref(owner)
        self._original = ref(self)
        return self

    def _require_owner(self, owner: Any = None) -> None:
        # Direct staging release needs only the original handle, even if the
        # issuing store is gone. Store operations also check the receiver.
        if self._owner is None or self._original() is not self or (owner is not None and self._owner() is not owner):
            raise RuntimeError("Weight handle is not the original issued by this owner")


@dataclass
class WeightStaging(_WeightHandle):
    keys: tuple[str, ...]
    version: int
    host: HostBatch

    def release(self) -> None:
        self._require_owner()
        self.host.release()


@dataclass
class _WeightStagingRead(_WeightHandle):
    """Short source lease, acquired before releasing the store's metadata lock.

    Consume exactly once with ``copy``. Readers protect backing/version changes
    only during the CPU copy; the resulting staging is revalidated at H2D load.
    """

    store: WeightStore
    keys: tuple[str, ...]
    version: int
    templates: dict[str, Any]
    group: str | None
    started: bool = False

    def copy(self) -> WeightStaging:
        self._require_owner(self.store)
        with profile_lock(self.store.lock, "weights.store"):
            if self.started:
                raise RuntimeError("A staging read may only be consumed once")
            self.started = True
        try:
            host = allocate_layout_batch(self.store.pool, self.templates, self.store.parameter_layout_index,
                                         copy=True, group=self.group)
            return WeightStaging(self.keys, self.version, host)._issued_by(self.store)
        finally:
            with profile_lock(self.store.lock, "weights.store"):
                for key in self.templates:
                    self.store.entries[key].active_leases -= 1
                self.templates.clear()


@dataclass
class WeightLease(_WeightHandle):
    tensors: dict[str, Any]
    keys: tuple[str, ...]
    version: int
    released: bool = False
    buffers: HostBatch | None = None
    parameter_layouts: tuple[Any, ...] = ()
    device_operations: Any = None

    def __post_init__(self) -> None:
        # A lease owns its mapping. Tensor data remains owned by its store/slot.
        # Replacements invalidate derived pointer metadata; in-place storage
        # rebinding while a lease is active is outside the weight-view contract.
        self.tensors = VersionedDict(self.tensors)
        self.tensors._stable_storage_owner = ref(self)
        self._storage_token = None
        self._storage_ids = frozenset()
        self._layout_token = None
        self._layout_names = {}

    @property
    def layout_by_name(self) -> Mapping[str, Any]:
        if self._layout_token is not self.parameter_layouts:
            self._layout_names = {layout.name: layout for layout in self.parameter_layouts}
            self._layout_token = self.parameter_layouts
        return self._layout_names

    def storage_aliases(self, value: Any) -> bool:
        import torch

        if self.released:
            raise RuntimeError("Cannot inspect a released weight lease")
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type == "meta":
            return False
        tensors = self.tensors
        token = (id(tensors), tensors.revision) if isinstance(tensors, VersionedDict) else None
        if token is None or token != self._storage_token:
            self._storage_ids = frozenset(
                (weight.device, weight.untyped_storage().data_ptr()) for weight in tensors.values()
                if isinstance(weight, torch.Tensor) and weight.layout == torch.strided
                and weight.device.type != "meta")
            self._storage_token = token
        return (value.device, value.untyped_storage().data_ptr()) in self._storage_ids


def lease_owns_storage(lease: Any, value: Any) -> bool:
    """Lease-scoped alias query with a conservative legacy WeightView fallback."""
    method = getattr(lease, "storage_aliases", None)
    if callable(method):
        return method(value)
    import torch

    if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type == "meta":
        return False
    pointer = value.untyped_storage().data_ptr()
    return any(weight.device == value.device and weight.layout == torch.strided
               and weight.untyped_storage().data_ptr() == pointer for weight in lease.tensors.values())


@dataclass
class PublicationStaging(_WeightHandle):
    key: str
    version: int
    host: HostBatch

    def release(self) -> None:
        self._require_owner()
        self.host.release()


@dataclass
class HostPublication(_WeightHandle):
    key: str
    version: int
    tensor: Any
    host: HostBatch
    consumed: bool = False


class _PublicationTransfer:
    """Reserve a publication path without extending the device allocation."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._payload: ref | None = None

    def bind(self, tensor: Any) -> None:
        if self._payload is not None:
            raise RuntimeError("A streamed publication payload is already allocated")
        self._payload = ref(tensor)

    def validate(self, tensor: Any) -> None:
        if self._payload is None or tensor is None or self._payload() is not tensor:
            raise ValueError("Streamed publication must use its own loaded payload")


class WeightStore:
    """One rank's compute-weight storage and versioned physical copies.

    Registration allocates declared physical storage. FP16/BF16/FP32 targets
    permit floating conversion; raw FP8 and byte targets require exact source
    dtypes and are copied without quantization. Publication is explicit: the
    source prepares the next CPU or resident version, replicas receive it, and
    each rank commits after actual completion and old-reader retirement. A
    pending publication blocks new readers on sources and receiving replicas.
    Resident weights may have an older CPU mirror until explicit materialization.
    """

    def __init__(self, device: Any = "cuda", rank: int = 0, max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES) -> None:
        import torch

        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("rank must be a nonnegative integer")
        self.device_operations = prepare_device_operations(device, torch_module=torch)
        self.device = self.device_operations.device
        self.rank = rank
        self.entries: VersionedDict[str, WeightEntry] = VersionedDict()
        self._receiving: dict[str, WeightEntry] = {}
        self.pool = PinnedPool(max_pinned_bytes, pin=self.device_operations.pin_host_memory)
        self.device_pool: PinnedPool | None = None
        self.slots_configured = False
        self.retained_keys: tuple[str, ...] = ()
        self._retained_key_set: frozenset[str] = frozenset()
        self._retained_buffers: HostBatch | None = None
        self._retained_version: int | None = None
        self.lock = RLock()
        self.parameter_layouts: tuple[Any, ...] = ()
        self._parameter_layout_index = ParameterLayoutIndex(())

    @property
    def parameter_layout_index(self) -> ParameterLayoutIndex:
        layouts = getattr(self, "parameter_layouts", ())
        current = getattr(self, "_parameter_layout_index", None)
        if current is None or current.layouts is not layouts:
            self._parameter_layout_index = ParameterLayoutIndex(layouts)
        return self._parameter_layout_index

    def layouts_for(self, keys: Iterable[str]) -> tuple[Any, ...]:
        return self.parameter_layout_index.complete(tuple(keys))

    def configure_parameter_layouts(self, layouts: Iterable[Any]) -> None:
        """Certify planned backing/resident spans without repacking live weights."""
        from ..core.parameter_layout import ParameterPack

        layouts = tuple(layouts)
        with self.lock:
            self.require_drained()
            if self.slots_configured and layouts != self.parameter_layouts:
                raise ValueError("Configure parameter layouts before buffer slots")
            seen, names = set(), set()
            for layout in layouts:
                if not isinstance(layout, ParameterPack):
                    raise TypeError("Parameter layouts must be ParameterPack descriptions")
                if layout.name in names or seen.intersection(layout.keys):
                    raise ValueError("Parameter layouts must have unique names and disjoint members")
                if not set(layout.keys).issubset(self.entries):
                    raise ValueError("Parameter layout members must identify local weights")
                entries = [self.entries[key] for key in layout.keys]
                if len({(entry.spec.dtype, entry.spec.residency) for entry in entries}) != 1:
                    raise ValueError("A parameter layout requires matching weight dtype/residency")
                retained = self._retained_key_set.intersection(layout.keys)
                if retained and retained != set(layout.keys):
                    raise ValueError("Retained weight selection must include every member of a parameter layout")
                packed_view({key: self.entries[key].backing for key in layout.keys}, layout)
                if entries[0].spec.residency is Residency.RESIDENT:
                    packed_view({key: self.entries[key].gpu_weight for key in layout.keys}, layout)
                seen.update(layout.keys)
                names.add(layout.name)
            self.parameter_layouts = layouts

    def register(self, spec: WeightSpec, initial: Any) -> WeightEntry:
        import torch

        with self.lock, torch.no_grad():
            if not isinstance(spec, WeightSpec):
                raise TypeError("spec must be a WeightSpec")
            if self._receiving:
                raise RuntimeError("Cannot register weights while receiving a new store")
            if spec.key in self.entries:
                raise ValueError(f"Duplicate weight identity: {spec.key}")
            _validate_source(initial, spec)
            backing = initial.detach().to(dtype=getattr(torch, spec.dtype)).clone(memory_format=torch.contiguous_format)
            entry = WeightEntry(
                spec, backing,
                gpu_weight=backing.to(self.device, copy=True) if spec.residency == Residency.RESIDENT else None,
            )
            self.entries[spec.key] = entry
            return entry

    def allocate_received(self, spec: WeightSpec, shape: Iterable[int], version: int) -> Any:
        """Allocate a writable tensor in a private generation. Finish after all writes complete."""
        import torch

        if not isinstance(spec, WeightSpec):
            raise TypeError("spec must be a WeightSpec")
        if type(version) is not int or version < 0:
            raise ValueError("Received weight version must be a nonnegative integer")
        shape = tuple(shape)
        if any(type(n) is not int or n < 1 for n in shape):
            raise ValueError("Received weight shape must have positive integer dimensions")
        with self.lock:
            if self.entries or spec.key in self._receiving:
                raise RuntimeError("Receive requires a fresh store and distinct weight keys")
            if self._receiving and next(iter(self._receiving.values())).version != version:
                raise ValueError("All received weights must belong to the same version")
            dtype = getattr(torch, spec.dtype)
            resident = spec.residency is Residency.RESIDENT
            # A later CUDA generation can start with this store's zero-initialized
            # v0 mirror; materialize_backing refreshes it only on a host read.
            stale = resident and self.device.type == "cuda" and version > 0
            backing = (torch.zeros if stale else torch.empty)(shape, dtype=dtype, device="cpu")
            target = torch.empty(shape, dtype=dtype, device=self.device) if resident else backing
            self._receiving[spec.key] = WeightEntry(
                spec, backing, version=version, backing_version=0 if stale else version,
                gpu_weight=target if resident else None, gpu_version=version if resident else 0)
            return target

    def finish_received(self) -> None:
        """Install all receive tensors together after the caller confirms transport completion."""
        import torch

        with self.lock, torch.no_grad():
            if self.entries or not self._receiving:
                raise RuntimeError("No private generation is ready to finish")
            for entry in self._receiving.values():
                if entry.gpu_weight is not None and entry.backing_version == entry.version:
                    entry.backing.copy_(entry.gpu_weight)
            self.entries.update(self._receiving)
            self._receiving.clear()

    @contextmanager
    def export_weights(self, keys: Iterable[str], version: int):
        """Lease published compute tensors, in place, until the last synchronous transfer returns.

        Call between completed steps on all producers, including ranks sharing
        CPU backing arenas. Streamed keys use backing even when temporarily cached.
        """
        if type(version) is not int or version < 0:
            raise ValueError("Export version must be a nonnegative integer")
        if isinstance(keys, (str, bytes)):
            raise TypeError("Export keys must be a sequence of weight keys")
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            tensors = {}
            for key in keys:
                entry = self.entries[key]
                resident = entry.spec.residency is Residency.RESIDENT
                source_version = entry.gpu_version if resident else entry.backing_version
                if (entry.version != version or source_version != version
                        or not 0 <= entry.backing_version <= version or entry.pending_version is not None):
                    raise RuntimeError(f"Cannot export uncommitted weight {key!r} at version {version}")
                value = entry.gpu_weight if resident else entry.backing
                _validate_source(value, entry.spec, entry.backing.shape,
                                 device=self.device if resident else None, exact=True)
                tensors[key] = value
            for key in keys:
                self.entries[key].active_leases += 1
        try:
            yield tensors
        finally:
            with self.lock:
                for key in keys:
                    self.entries[key].active_leases -= 1
                tensors.clear()

    def require_version(self, version: int) -> None:
        """Require an idle, published weight version before starting new work."""
        with self.lock:
            if self._receiving:
                raise RuntimeError("Received weights have not been published")
            for entry in self.entries.values():
                source_version = entry.gpu_version if entry.spec.residency is Residency.RESIDENT else entry.backing_version
                if (entry.version != version or source_version != version or not 0 <= entry.backing_version <= version
                        or entry.active_leases or entry.pending_version is not None):
                    raise RuntimeError("Weights have stale versions, active readers or a pending publication")

    def require_drained(self) -> None:
        """Check transfer/reader retirement without implicitly synchronizing CUDA."""
        with self.lock:
            if (self.pool.active_leases or (self.device_pool is not None and self.device_pool.active_leases)
                    or any(entry.active_leases for entry in self.entries.values())):
                raise RuntimeError("Weight operation requires a drained runtime and no staging leases")

    def materialize_backing(self, keys: Iterable[str] | None = None) -> None:
        """Refresh stale CPU mirrors at an explicitly drained host-read boundary.

        This synchronous operation is for snapshots or other requested CPU
        consumers, never an implicit part of acquiring a compute-weight view.
        The caller must have completed execution before entering this boundary.
        """
        import torch

        if isinstance(keys, (str, bytes)):
            raise ValueError("Weight keys must be a sequence of identities")
        with self.lock, torch.no_grad():
            self.require_drained()
            if any(entry.pending_version is not None for entry in self.entries.values()):
                raise RuntimeError("Cannot materialize backing while a publication is pending")
            entries = tuple(self.entries[key] for key in (self.entries if keys is None else dict.fromkeys(keys)))
            for entry in entries:
                source_version = entry.gpu_version if entry.spec.residency is Residency.RESIDENT else entry.backing_version
                if (entry.pending_version is not None or source_version != entry.version
                        or not 0 <= entry.backing_version <= entry.version):
                    raise RuntimeError("Cannot materialize backing for an uncommitted weight version")
            for entry in entries:
                if entry.backing_version != entry.version:
                    # Completion is synchronous; a failed copy must never
                    # certify the host mirror as current.
                    entry.backing.copy_(entry.gpu_weight)
                    entry.backing_version = entry.version

    def stage_weights(self, keys: Iterable[str], version: int) -> WeightStaging:
        """CPU task: copy streamed weights into bounded pinned staging."""
        return self.prepare_weight_staging(keys, version).copy()

    def prepare_weight_staging(self, keys: Iterable[str], version: int) -> _WeightStagingRead:
        """Reserve source readers under the metadata lock; copy after unlocking.

        Training may compose its own version validation under this same lock.
        The returned reservation must immediately be consumed with ``copy``.
        """
        keys = tuple(dict.fromkeys(keys))
        with profile_lock(self.lock, "weights.store"):
            for key in keys:
                entry = self.entries[key]
                source_version = entry.gpu_version if entry.spec.residency is Residency.RESIDENT else entry.backing_version
                if entry.version != version or source_version != version or not 0 <= entry.backing_version <= version:
                    raise RuntimeError(f"Stale weight version for {key}: expected {version}")
                if entry.pending_version is not None:
                    raise RuntimeError(f"Cannot read {key} while a new publication is pending")
            templates = {
                key: self.entries[key].backing for key in keys
                if self.entries[key].spec.residency == Residency.STREAMED and key not in self._retained_key_set
            }
            group = "weights" if self.slots_configured and templates else None
            read = _WeightStagingRead(self, keys, version, templates, group)._issued_by(self)
            # Resident/cached keys have no CPU source copy here. Reserving
            # them would falsely block the independent retained-cache load.
            for key in templates:
                self.entries[key].active_leases += 1
            return read

    def acquire_weights(self, keys: Iterable[str], version: int) -> WeightLease:
        """Acquire already resident/retained weights without an empty transfer.

        Reader, publication and version checks match load_weights. The caller
        must depend on retained-cache loading before acquiring retained readers.
        """
        keys = tuple(dict.fromkeys(keys))
        tensors = {}
        with profile_lock(self.lock, "weights.store"):
            for key in keys:
                entry = self.entries[key]
                if (entry.version != version or not 0 <= entry.backing_version <= version
                        or (entry.spec.residency is Residency.STREAMED and entry.backing_version != version)
                        or entry.pending_version is not None):
                    raise RuntimeError(f"Weight version changed while acquiring {key}")
                if entry.spec.residency is Residency.RESIDENT:
                    if entry.gpu_version != version:
                        raise RuntimeError(f"GPU publication not committed for {key}")
                    tensors[key] = entry.gpu_weight
                elif key in self._retained_key_set:
                    if self._retained_buffers is None or self._retained_version != version:
                        raise RuntimeError("Load retained weights for this version before acquiring a reader")
                    tensors[key] = self._retained_buffers.tensors[key]
                else:
                    raise ValueError("Direct weight acquisition requires resident or retained weights")
            for key in keys:
                self.entries[key].active_leases += 1
        return WeightLease(tensors, keys, version, parameter_layouts=self.layouts_for(keys),
                           device_operations=self.device_operations)._issued_by(self)

    def load_weights(self, staging: WeightStaging, ctx: TaskContext) -> WeightLease:
        """H2D task: create a lease usable after this task's completion event."""
        staging._require_owner(self)
        if staging.host.released:
            raise RuntimeError("Weight staging has already been released")
        tensors: dict[str, Any] = {}
        buffers = None
        with profile_lock(self.lock, "weights.store"):
            streamed = {key: staging.host.tensors[key] for key in staging.keys
                        if self.entries[key].spec.residency == Residency.STREAMED
                        and key not in self._retained_key_set}
            if any(key in self._retained_key_set for key in staging.keys) and (
                    self._retained_buffers is None or self._retained_version != staging.version):
                raise RuntimeError("Load retained weights for this version before acquiring a reader")
            for key in staging.keys:
                entry = self.entries[key]
                if (entry.version != staging.version or not 0 <= entry.backing_version <= staging.version
                        or (entry.spec.residency is Residency.STREAMED and entry.backing_version != staging.version)
                        or entry.pending_version is not None):
                    raise RuntimeError(f"Weight version changed while staging {key}")
                if entry.spec.residency == Residency.RESIDENT:
                    if entry.gpu_version != staging.version:
                        raise RuntimeError(f"GPU publication not committed for {key}")
            # A completed staging copy is only a snapshot, not a live reader.
            # Reject every stale member before reserving a device slot or
            # enqueueing any H2D, including a later stale member in the batch.
            if streamed and self.device_pool is not None:
                buffers = allocate_layout_batch(self.device_pool, streamed, self.parameter_layout_index, group="weights")
            streamed_tensors = {} if buffers is None else buffers.tensors
            if streamed:
                if buffers is not None:
                    copy_layout_tensors(streamed_tensors, streamed, self.parameter_layout_index, non_blocking=True)
                else:
                    # Legacy unpooled transfers still allocate one device span
                    # per declared pack; logical views keep that span alive.
                    for layout in self.layouts_for(streamed):
                        source = packed_view(streamed, layout)
                        packed = source.to(self.device, non_blocking=True, copy=True)
                        streamed_tensors.update(split_packed(packed, layout))
                    for key, tensor in streamed.items():
                        if key not in streamed_tensors:
                            streamed_tensors[key] = tensor.to(self.device, non_blocking=True, copy=True)
            for key in staging.keys:
                entry = self.entries[key]
                if entry.spec.residency == Residency.RESIDENT:
                    tensors[key] = entry.gpu_weight
                elif key in self._retained_key_set:
                    tensors[key] = self._retained_buffers.tensors[key]
                else:
                    tensors[key] = streamed_tensors[key]
            for key in staging.keys:
                self.entries[key].active_leases += 1
        lease = WeightLease(tensors, staging.keys, staging.version, buffers=buffers,
                            parameter_layouts=self.layouts_for(staging.keys),
                            device_operations=self.device_operations)._issued_by(self)
        ctx.retain(staging, lease)
        return lease

    def configure_retained_weights(self, keys: Iterable[str]) -> None:
        """Bind the preallocated cache's identity at a drained setup boundary."""
        if isinstance(keys, (str, bytes)):
            raise ValueError("Retained weight keys must be a sequence of parameter keys")
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            self.require_drained()
            if any(key not in self.entries for key in keys):
                raise ValueError("Retained weight keys must identify local parameters")
            retained = tuple(key for key in keys if self.entries[key].spec.residency is Residency.STREAMED)
            selected = set(retained)
            for layout in self.parameter_layouts:
                overlap = selected.intersection(layout.keys)
                if overlap and overlap != set(layout.keys):
                    raise ValueError("Retained weight selection must include every member of a parameter layout")
            if self.slots_configured and retained != self.retained_keys:
                raise ValueError("Rebuild the store to change retained weight keys")
            self.retained_keys = retained
            self._retained_key_set = frozenset(self.retained_keys)

    def stage_retained_weights(self, version: int) -> WeightStaging:
        """Stage the configured streamed weights for a caller-selected version."""
        return self.prepare_retained_staging(version).copy()

    def prepare_retained_staging(self, version: int) -> _WeightStagingRead:
        """Reserve the retained cache's CPU sources before an unlocked copy."""
        with profile_lock(self.lock, "weights.store"):
            if not self.slots_configured or self.device_pool is None or not self.retained_keys:
                raise RuntimeError("Retained weights require a configured nonempty cache")
            if self._retained_buffers is not None:
                raise RuntimeError("Retire the previous retained cache before staging another version")
            for key in self.retained_keys:
                entry = self.entries[key]
                if (entry.active_leases or entry.version != version or entry.backing_version != version
                        or entry.pending_version is not None):
                    raise RuntimeError("Retained weight staging conflicts with readers or versions")
            read = _WeightStagingRead(self, self.retained_keys, version,
                                      {key: self.entries[key].backing for key in self.retained_keys},
                                      "retained_weights")._issued_by(self)
            for key in self.retained_keys:
                self.entries[key].active_leases += 1
            return read

    def load_retained_weights(self, staging: WeightStaging, ctx: TaskContext) -> None:
        """H2D once; every cache consumer must depend on this task's completion."""
        staging._require_owner(self)
        with self.lock:
            if (staging.host.released or staging.keys != self.retained_keys
                    or staging.host.slot_group != "retained_weights"):
                raise RuntimeError("Retained staging is released or belongs to a different cache")
            if self._retained_buffers is not None or self.device_pool is None:
                raise RuntimeError("Retained cache is unavailable or still in use")
            for key in staging.keys:
                entry = self.entries[key]
                if (entry.active_leases or entry.version != staging.version
                        or entry.backing_version != staging.version or entry.pending_version is not None):
                    raise RuntimeError("Retained weights changed while staging")
            buffers = allocate_layout_batch(self.device_pool, staging.host.tensors,
                                            self.parameter_layout_index, group="retained_weights")
            copy_layout_tensors(buffers.tensors, staging.host.tensors, self.parameter_layout_index, non_blocking=True)
            self._retained_buffers = buffers
            self._retained_version = staging.version
        ctx.retain(staging, buffers)

    def release_retained_weights(self) -> None:
        """CPU retirement after all cache consumers and their reader leases finish."""
        with self.lock:
            if any(self.entries[key].active_leases for key in self.retained_keys):
                raise RuntimeError("Retained weights still have active readers")
            if self._retained_buffers is not None:
                self._retained_buffers.release()
                self._retained_buffers = None
            self._retained_version = None

    def release_weights(self, lease: WeightLease) -> None:
        """CPU task after all consumers complete, including saved-tensor users."""
        lease._require_owner(self)
        with self.lock:
            if lease.released:
                return
            if any(self.entries[key].active_leases < 1 for key in lease.keys):
                raise RuntimeError("Weight lease accounting underflow")
            for key in lease.keys:
                self.entries[key].active_leases -= 1
            lease.tensors.clear()
            if hasattr(lease.tensors, "_packed_views"):
                lease.tensors._packed_views = None
            if hasattr(lease.tensors, "_stable_storage_owner"):
                lease.tensors._stable_storage_owner = None
            if lease.buffers is not None:
                lease.buffers.release()
            lease.released = True

    def prepare_resident_publication(
        self, key: str, version: int, ctx: TaskContext, value: Any = None,
    ) -> Any:
        """Reserve a fixed resident target and optionally copy its source.

        A missing value exposes the target for receive or unchanged publication.
        The caller owns communication and must commit only after actual device
        and transport completion. CPU backing is untouched.
        """
        import torch

        if type(version) is not int or version < 1:
            raise ValueError("Publication must advance to a positive integer version")
        with self.lock, torch.no_grad():
            entry = self.entries[key]
            if entry.spec.residency is not Residency.RESIDENT:
                raise ValueError("Direct device publication requires resident weights")
            if (entry.active_leases or entry.pending_version is not None
                    or version != entry.version + 1 or entry.gpu_version != entry.version
                    or not 0 <= entry.backing_version <= entry.version):
                raise RuntimeError("Resident publication conflicts with readers or version ordering")
            _validate_source(entry.gpu_weight, entry.spec, entry.backing.shape, device=self.device, exact=True)
            if value is not None:
                if self.rank != entry.spec.owner_rank:
                    raise RuntimeError("Only the publication source may supply resident weights")
                _validate_source(value, entry.spec, entry.backing.shape, device=self.device)
            tensor = entry.gpu_weight
            entry.pending_version = version
            entry._publication = _PublicationTransfer("device")
            ctx.retain(tensor)
            if value is not None:
                ctx.retain(value)
                tensor.copy_(value, non_blocking=True)
            return tensor

    def commit_resident_publication(self, key: str, version: int, tensor: Any) -> int:
        """CPU commit after device/communication completion, without a host copy."""
        if type(version) is not int or version < 1:
            raise ValueError("Publication must advance to a positive integer version")
        with self.lock:
            entry = self.entries[key]
            if entry.spec.residency is not Residency.RESIDENT or tensor is not entry.gpu_weight:
                raise ValueError("Resident publication must commit its fixed device storage")
            _validate_source(tensor, entry.spec, entry.backing.shape, device=self.device, exact=True)
            if (entry.active_leases or version != entry.version + 1
                    or entry.pending_version != version or entry.gpu_version != entry.version
                    or not 0 <= entry.backing_version <= entry.version):
                raise RuntimeError("Resident commit conflicts with readers or version ordering")
            entry._require_publication("device")
            entry.version = entry.gpu_version = version
            entry.pending_version = None
            entry._publication = None
            return version

    def prepare_publication(self, key: str, value: Any, version: int) -> None:
        """Replace the source's CPU backing; readers stay blocked until commit.

        The caller owns the numerical update and provides its completed CPU
        value. Floating targets retain explicit conversion; raw storage must
        already have its registered dtype.
        """
        import torch

        with self.lock, torch.no_grad():
            entry = self.entries[key]
            if self.rank != entry.spec.owner_rank:
                raise RuntimeError("Only the publication source may replace CPU backing")
            source_version = entry.gpu_version if entry.spec.residency is Residency.RESIDENT else entry.backing_version
            if (entry.active_leases or entry.pending_version is not None
                    or version != entry.version + 1 or source_version != entry.version
                    or not 0 <= entry.backing_version <= entry.version):
                raise RuntimeError("Publication preparation conflicts with readers or version ordering")
            _validate_source(value, entry.spec, entry.backing.shape)
            entry.backing.copy_(value)
            entry.backing_version = version
            entry.pending_version = version

    def publication_stage(self, key: str, version: int) -> PublicationStaging:
        """CPU task: stage source weights and mark replicas as pending readers."""
        with self.lock:
            entry = self.entries[key]
            if version != entry.version + 1 or entry.pending_version not in (None, version):
                raise RuntimeError("Publication must advance exactly one weight version")
            if entry._publication is not None:
                raise RuntimeError("Weight publication is already in progress")
            if self.rank == entry.spec.owner_rank:
                if entry.backing_version != version or entry.pending_version != version:
                    raise RuntimeError("Prepare source backing before publication")
                templates = {key: entry.backing}
            else:
                templates = {}
            host = self.pool.allocate(templates, copy=True)
            entry.pending_version = version
            entry._publication = _PublicationTransfer("weight")
            return PublicationStaging(key, version, host)._issued_by(self)

    def load_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        """H2D task: return a source payload or matching replica receive buffer."""
        import torch

        staging._require_owner(self)
        with self.lock:
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            entry = self.entries[staging.key]
            if staging.version != entry.version + 1 or entry.pending_version != staging.version:
                raise RuntimeError("Publication staging has a stale version")
            if entry.active_leases:
                raise RuntimeError("Publication must wait for old readers to retire")
            transfer = entry._require_publication("weight")
            if entry.spec.residency is Residency.RESIDENT:
                tensor = entry.gpu_weight
            else:
                tensor = torch.empty(entry.backing.shape, dtype=entry.backing.dtype, device=self.device)
                transfer.bind(tensor)
            if self.rank == entry.spec.owner_rank:
                tensor.copy_(staging.host.tensors[staging.key], non_blocking=True)
        ctx.retain(staging, tensor)
        return tensor

    def copy_publication_to_cpu(self, key: str, version: int, tensor: Any, ctx: TaskContext) -> HostPublication:
        """D2H task after broadcast; refresh each replica's CPU backing copy."""
        import torch

        with self.lock:
            entry = self.entries[key]
            if version != entry.version + 1 or entry.pending_version not in (None, version):
                raise RuntimeError("Published tensor has a stale version")
            if self.rank == entry.spec.owner_rank and entry.backing_version != version:
                raise RuntimeError("Source backing does not match the publication version")
            if (not isinstance(tensor, torch.Tensor) or tensor.is_nested or tensor.layout != torch.strided
                    or tensor.is_quantized or tensor.device != self.device
                    or tuple(tensor.shape) != tuple(entry.backing.shape) or tensor.dtype != entry.backing.dtype):
                raise ValueError("Published tensor shape, dtype, layout or device differs from the registered weight")
            if entry.spec.residency is Residency.RESIDENT and tensor is not entry.gpu_weight:
                raise ValueError("Resident publication must use the registered device storage")
            # A streamed replica can supply an external receive buffer directly.
            # Once staging starts, only its locally allocated transfer is valid.
            if entry._publication is not None:
                transfer = entry._require_publication("weight")
                if entry.spec.residency is Residency.STREAMED:
                    transfer.validate(tensor)
            host = self.pool.allocate({key: tensor})
            host.tensors[key].copy_(tensor, non_blocking=True)
            entry.pending_version = version
            if entry._publication is None:
                entry._publication = _PublicationTransfer("weight")
        result = HostPublication(key, version, tensor, host)._issued_by(self)
        ctx.retain(result)
        return result

    def commit_publication(self, publication: HostPublication) -> int:
        """CPU task after copy completion; permit the next version's readers."""
        import torch

        publication._require_owner(self)
        with self.lock, torch.no_grad():
            entry = self.entries[publication.key]
            if publication.consumed or publication.host.released:
                raise RuntimeError("Publication already consumed")
            if (entry.active_leases or publication.version != entry.version + 1
                    or entry.pending_version != publication.version):
                raise RuntimeError("Publication conflicts with active readers or version ordering")
            if self.rank == entry.spec.owner_rank and entry.backing_version != publication.version:
                raise RuntimeError("Source backing and publication versions disagree")
            entry._require_publication("weight")
            entry.backing.copy_(publication.host.tensors[publication.key])
            if entry.spec.residency == Residency.RESIDENT:
                entry.gpu_version = publication.version
            entry.version = publication.version
            entry.backing_version = publication.version
            entry.pending_version = None
            entry._publication = None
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
            if entry._publication is not None:
                entry._require_publication("weight")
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
            entry._publication = None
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
                _validate_source(backing, entry.spec, entry.backing.shape, exact=True)
            for key, (backing, version) in payload.items():
                entry = self.entries[key]
                entry.backing.copy_(backing)
                entry.version = version
                entry.backing_version = version
                entry.pending_version = None
                entry._publication = None
                if entry.spec.residency == Residency.RESIDENT:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.gpu_version = version

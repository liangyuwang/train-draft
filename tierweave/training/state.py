"""Training state composed with the shared weight-transfer runtime.

Gradient buffers, owner FP32 masters, optimizer states and checkpoint semantics
live here. WeightStore owns compute-weight copies, transfer leases and published
versions; it can be used without constructing any of this training state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import ctypes
import hashlib
import math
import traceback
import warnings
from typing import Any, Iterable, Mapping, Sequence

from ..core import TaskContext
from ..core.precision import DEFAULT_WEIGHT_DTYPE
from .precision_contracts import DEFAULT_GRAD_STORAGE_DTYPE
from .optimizer_contracts import OptimizerPlan
from .layout import BucketLayout, BucketLayoutPlan, ParameterRegion, PersistentBufferSpec
from ..runtime.memory import HostBatch, PinnedPool
from ..runtime.profiling import profile_lock, profile_span
from ..runtime.host_memory import PosixSharedMemoryBackend, SharedArena, SharedMemoryBackend
from ..runtime.weights import (
    DEFAULT_MAX_PINNED_BYTES, HostPublication, PublicationStaging, Residency, WeightEntry, WeightLease,
    WeightSpec, WeightStaging, WeightStore,
)
from .buffers import TEMPORARY_DEVICE_SLOT_GROUPS, buffer_slot_bytes, buffer_slot_layouts
from .optimizers import OptimizerConfig, get_optimizer


def _tensor_fingerprint(tensor: Any) -> tuple[Any, ...]:
    """Bounded host reads at setup/checkpoint boundaries; never a step operation."""
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    size = value.numel() * value.element_size()
    for offset in range(0, size, 1 << 20):
        digest.update(ctypes.string_at(value.data_ptr() + offset, min(1 << 20, size - offset)))
    return tuple(value.shape), str(value.dtype), digest.hexdigest()


@dataclass(frozen=True)
class ParameterSpec:
    """One complete registered parameter with this rank's optimizer owner.

    A block may register multiple parameters with different owners. Ownership
    and offload move whole units; they do not split a matrix across ranks.
    A planned optimizer subgroup resolves this owner locally; the global layout
    retains every state replica and its canonical norm owner. The adapter is
    responsible for registering the intended complete Muon
    matrix or batch of matrices rather than an unreported external slice.
    """

    key: str
    owner_rank: int = 0
    residency: Residency = Residency.RESIDENT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    dtype: str = DEFAULT_WEIGHT_DTYPE
    gradient_residency: str = "device"
    master_weight_residency: str = "cpu"
    optimizer_state_residency: str = "cpu"
    grad_storage_dtype: str = DEFAULT_GRAD_STORAGE_DTYPE

    def __post_init__(self) -> None:
        WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")
        if self.gradient_residency not in {"device", "cpu"}:
            raise ValueError("gradient_residency must be device or cpu")
        if self.master_weight_residency not in {"device", "cpu"}:
            raise ValueError("master_weight_residency must be device or cpu")
        if self.optimizer_state_residency not in {"device", "cpu"}:
            raise ValueError("optimizer_state_residency must be device or cpu")
        if self.grad_storage_dtype not in {"float32", "bfloat16"}:
            raise ValueError("grad_storage_dtype must be float32 or bfloat16")
        if self.gradient_residency == "cpu" and self.grad_storage_dtype != "float32":
            raise ValueError("CPU gradients require float32 storage")
        if self.master_weight_residency == "device" and self.residency is not Residency.RESIDENT:
            raise ValueError("Device master weights require resident compute weights")

    def weight_spec(self) -> WeightSpec:
        return WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)


@dataclass
class ParameterEntry:
    """Training state with an explicit view of its shared weight entry."""

    spec: ParameterSpec
    weight: WeightEntry
    gradient: Any
    master: Any = None
    optimizer_state: dict[str, Any] = field(default_factory=dict)
    optimizer_step: int = 0
    master_version: int = 0

    @property
    def backing(self) -> Any:
        return self.weight.backing

    @backing.setter
    def backing(self, value: Any) -> None:
        self.weight.backing = value

    @property
    def version(self) -> int:
        return self.weight.version

    @version.setter
    def version(self, value: int) -> None:
        self.weight.version = value

    @property
    def gpu_version(self) -> int:
        return self.weight.gpu_version

    @gpu_version.setter
    def gpu_version(self, value: int) -> None:
        self.weight.gpu_version = value

    @property
    def gpu_weight(self) -> Any:
        return self.weight.gpu_weight

    @gpu_weight.setter
    def gpu_weight(self, value: Any) -> None:
        self.weight.gpu_weight = value

    @property
    def active_leases(self) -> int:
        return self.weight.active_leases

    @active_leases.setter
    def active_leases(self, value: int) -> None:
        self.weight.active_leases = value


@dataclass
class OptimizerStaging:
    key: str
    version: int
    step: int
    host: HostBatch

    def release(self) -> None:
        self.host.release()


@dataclass
class DeviceOptimizerState:
    key: str
    version: int
    step: int
    states: dict[str, Any]
    buffers: HostBatch | None = None

    def release(self) -> None:
        """CPU cleanup after the optimizer kernel no longer uses these states."""
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()


@dataclass
class DeviceUpdate:
    key: str
    version: int
    step: int
    direction: Any
    states: dict[str, Any]
    buffers: HostBatch | None = None

    def release(self) -> None:
        """CPU cleanup after D2H copies finish."""
        self.direction = None
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()


@dataclass
class HostUpdate:
    key: str
    version: int
    step: int
    host: HostBatch
    consumed: bool = False


@dataclass
class GradientTransfer:
    version: int
    keys: tuple[str, ...]
    host: HostBatch
    gradients: dict[str, Any] = field(default_factory=dict)


@dataclass
class CpuOptimizerUpdate:
    key: str
    version: int
    step: int
    directions: dict[str, Any]
    states: dict[str, dict[str, Any]]
    host_input: HostBatch | None = None
    device_input: HostBatch | None = None
    device_output: HostBatch | None = None
    host_output: HostBatch | None = None
    consumed: bool = False


@dataclass
class ComponentOptimizerUpdate:
    """Bounded candidate update when master weights or state live on device.

    Authoritative tensors remain unchanged until commit_component_device and
    apply_component_update run after global acceptance and old-reader retirement.
    """

    key: str
    version: int
    step: int
    coefficient: float
    host_input: HostBatch | None = None
    device_input: HostBatch | None = None
    device_output: HostBatch | None = None
    host_output: HostBatch | None = None
    inputs: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    loaded: bool = False
    computed: bool = False
    device_committed: bool = False
    copied: bool = False
    consumed: bool = False


class ParameterStore:
    """One rank's training state, with weights delegated to WeightStore.

    Owner ranks are global ranks. Every replica must register the same initial
    value or explicitly synchronize before training. Only owners allocate FP32
    master parameters and optimizer state on their independently declared
    CPU/device placements. CPU gradients use FP32 storage; device gradients
    may use FP32 or BF16 storage with FP32 arithmetic in accumulation kernels.
    Backward gradients are transient inputs to that accumulation buffer.
    """

    def __init__(self, device: Any = "cuda", rank: int = 0, max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES) -> None:
        self.weights = WeightStore(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        self.entries: dict[str, ParameterEntry] = {}
        self.layout_plan: BucketLayoutPlan | None = None
        self.buckets: dict[str, BucketLayout] = {}
        self.bucket_order: tuple[str, ...] = ()
        self.arenas: dict[str, Any] = {}
        self._bucket_backings: dict[str, Any] = {}
        self._bucket_gradients: dict[str, Any] = {}
        self._bucket_residents: dict[str, Any] = {}
        self._publication_buffers: dict[str, HostBatch] = {}
        self._slot_signature: Any = None
        self._host_arenas: dict[str, SharedArena] = {}
        self._gradient_arenas: dict[str, SharedArena] = {}
        self._gradient_version = -1
        self._communicator: Any = None
        self._cpu_publication_mirrors: dict[str, tuple[int, HostBatch]] = {}
        self._bf16_gradient_warning_emitted = False

    def _warn_bf16_gradients(self, keys: Iterable[str]) -> None:
        """Warn once during allocation setup, including callers without a policy."""
        keys = tuple(sorted(set(keys)))
        if not keys or self._bf16_gradient_warning_emitted:
            return
        shown = ", ".join(keys[:8])
        if len(keys) > 8:
            shown += f", ... ({len(keys)} parameters)"
        warnings.warn(
            f"BF16 gradient storage for {shown}: each FP32 addition rounds back to BF16. "
            "Small contributions can be lost and later FP32 conversion cannot recover them; "
            "validate convergence for the target training configuration. "
            "Device gradient collectives also use the declared BF16 buffer dtype, not guaranteed FP32 arithmetic.",
            RuntimeWarning, stacklevel=3,
        )
        self._bf16_gradient_warning_emitted = True

    @classmethod
    def from_plan(
        cls, plan: BucketLayoutPlan, parameter_specs: Mapping[str, ParameterSpec],
        initial_values: Mapping[str, Any], *, device: Any = "cuda", rank: int = 0,
        max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES,
        communicator: Any = None,
        shared_memory_backends: Mapping[str, SharedMemoryBackend] | None = None,
    ) -> ParameterStore:
        """Allocate final arenas once; the plan is authoritative for ownership.

        Initial FP32 masters are copied from the original CPU values, never
        reconstructed from rounded compute backing. Nonlocal values are ignored.
        The built-in POSIX provider supports single-host memory domains. Other
        domains require an explicitly supplied backend implementing coherent,
        locally CPU-addressable shared storage; no remote allocator is inferred.
        Planned shared targets choose initialization/first-touch responsibility.
        Strict locality labels require provider admission, including private CPU
        backing/master/state; unlabelled private allocations retain torch.empty.
        """
        import torch

        if not isinstance(plan, BucketLayoutPlan):
            raise TypeError("plan must be a BucketLayoutPlan")
        store = cls(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        store._communicator = communicator
        replicated_optimizers = any(len(bucket.owner_ranks) > 1 for bucket in plan.buckets)
        if replicated_optimizers and communicator is None:
            raise ValueError("Replicated optimizer state requires communicator= on every world rank")
        cpu_buckets = tuple(bucket for bucket in plan.buckets if bucket.gradient_residency == "cpu")
        explicit_placement = plan.topology is not None and any(
            buffer.location == "cpu" and any(
                plan.topology.cpu_locality(buffer.cpu_location(member)) is not None for member in buffer.ranks
            ) for buffer in plan.buffers
        )
        cpu_setup = bool(cpu_buckets) or explicit_placement or replicated_optimizers
        if cpu_setup and communicator is not None:
            communicator.groups.configure_cpu(plan.cpu_communication_plan())
        if cpu_buckets and communicator is None and any(
                len(group.ranks) > 1 for group in plan.groups
                if group.name in {bucket.group for bucket in cpu_buckets}):
            raise ValueError("Distributed CPU gradients require communicator= during from_plan setup on all ranks")
        local_buffers = tuple(plan.buffers_for_rank(rank))
        local_keys = {region.key for buffer in local_buffers if buffer.kind == "backing"
                      for region in buffer.regions}
        specs: dict[str, ParameterSpec] = {}
        backend: SharedMemoryBackend | None = None
        domain = None
        allocations: dict[str, tuple[int, str | None, bool]] = {}

        def finish_setup(failure: Exception | None, phase: str) -> None:
            try:
                if cpu_setup and communicator is not None:
                    errors = communicator.groups.exchange_cpu_metadata(
                        None if failure is None else f"{type(failure).__name__}: {failure}")
                    if any(error is not None for error in errors):
                        raise ValueError(f"CPU storage {phase} rejected: {errors}") from failure
                elif failure is not None:
                    raise failure
            except BaseException:
                if failure is not None:
                    # Failed initializer frames may retain views into mmap arenas.
                    # Clear those locals before closing the store's mappings.
                    traceback.clear_frames(failure.__traceback__)
                store.close()
                raise

        failure = None
        try:
            providers: dict[str, SharedMemoryBackend] = {"posix": PosixSharedMemoryBackend()}
            if shared_memory_backends is not None:
                if not isinstance(shared_memory_backends, Mapping):
                    raise TypeError("shared_memory_backends must map backend identifiers to implementations")
                for name, provider in shared_memory_backends.items():
                    if not isinstance(name, str) or not name:
                        raise ValueError("Shared-memory backend identifiers must be nonempty strings")
                    if name == "posix":
                        raise ValueError("The built-in posix shared-memory backend cannot be overridden")
                    if not all(callable(getattr(provider, method, None)) for method in ("validate", "create")):
                        raise TypeError("Shared-memory backends must implement validate() and create()")
                    providers[name] = provider
            for buffer in local_buffers:
                if buffer.location != "cpu":
                    continue
                target = buffer.cpu_location(rank)
                locality = None if plan.topology is None else plan.topology.cpu_locality(target)
                bucket = plan.bucket_for_parameter(buffer.regions[0].key)
                shared = bucket.gradient_residency == "cpu" and buffer.kind in {"gradient", "backing"}
                if not shared and locality is None:
                    continue
                if plan.topology is None:
                    raise ValueError("CPU shared/placed storage requires declared memory domains")
                if backend is None:
                    domain = plan.topology.cpu_domain(rank)
                    backend = providers.get(domain.backend)
                    if backend is None:
                        raise ValueError(f"No shared-memory backend registered for {domain.backend!r}")
                    backend.validate(domain, plan.topology.rank_hosts)
                members = plan.hierarchy(bucket.id).local_group(rank).ranks if shared else (rank,)
                validate_allocation = getattr(backend, "validate_allocation", None)
                placed = callable(validate_allocation)
                if placed:
                    validate_allocation(domain, plan.topology.rank_hosts, ranks=members,
                                        allocation_rank=target, locality=locality)
                elif target != members[0] or locality is not None:
                    raise ValueError("Shared-memory backend must implement validate_allocation() for CPU placement")
                allocations[buffer.id] = target, locality, placed
            if communicator is not None and communicator.groups.rank != rank:
                raise ValueError("Store rank differs from its communicator")
            mesh = None if communicator is None else getattr(communicator.groups, "mesh", None)
            if mesh is not None and plan.topology is not None:
                mesh_hosts = mesh.rank_hosts
                if any(mesh_hosts[member] != host for member, host in plan.topology.rank_hosts.items()
                       if member in mesh_hosts):
                    raise ValueError("Physical host metadata differs between storage and communicator")
            if local_keys - parameter_specs.keys() or local_keys - initial_values.keys():
                raise ValueError("Every local planned parameter needs a specification and initial value")
            declared_parameters = {parameter.key: parameter for parameter in plan.parameters}
            for key in local_keys:
                spec, initial = parameter_specs[key], initial_values[key]
                bucket = plan.bucket_for_parameter(key)
                _, region = plan.region(key, "backing")
                if not isinstance(spec, ParameterSpec) or spec.key != key:
                    raise ValueError("Parameter specification identity differs from its map key")
                if (not isinstance(initial, torch.Tensor) or initial.device.type != "cpu"
                        or not initial.is_floating_point() or tuple(initial.shape) != region.shape):
                    raise ValueError(f"Initial value must be a matching floating CPU tensor: {key}")
                if (spec.dtype != bucket.dtype or spec.residency.value != bucket.residency
                        or spec.gradient_residency != bucket.gradient_residency
                        or spec.master_weight_residency != bucket.master_weight_residency
                        or spec.optimizer_state_residency != bucket.optimizer_state_residency
                        or spec.grad_storage_dtype != bucket.grad_storage_dtype):
                    raise ValueError(f"Parameter dtype/residency differs from the layout: {key}")
                optimizer_plan = store._optimizer_plan(spec, tuple(initial.shape))
                expected_states = set(optimizer_plan.state_names)
                declared = declared_parameters[key]
                if set(declared.state_names) != expected_states:
                    raise ValueError(f"Optimizer state schema differs from the layout: {key}")
                specs[key] = replace(spec, owner_rank=bucket.owner_for(rank))
            # Keep warning-as-error failures inside the collective setup error
            # exchange before any rank starts allocating shared storage.
            store._warn_bf16_gradients(key for key, spec in specs.items()
                                       if spec.grad_storage_dtype == "bfloat16")
        except Exception as error:
            failure = error
        finish_setup(failure, "setup")

        if replicated_optimizers:
            # Distinct optimizer owners must start from the same complete
            # parameters and algorithm. Exchange fingerprints, not model data.
            records, failure = {}, None
            try:
                records = {
                    key: (_tensor_fingerprint(initial_values[key]), asdict(spec.optimizer),
                          store._optimizer_plan(spec, tuple(initial_values[key].shape)).signature)
                    for key, spec in specs.items()
                    if plan.bucket_for_parameter(key).optimizer_owners
                }
            except Exception as error:
                failure = error
            finish_setup(failure, "optimizer replica initialization")
            packets = communicator.groups.exchange_cpu_metadata((rank, records))
            try:
                by_rank = dict(packets)
                replica_groups = {group.name: group for group in plan.groups}
                for bucket in plan.buckets:
                    if not bucket.optimizer_owners:
                        continue
                    for key in bucket.keys:
                        values = [by_rank[member][key] for member in replica_groups[bucket.group].ranks]
                        if any(value != values[0] for value in values[1:]):
                            raise ValueError(f"Optimizer replicas disagree on initial values or recipe for {key}")
            except BaseException:
                store.close()
                raise

        def allocate(buffer: PersistentBufferSpec) -> None:
            bucket = plan.bucket_for_parameter(buffer.regions[0].key)
            shared = bucket.gradient_residency == "cpu" and buffer.kind in {"gradient", "backing"}
            where = store.device if buffer.location == "device" else "cpu"
            if buffer.id in allocations:
                assert backend is not None and domain is not None
                target, locality, placed = allocations[buffer.id]
                owner = plan.hierarchy(bucket.id).local_group(rank).ranks[0] if shared else rank
                handle = (communicator.groups.cpu_local(bucket.cpu_route_for(rank))[1]
                          if shared and communicator is not None else None)
                placement = {"allocation_rank": target, "locality": locality} if placed else {}
                arena = backend.create(buffer.numel, buffer.dtype, domain=domain, rank=rank,
                                       owner=owner, group=handle, **placement)
                store._host_arenas[buffer.id] = arena
                store.arenas[buffer.id] = arena.tensor
                if shared and buffer.kind == "gradient":
                    for region in buffer.regions:
                        store._gradient_arenas[region.key] = arena
            else:
                store.arenas[buffer.id] = torch.empty(buffer.numel, dtype=getattr(torch, buffer.dtype), device=where)
            if buffer.kind in {"gradient", "state"} and not shared:
                store.arenas[buffer.id].zero_()

        def initialize() -> None:
            def view(key: str, kind: str, state_name: str | None = None) -> Any:
                buffer, region = plan.region(key, kind, state_name)
                return store.arenas[buffer.id].narrow(0, region.offset_elements, region.numel).view(region.shape)

            for key in (key for key in plan.parameter_order if key in local_keys):
                spec, initial = specs[key], initial_values[key]
                backing = view(key, "backing")
                if spec.gradient_residency != "cpu" or plan.region(key, "backing")[0].cpu_location(rank) == rank:
                    backing.copy_(initial)
                resident = view(key, "resident") if spec.residency is Residency.RESIDENT else None
                if resident is not None and spec.gradient_residency != "cpu":
                    resident.copy_(backing)
                weight = WeightEntry(spec.weight_spec(), backing, gpu_weight=resident)
                master, states = None, {}
                if spec.owner_rank == rank:
                    master = view(key, "master")
                    master.copy_(initial)
                    names = get_optimizer(spec.optimizer).plan(tuple(initial.shape), spec.optimizer).state_names
                    states = {name: view(key, "state", name) for name in names}
                    get_optimizer(spec.optimizer).initialize_state_(master, states, spec.optimizer)
                store.weights.entries[key] = weight
                store.entries[key] = ParameterEntry(spec, weight, view(key, "gradient"), master, states)
            for bucket in plan.buckets:
                if not set(bucket.keys).issubset(local_keys):
                    continue
                store.buckets[bucket.id] = bucket
                for kind, target in (("backing", store._bucket_backings),
                                     ("gradient", store._bucket_gradients),
                                     ("resident", store._bucket_residents)):
                    if kind == "resident" and bucket.residency != Residency.RESIDENT.value:
                        continue
                    buffer, first = plan.region(bucket.keys[0], kind)
                    for relative in bucket.regions:
                        other_buffer, absolute = plan.region(relative.key, kind)
                        if other_buffer.id != buffer.id or absolute.offset_elements != first.offset_elements + relative.offset_elements:
                            raise ValueError("Bucket parameters must occupy one contiguous arena range")
                    target[bucket.id] = store.arenas[buffer.id].narrow(0, first.offset_elements, bucket.numel)

        def refresh_residents() -> None:
            for bucket in store.buckets.values():
                if bucket.gradient_residency == "cpu" and bucket.residency == Residency.RESIDENT.value:
                    store._bucket_residents[bucket.id].copy_(store._bucket_backings[bucket.id])

        with torch.no_grad():
            # All ranks follow the same certified buffer order. A subgroup or
            # private allocation failure cannot strand a later overlapping group.
            for buffer in plan.buffers if cpu_setup and communicator is not None else local_buffers:
                failure = None
                try:
                    if rank in buffer.ranks:
                        allocate(buffer)
                except Exception as error:
                    failure = error
                finish_setup(failure, f"allocation {buffer.id}")
            for phase, action in (("initialization", initialize), ("resident refresh", refresh_residents)):
                failure = None
                try:
                    action()
                except Exception as error:
                    failure = error
                # The initialization exchange also fences all shared backing
                # writes before any rank refreshes resident device weights.
                finish_setup(failure, phase)
                if phase == "initialization" and replicated_optimizers:
                    records, failure = {}, None
                    try:
                        records = {
                            key: (_tensor_fingerprint(entry.master), tuple(
                                (name, _tensor_fingerprint(value))
                                for name, value in sorted(entry.optimizer_state.items())))
                            for key, entry in store.entries.items()
                            if entry.master is not None and plan.bucket_for_parameter(key).optimizer_owners
                        }
                    except Exception as error:
                        failure = error
                    finish_setup(failure, "initialized optimizer state")
                    packets = communicator.groups.exchange_cpu_metadata(records)
                    try:
                        for bucket in plan.buckets:
                            if not bucket.optimizer_owners:
                                continue
                            for key in bucket.keys:
                                states = [packets[owner][key] for owner in bucket.owner_ranks]
                                if any(value != states[0] for value in states[1:]):
                                    raise ValueError(f"Initialized optimizer state replicas disagree for {key}")
                    except BaseException:
                        store.close()
                        raise
        store.layout_plan = plan
        store.bucket_order = tuple(store.buckets)
        return store

    @property
    def device(self) -> Any:
        return self.weights.device

    @property
    def rank(self) -> int:
        return self.weights.rank

    @property
    def pool(self) -> PinnedPool:
        return self.weights.pool

    @property
    def lock(self) -> Any:
        # One lock protects both training mutations and weight publication.
        return self.weights.lock

    def register(self, spec: ParameterSpec, initial: Any) -> ParameterEntry:
        import torch

        with self.lock, torch.no_grad():
            if self.layout_plan is not None or self._slot_signature is not None:
                raise RuntimeError("Registration is closed after layout or slot configuration")
            if not isinstance(spec, ParameterSpec):
                raise TypeError("spec must be a ParameterSpec")
            if spec.key in self.entries or spec.key in self.weights.entries:
                raise ValueError(f"Duplicate parameter identity: {spec.key}")
            if not isinstance(initial, torch.Tensor) or initial.device.type != "cpu" or not initial.is_floating_point():
                raise ValueError("Register floating CPU tensors before GPU execution starts")
            if initial.numel() == 0:
                raise ValueError("Empty parameters are unsupported")
            self._optimizer_plan(spec, tuple(initial.shape))
            if spec.grad_storage_dtype == "bfloat16":
                self._warn_bf16_gradients((spec.key,))
            master_device = self.device if spec.master_weight_residency == "device" else "cpu"
            state_device = self.device if spec.optimizer_state_residency == "device" else "cpu"
            master = (initial.detach().to(device=master_device, dtype=torch.float32, copy=True)
                      if self.rank == spec.owner_rank else None)
            gradient = torch.zeros(initial.shape, dtype=getattr(torch, spec.grad_storage_dtype),
                                   device="cpu" if spec.gradient_residency == "cpu" else self.device)
            optimizer_state = (get_optimizer(spec.optimizer).initial_state(master, spec.optimizer, device=state_device)
                               if master is not None else {})
            # Allocate training tensors before publishing the weight entry, so
            # a failed allocation cannot leave a half-registered parameter.
            weight = self.weights.register(spec.weight_spec(), initial)
            entry = ParameterEntry(spec, weight, gradient, master, optimizer_state)
            self.entries[spec.key] = entry
            region = ParameterRegion(spec.key, 0, initial.numel(), tuple(initial.shape))
            self.buckets[spec.key] = BucketLayout(
                id=spec.key, keys=(spec.key,), group=f"local/{self.rank}", stage=0,
                owner_rank=spec.owner_rank, dtype=spec.dtype, residency=spec.residency.value,
                numel=initial.numel(), regions=(region,),
                gradient_residency=spec.gradient_residency,
                master_weight_residency=spec.master_weight_residency,
                optimizer_state_residency=spec.optimizer_state_residency,
                grad_storage_dtype=spec.grad_storage_dtype,
            )
            self._bucket_backings[spec.key] = weight.backing.view(-1)
            self._bucket_gradients[spec.key] = gradient.view(-1)
            if weight.gpu_weight is not None:
                self._bucket_residents[spec.key] = weight.gpu_weight.view(-1)
            self.bucket_order = tuple(self.buckets)
            return entry

    def bind_bucket_groups(self, parameter_groups: Mapping[str, str]) -> None:
        """Bind legacy singleton buckets; planned groups cannot be changed."""
        with self.lock:
            for bucket_id, bucket in tuple(self.buckets.items()):
                groups = {parameter_groups[key] for key in bucket.keys if key in parameter_groups}
                if not groups:
                    continue
                if len(groups) != 1:
                    raise ValueError("A bucket cannot span different replica groups")
                group = next(iter(groups))
                if self.layout_plan is not None and group != bucket.group:
                    raise ValueError("Runtime replica group differs from the planned bucket")
                if self.layout_plan is None:
                    self.buckets[bucket_id] = replace(bucket, group=group)

    def bucket_gradient(self, bucket_id: str) -> Any:
        """Return the persistent flat gradient view; never pack a temporary."""
        return self._bucket_gradients[bucket_id]

    def bucket_backing(self, bucket_id: str) -> Any:
        return self._bucket_backings[bucket_id]

    def close(self) -> None:
        """Release host mappings after the executor and every reader are drained.

        External tensor views must also be retired. The backing files were
        already unlinked during initialization; closing releases local mappings
        and file descriptors, and performs no collective or device synchronize.
        """
        with self.lock:
            self.weights.require_drained()
            self.entries.clear()
            self.weights.entries.clear()
            self._bucket_backings.clear()
            self._bucket_gradients.clear()
            self._bucket_residents.clear()
            self._gradient_arenas.clear()
            self.arenas.clear()
            for arena in self._host_arenas.values():
                arena.close()
            self._host_arenas.clear()

    def _slot_layouts(
        self, prefetch_depth: int, optimizer_window: int,
        invocation_keys: Sequence[Sequence[str]], *, retained_keys: Sequence[str] = (),
        grad_transfer_window: int = 2,
    ) -> tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]:
        parameters = {
            key: (entry.backing.numel(), entry.spec.dtype, entry.spec.residency.value,
                  tuple(entry.optimizer_state))
            for key, entry in self.entries.items()
        }
        return buffer_slot_layouts(parameters, tuple(self.buckets.values()), self.rank,
                                   prefetch_depth, optimizer_window, invocation_keys,
                                   retained_keys=retained_keys, grad_transfer_window=grad_transfer_window,
                                   gradient_residencies={key: entry.spec.gradient_residency
                                                        for key, entry in self.entries.items()},
                                   optimizer_plans={key: get_optimizer(entry.spec.optimizer).plan(
                                       tuple(entry.backing.shape), entry.spec.optimizer)
                                       for key, entry in self.entries.items()})

    @staticmethod
    def _slot_bytes(layouts: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
        return buffer_slot_bytes(layouts)

    def required_staging_bytes(
        self, prefetch_depth: int, optimizer_window: int, *,
        invocation_keys: Sequence[Sequence[str]] = (), retained_keys: Sequence[str] = (),
        grad_transfer_window: int = 2,
    ) -> int:
        host, _ = self._slot_layouts(prefetch_depth, optimizer_window, invocation_keys,
                                   retained_keys=retained_keys, grad_transfer_window=grad_transfer_window)
        return self._slot_bytes(host)

    def configure_slots(
        self, prefetch_depth: int, optimizer_window: int, *,
        invocation_keys: Sequence[Sequence[str]] = (), retained_keys: Sequence[str] = (),
        grad_transfer_window: int = 2,
    ) -> None:
        """Configure bounded transfer slots, including CPU fallback.

        Optimizer device scratch reserves capacity only; each completed lease
        returns its tensor storage to the allocator for use by other phases.
        Persistent gradients/resident weights and optimizer kernel workspaces
        are additional device memory; these slots do not bound total GPU peak.
        """
        if isinstance(retained_keys, (str, bytes)):
            raise ValueError("Retained weight keys must be a sequence of parameter keys")
        retained_keys = tuple(dict.fromkeys(retained_keys))
        host, device = self._slot_layouts(prefetch_depth, optimizer_window, invocation_keys,
                                        retained_keys=retained_keys, grad_transfer_window=grad_transfer_window)
        signature = (host, device, retained_keys)
        with self.lock:
            self.weights.require_drained()
            if self._slot_signature is not None:
                if self._slot_signature != signature:
                    raise ValueError("Rebuild the store to change preallocated slot windows")
                return
            if self._slot_bytes(host) > self.pool.capacity_bytes:
                raise ValueError("Pinned staging budget is smaller than the preallocated slot layout")
            for group, (capacities, count) in host.items():
                self.pool.prepare(group, capacities, count)
            self.weights.device_pool = PinnedPool(max(1, self._slot_bytes(device)), pin=False, device=self.device)
            for group, (capacities, count) in device.items():
                self.weights.device_pool.prepare(
                    group, capacities, count, persistent=group not in TEMPORARY_DEVICE_SLOT_GROUPS)
            self.weights.configure_retained_weights(retained_keys)
            self.weights.slots_configured = True
            self._slot_signature = signature

    def begin_step(self, version: int) -> None:
        """Call on the compute lane before gradient writes for this step."""
        with self.lock:
            self.weights.require_version(version)
            if any(entry.master is not None and entry.master_version != version
                   for entry in self.entries.values()):
                raise RuntimeError("Cannot begin a step with an unpublished master version")
            for entry in self.entries.values():
                if entry.spec.gradient_residency != "cpu" or entry.spec.key not in self._gradient_arenas:
                    entry.gradient.zero_()
            self._gradient_version = version

    def parameter_version(self, key: str) -> int:
        """GradientSink protocol: version consumed by a recomputed block."""
        return self.entries[key].version

    def gradient(self, key: str) -> Any:
        return self.entries[key].gradient

    def accumulate(self, key: str, gradient: Any) -> None:
        if self.entries[key].spec.gradient_residency == "cpu":
            raise RuntimeError("CPU gradients require the explicit D2H/accumulation path")
        if gradient is not None:
            import torch

            target = self.entries[key].gradient
            if (not isinstance(gradient, torch.Tensor)
                    or gradient.layout != torch.strided
                    or gradient.dtype not in {torch.float16, torch.bfloat16, torch.float32}
                    or gradient.shape != target.shape or gradient.device != target.device):
                raise ValueError("Gradient contributions must be dense strided tensors matching shape/device "
                                 "and use float16, bfloat16 or float32")
            # TensorIterator's native add kernel uses FP32 opmath for BF16.
            # Conversion happens in the kernel, not in a full-sized FP32 copy.
            target.add_(gradient.detach())

    def reserve_gradient_transfer(self, keys: Sequence[str], version: int) -> GradientTransfer:
        """Reserve the receive window before backward allocates its outputs."""
        import torch

        keys = tuple(dict.fromkeys(keys))
        templates = {}
        for key in keys:
            entry = self.entries[key]
            if entry.spec.gradient_residency != "cpu" or entry.version != version:
                raise RuntimeError("Gradient transfer differs from parameter placement/version")
            for dtype in {entry.spec.dtype, "float32"}:
                if dtype not in {"bfloat16", "float16", "float32", "float64"}:
                    raise ValueError("Unsupported offloaded gradient dtype")
                templates[f"{key}:{dtype}"] = torch.empty(
                    tuple(entry.backing.shape), dtype=getattr(torch, dtype), device="meta")
        return GradientTransfer(version, keys, self.pool.allocate(
            templates, group="gradients" if self.weights.slots_configured else None))

    def copy_gradients_to_cpu(
        self, packet: Mapping[str, Any], transfer: GradientTransfer, ctx: TaskContext,
    ) -> GradientTransfer:
        if transfer.host.released or set(packet) != set(transfer.keys):
            raise RuntimeError("Gradient packet differs from its receive lease")
        for key, gradient in packet.items():
            if gradient is None:
                transfer.gradients[key] = None
                continue
            entry = self.entries[key]
            dtype = str(gradient.dtype).removeprefix("torch.")
            if (tuple(gradient.shape) != tuple(entry.backing.shape)
                    or gradient.device != self.device or f"{key}:{dtype}" not in transfer.host.tensors):
                raise ValueError("Offloaded gradients must match shape/device and use compute dtype or FP32")
            target = transfer.host.tensors[f"{key}:{dtype}"]
            target.copy_(gradient.detach(), non_blocking=True)
            transfer.gradients[key] = target
            ctx.retain(gradient)
        ctx.retain(transfer)
        return transfer

    def accumulate_cpu_gradients(self, transfer: GradientTransfer) -> None:
        """CPU consumer after DMA completion; shared writes hold the arena lock."""
        import torch

        if transfer.host.released or transfer.version != self._gradient_version:
            raise RuntimeError("Stale CPU gradient contribution")
        try:
            with torch.no_grad():
                for key in transfer.keys:
                    gradient = transfer.gradients[key]
                    arena = self._gradient_arenas.get(key)
                    if arena is None:
                        with profile_lock(self.lock, "gradients.store", parameter=key):
                            if gradient is not None:
                                with profile_span("gradients.accumulate", "cpu_accumulate", parameter=key):
                                    self.entries[key].gradient.add_(gradient)
                    else:
                        with profile_lock(arena.lock(), "gradients.arena", parameter=key):
                            with profile_span("gradients.ensure_version", "cpu_epoch", parameter=key):
                                if type(transfer.version) is not int or not 0 <= transfer.version < 2**63:
                                    raise ValueError("Gradient version must be a nonnegative signed 64-bit integer")
                                epoch = arena.read_version()
                                if epoch > transfer.version:
                                    raise RuntimeError("A stale gradient contribution cannot overwrite a newer step")
                                if epoch < transfer.version:
                                    # One arena can contain several parameters. Clear all
                                    # of them once, including for a None contribution.
                                    arena.tensor.zero_()
                                    arena.write_version(transfer.version)
                            if gradient is not None:
                                # add_ converts while accumulating, without a
                                # separate FP32 copy of each received gradient.
                                with profile_span("gradients.accumulate", "cpu_accumulate", parameter=key):
                                    self.entries[key].gradient.add_(gradient)
        finally:
            transfer.gradients.clear()
            transfer.host.release()

    def prepare_cpu_update(self, bucket_id: str, coefficient: float = 1.0) -> CpuOptimizerUpdate:
        """Prepare a bounded owner update without mutating authoritative state."""
        import torch

        bucket = self.buckets[bucket_id]
        if bucket.gradient_residency != "cpu":
            raise ValueError("CPU update requires CPU gradient placement")
        directions, states, inputs = {}, {}, {}
        versions, steps = set(), set()
        with self.lock, torch.no_grad():
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                self._require_cpu_components(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("CPU optimizer input has an unpublished version")
                versions.add(entry.version)
                steps.add(entry.optimizer_step + 1)
                algorithm = get_optimizer(entry.spec.optimizer)
                plan = algorithm.plan(tuple(entry.backing.shape), entry.spec.optimizer)
                gradient = algorithm.scale_gradient(entry.gradient, coefficient)
                prepared, states[key] = algorithm.prepare(
                    gradient, entry.optimizer_state, entry.spec.optimizer, entry.optimizer_step + 1)
                if plan.has_cpu_transform:
                    inputs[key] = prepared
                else:
                    directions[key] = prepared
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("CPU optimizer bucket has inconsistent versions/steps")
            host = None
            if inputs:
                host = self.pool.allocate(inputs, group="optimizer_transform_in" if self.weights.slots_configured else None)
                for key, value in inputs.items():
                    host.tensors[key].copy_(value)
            return CpuOptimizerUpdate(bucket_id, versions.pop(), steps.pop(), directions, states, host)

    def load_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext) -> CpuOptimizerUpdate:
        if update.host_input is not None:
            update.device_input = self.weights.device_pool.allocate(update.host_input.tensors, group="optimizer_transform_in")
            for key, value in update.device_input.tensors.items():
                value.copy_(update.host_input.tensors[key], non_blocking=True)
        ctx.retain(update)
        return update

    def compute_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext) -> CpuOptimizerUpdate:
        import torch

        if update.device_input is not None:
            templates = {key: torch.empty(tuple(value.shape), dtype=torch.float32, device="meta")
                         for key, value in update.device_input.tensors.items()}
            update.device_output = self.weights.device_pool.allocate(templates, group="optimizer_transform_out")
            for key, value in update.device_input.tensors.items():
                config = self.entries[key].spec.optimizer
                update.device_output.tensors[key].copy_(
                    get_optimizer(config).finish(value, config, update.step))
        ctx.retain(update)
        return update

    def copy_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext) -> CpuOptimizerUpdate:
        if update.device_output is not None:
            update.host_output = self.pool.allocate(update.device_output.tensors, group="optimizer_transform_out")
            for key, value in update.device_output.tensors.items():
                update.host_output.tensors[key].copy_(value, non_blocking=True)
        ctx.retain(update)
        return update

    def retire_cpu_transform(self, update: CpuOptimizerUpdate) -> None:
        """After output D2H, release DMA input/device slots before CPU commit."""
        for name in ("host_input", "device_input", "device_output"):
            batch = getattr(update, name)
            if batch is not None:
                batch.release()
                setattr(update, name, None)

    def apply_cpu_update(self, update: CpuOptimizerUpdate) -> int:
        import torch

        with self.lock, torch.no_grad():
            if update.consumed:
                raise RuntimeError("CPU optimizer update was already consumed")
            bucket = self.buckets[update.key]
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if (entry.active_leases or entry.version != update.version
                        or entry.master_version != update.version or entry.optimizer_step + 1 != update.step):
                    raise RuntimeError("CPU optimizer commit conflicts with readers/version")
            for key in bucket.keys:
                entry = self.entries[key]
                direction = (update.directions[key] if key in update.directions
                             else update.host_output.tensors[key])
                config = entry.spec.optimizer
                get_optimizer(config).apply_master_(entry.master, direction, config)
                for name, state in entry.optimizer_state.items():
                    state.copy_(update.states[key][name])
                entry.optimizer_step = update.step
                entry.master_version = update.version + 1
            # Shared backing is deliberately untouched until every local
            # replica has finished reading its old weights (host publication).
            if update.host_output is not None:
                update.host_output.release()
            update.states.clear()
            update.directions.clear()
            update.consumed = True
            return update.version + 1

    def stage_component_update(self, bucket_id: str, coefficient: float = 1.0) -> ComponentOptimizerUpdate:
        """CPU task: stage only CPU-resident optimizer inputs after reduction."""
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (float, int))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError("Gradient coefficient must be finite and nonnegative")
        with self.lock:
            bucket = self.buckets[bucket_id]
            entries = [self.entries[key] for key in bucket.keys]
            templates, versions, steps = {}, set(), set()
            for entry in entries:
                self._require_owner(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("Finish publication before staging another component update")
                key = entry.spec.key
                versions.add(entry.version)
                steps.add(entry.optimizer_step + 1)
                if entry.spec.gradient_residency == "cpu":
                    templates[f"gradient:{key}"] = entry.gradient
                if entry.spec.optimizer_state_residency == "cpu":
                    templates.update({f"state:{key}:{name}": value
                                      for name, value in entry.optimizer_state.items()})
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("Component bucket members must have matching versions and optimizer steps")
            host = (self.pool.allocate(templates, copy=True,
                    group="component_in" if self.weights.slots_configured else None) if templates else None)
            return ComponentOptimizerUpdate(bucket_id, versions.pop(), steps.pop(), float(coefficient), host)

    def _component_device_buffers(self, templates: Mapping[str, Any], group: str) -> tuple[HostBatch | None, dict[str, Any]]:
        import torch

        if self.weights.device_pool is not None:
            batch = self.weights.device_pool.allocate(templates, group=group)
            return batch, dict(batch.tensors)
        return None, {name: torch.empty(tuple(value.shape), dtype=value.dtype, device=self.device)
                      for name, value in templates.items()}

    def load_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """H2D task: copy CPU inputs; device authoritative states stay in place."""
        if update.loaded or update.consumed:
            raise RuntimeError("Component inputs were already loaded or consumed")
        if update.host_input is not None:
            update.device_input, update.inputs = self._component_device_buffers(
                update.host_input.tensors, "component_in")
            for name, tensor in update.inputs.items():
                tensor.copy_(update.host_input.tensors[name], non_blocking=True)
        update.loaded = True
        ctx.retain(update)
        return update

    def compute_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """Optimizer task: create candidates without changing authoritative state."""
        import torch

        if not update.loaded or update.computed or update.consumed:
            raise RuntimeError("Component update requires fresh loaded inputs")
        templates = {}
        bucket = self.buckets[update.key]
        for key in bucket.keys:
            entry = self.entries[key]
            template = torch.empty(tuple(entry.backing.shape), dtype=torch.float32, device="meta")
            templates[f"direction:{key}"] = template
            templates.update({f"state:{key}:{name}": template for name in entry.optimizer_state})
            if entry.spec.master_weight_residency == "device":
                templates[f"backing:{key}"] = entry.backing
        update.device_output, update.outputs = self._component_device_buffers(templates, "component_out")
        with torch.no_grad():
            for key in bucket.keys:
                entry = self.entries[key]
                if update.version != entry.version or update.step != entry.optimizer_step + 1:
                    raise RuntimeError("Component optimizer inputs have a stale version")
                gradient = (update.inputs[f"gradient:{key}"] if entry.spec.gradient_residency == "cpu"
                            else entry.gradient)
                # Apply clipping in FP32; never write it back to BF16 storage.
                gradient = get_optimizer(entry.spec.optimizer).scale_gradient(gradient, update.coefficient)
                states = (entry.optimizer_state if entry.spec.optimizer_state_residency == "device"
                          else {name: update.inputs[f"state:{key}:{name}"] for name in entry.optimizer_state})
                direction, new_states = get_optimizer(entry.spec.optimizer).update_direction(
                    gradient, states, entry.spec.optimizer, update.step)
                update.outputs[f"direction:{key}"].copy_(direction)
                for name, value in new_states.items():
                    update.outputs[f"state:{key}:{name}"].copy_(value)
        update.computed = True
        ctx.retain(update)
        return update

    def _validate_component_commit(self, update: ComponentOptimizerUpdate) -> None:
        if not update.computed or update.consumed:
            raise RuntimeError("Component commit requires an unconsumed candidate update")
        for key in self.buckets[update.key].keys:
            entry = self.entries[key]
            self._require_owner(entry)
            if (entry.active_leases or update.version != entry.version
                    or entry.master_version != entry.version or update.step != entry.optimizer_step + 1
                    or entry.weight.backing_version != entry.version or entry.weight.pending_version is not None):
                raise RuntimeError("Component update conflicts with readers or version ordering")

    def commit_component_device(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """Optimizer task after acceptance/readers: commit only device components.

        Version counters advance later, after these kernels and the required
        D2H copies have actually completed and CPU components have committed.
        """
        import torch

        with self.lock, torch.no_grad():
            self._validate_component_commit(update)
            if update.device_committed:
                raise RuntimeError("Device components were already committed")
            for key in self.buckets[update.key].keys:
                entry = self.entries[key]
                if entry.spec.master_weight_residency == "device":
                    config = entry.spec.optimizer
                    get_optimizer(config).apply_master_(entry.master, update.outputs[f"direction:{key}"], config)
                    update.outputs[f"backing:{key}"].copy_(entry.master)
                if entry.spec.optimizer_state_residency == "device":
                    for name, target in entry.optimizer_state.items():
                        target.copy_(update.outputs[f"state:{key}:{name}"])
            update.device_committed = True
        ctx.retain(update)
        return update

    def copy_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """D2H task: copy CPU components and a device-master publication mirror."""
        if not update.device_committed or update.copied or update.consumed:
            raise RuntimeError("Component output copy requires a fresh device commit")
        templates = {}
        for key in self.buckets[update.key].keys:
            entry = self.entries[key]
            name = f"direction:{key}" if entry.spec.master_weight_residency == "cpu" else f"backing:{key}"
            templates[name] = update.outputs[name]
            if entry.spec.optimizer_state_residency == "cpu":
                templates.update({f"state:{key}:{name}": update.outputs[f"state:{key}:{name}"]
                                  for name in entry.optimizer_state})
        update.host_output = self.pool.allocate(
            templates, group="component_out" if self.weights.slots_configured else None)
        for name, value in templates.items():
            update.host_output.tensors[name].copy_(value, non_blocking=True)
        update.copied = True
        ctx.retain(update)
        return update

    def apply_component_update(self, update: ComponentOptimizerUpdate) -> int:
        """CPU task after device/DMA completion: finish the accepted update."""
        import torch

        with self.lock, torch.no_grad():
            self._validate_component_commit(update)
            if not update.copied or update.host_output is None or update.host_output.released:
                raise RuntimeError("Component commit requires completed host output")
            bucket = self.buckets[update.key]
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.spec.master_weight_residency == "cpu":
                    config = entry.spec.optimizer
                    get_optimizer(config).apply_master_(entry.master, update.host_output.tensors[f"direction:{key}"], config)
                if entry.spec.optimizer_state_residency == "cpu":
                    for name, target in entry.optimizer_state.items():
                        target.copy_(update.host_output.tensors[f"state:{key}:{name}"])
                entry.master_version = update.version + 1
                entry.optimizer_step = update.step
                if bucket.gradient_residency != "cpu":
                    value = (entry.master if entry.spec.master_weight_residency == "cpu"
                             else update.host_output.tensors[f"backing:{key}"])
                    self.weights.prepare_publication(key, value, update.version + 1)
            if bucket.gradient_residency == "cpu" and bucket.master_weight_residency == "device":
                if bucket.id in self._cpu_publication_mirrors:
                    raise RuntimeError("A CPU publication mirror is already pending")
                # Shared backing must wait for every local rank's reader fence.
                self._cpu_publication_mirrors[bucket.id] = update.version + 1, update.host_output
                update.host_output = None
            for name in ("host_input", "device_input", "device_output", "host_output"):
                batch = getattr(update, name)
                if batch is not None:
                    batch.release()
                    setattr(update, name, None)
            update.inputs.clear()
            update.outputs.clear()
            update.consumed = True
            return update.version + 1

    def prepare_cpu_publication(self, bucket_id: str, version: int) -> None:
        """Owner-only callback after the hierarchy's local old-reader barrier."""
        with self.lock:
            mirror = self._cpu_publication_mirrors.get(bucket_id)
            if mirror is not None and mirror[0] != version:
                raise RuntimeError("CPU publication mirror has a stale version")
            for key in self.buckets[bucket_id].keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if entry.master_version != version or entry.active_leases:
                    raise RuntimeError("CPU publication precedes master update or reader retirement")
                if entry.spec.master_weight_residency == "device":
                    if mirror is None:
                        raise RuntimeError("Device master publication requires its completed CPU mirror")
                    entry.backing.copy_(mirror[1].tensors[f"backing:{key}"])
                else:
                    entry.backing.copy_(entry.master)
            if mirror is not None:
                mirror[1].release()
                del self._cpu_publication_mirrors[bucket_id]

    def mark_cpu_publication(self, bucket_id: str, version: int) -> None:
        with self.lock:
            for key in self.buckets[bucket_id].keys:
                entry = self.entries[key]
                if entry.active_leases or entry.version + 1 != version:
                    raise RuntimeError("CPU publication conflicts with readers/version")
                entry.weight.pending_version = version
                entry.weight.backing_version = version

    def stage_cpu_publication(self, bucket_id: str, version: int) -> PublicationStaging:
        """Every resident replica stages its already-published shared backing."""
        self.mark_cpu_publication(bucket_id, version)
        host = self.pool.allocate({"payload": self._bucket_backings[bucket_id]}, copy=True,
                                  group="publication_in" if self.weights.slots_configured else None)
        return PublicationStaging(bucket_id, version, host)

    def load_cpu_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        target = self._bucket_residents[staging.key]
        target.copy_(staging.host.tensors["payload"], non_blocking=True)
        ctx.retain(staging, target)
        return target

    def commit_cpu_publication(self, bucket_id: str, version: int) -> int:
        with self.lock:
            self.mark_cpu_publication(bucket_id, version)
            return self._finish_bucket_publication(bucket_id, version)

    def stage_weights(self, keys: Iterable[str], version: int) -> WeightStaging:
        keys = tuple(dict.fromkeys(keys))
        with profile_lock(self.lock, "weights.store"):
            for key in keys:
                entry = self.entries[key]
                if entry.master is not None and entry.master_version != version:
                    raise RuntimeError(f"Cannot read {key} while a new publication is pending")
            read = self.weights.prepare_weight_staging(keys, version)
        return read.copy()

    def load_weights(self, staging: WeightStaging, ctx: TaskContext) -> WeightLease:
        return self.weights.load_weights(staging, ctx)

    def release_weights(self, lease: WeightLease) -> None:
        self.weights.release_weights(lease)

    def stage_retained_weights(self, version: int) -> WeightStaging:
        with profile_lock(self.lock, "weights.store"):
            for key in self.weights.retained_keys:
                entry = self.entries[key]
                if entry.master is not None and entry.master_version != version:
                    raise RuntimeError("Cannot cache a weight while a new publication is pending")
            read = self.weights.prepare_retained_staging(version)
        return read.copy()

    def load_retained_weights(self, staging: WeightStaging, ctx: TaskContext) -> None:
        self.weights.load_retained_weights(staging, ctx)

    def release_retained_weights(self) -> None:
        self.weights.release_retained_weights()

    def stage_optimizer(self, key: str) -> OptimizerStaging:
        """CPU task: stage owner states only, never authoritative master weights."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            self._require_cpu_components(entry)
            if entry.master_version != entry.version:
                raise RuntimeError("Finish weight publication before staging another optimizer step")
            return OptimizerStaging(
                key, entry.version, entry.optimizer_step + 1,
                self.pool.allocate(entry.optimizer_state, copy=True),
            )

    def load_optimizer(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        states = {
            name: tensor.to(self.device, non_blocking=True, copy=True)
            for name, tensor in staging.host.tensors.items()
        }
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, states)
        ctx.retain(staging, result)
        return result

    def compute_update(self, key: str, loaded: DeviceOptimizerState, ctx: TaskContext) -> DeviceUpdate:
        entry = self.entries[key]
        self._require_owner(entry)
        if loaded.key != key or loaded.version != entry.version:
            raise RuntimeError("Optimizer state does not match parameter/version")
        direction, states = get_optimizer(entry.spec.optimizer).update_direction(
            entry.gradient, loaded.states, entry.spec.optimizer, loaded.step)
        result = DeviceUpdate(key, loaded.version, loaded.step, direction, states)
        ctx.retain(loaded, result, entry.gradient)
        return result

    def copy_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        """D2H task. Returned host buffers must not be read until event completion."""
        templates = {"direction": update.direction, **{f"state:{k}": v for k, v in update.states.items()}}
        host = self.pool.allocate(templates)
        for key, tensor in templates.items():
            host.tensors[key].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host)
        ctx.retain(update, result)
        return result

    def apply_update(self, update: HostUpdate, *, commit: bool = True) -> int:
        """CPU task after D2H and global finite/clip decision. Commits once.

        Clip reduced gradients before compute_update. ``commit=False`` discards
        the tentative update without changing optimizer or parameter versions.
        """
        import torch

        with self.lock, torch.no_grad():
            if update.consumed or update.host.released:
                raise RuntimeError("Update has already been consumed")
            entry = self.entries[update.key]
            self._require_owner(entry)
            if entry.active_leases:
                raise RuntimeError("Cannot update a parameter while old-version leases are active")
            if (update.version != entry.version or update.step != entry.optimizer_step + 1
                    or entry.master_version != entry.version or entry.weight.backing_version != entry.version
                    or entry.weight.pending_version is not None):
                raise RuntimeError("Stale or out-of-order optimizer update")
            if commit:
                config = entry.spec.optimizer
                get_optimizer(config).apply_master_(entry.master, update.host.tensors["direction"], config)
                for name, state in entry.optimizer_state.items():
                    state.copy_(update.host.tensors[f"state:{name}"])
                entry.optimizer_step = update.step
                entry.master_version = update.version + 1
                self.weights.prepare_publication(update.key, entry.master, entry.master_version)
            update.consumed = True
            update.host.release()
            return entry.master_version if commit else entry.version

    def stage_optimizer_bucket(self, bucket_id: str) -> OptimizerStaging:
        """Stage owner state into a reusable flat packet, preserving unit shapes."""
        import torch

        with self.lock:
            bucket = self.buckets[bucket_id]
            entries = [self.entries[key] for key in bucket.keys]
            for entry in entries:
                self._require_owner(entry)
                self._require_cpu_components(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("Finish publication before staging another bucket update")
            versions = {entry.version for entry in entries}
            steps = {entry.optimizer_step for entry in entries}
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("Bucket members must have matching versions and optimizer steps")
            names = sorted(set().union(*(entry.optimizer_state for entry in entries)))
            # Optimizer state remains FP32 even if gradient storage is BF16.
            template = torch.empty(bucket.numel, dtype=torch.float32, device="meta")
            host = self.pool.allocate({name: template for name in names},
                                      group="optimizer_in" if self.weights.slots_configured else None)
            for tensor in host.tensors.values():
                tensor.zero_()
            for region in bucket.regions:
                for name, state in self.entries[region.key].optimizer_state.items():
                    host.tensors[name].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(state)
            return OptimizerStaging(bucket_id, next(iter(versions)), next(iter(steps)) + 1, host)

    def load_optimizer_bucket(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        buffers = None
        if self.weights.device_pool is not None:
            buffers = self.weights.device_pool.allocate(staging.host.tensors, group="optimizer_in")
            states = dict(buffers.tensors)
            for name, tensor in states.items():
                tensor.copy_(staging.host.tensors[name], non_blocking=True)
        else:
            states = {name: tensor.to(self.device, non_blocking=True, copy=True)
                      for name, tensor in staging.host.tensors.items()}
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, states, buffers)
        ctx.retain(staging, result)
        return result

    def compute_bucket_update(
        self, bucket_id: str, loaded: DeviceOptimizerState, ctx: TaskContext, *, coefficient: Any = 1.0,
    ) -> DeviceUpdate:
        import torch

        bucket = self.buckets[bucket_id]
        if loaded.key != bucket_id:
            raise RuntimeError("Optimizer state belongs to another bucket")
        template = torch.empty(bucket.numel, dtype=torch.float32, device="meta")
        templates = {"direction": template, **{f"state:{name}": template for name in loaded.states}}
        buffers = None
        if self.weights.device_pool is not None:
            buffers = self.weights.device_pool.allocate(templates, group="optimizer_out")
            tensors = buffers.tensors
        else:
            tensors = {name: torch.empty_like(template, device=self.device) for name in templates}
        states = {name: tensors[f"state:{name}"] for name in loaded.states}
        # Unused fields in heterogeneous state-schema packets are deterministic.
        for tensor in states.values():
            tensor.zero_()
        for region in bucket.regions:
            entry = self.entries[region.key]
            self._require_owner(entry)
            if loaded.version != entry.version or loaded.step != entry.optimizer_step + 1:
                raise RuntimeError("Optimizer state does not match parameter/version")
            inputs = {name: loaded.states[name].narrow(0, region.offset_elements, region.numel).view(region.shape)
                      for name in entry.optimizer_state}
            # Every optimizer sees the original complete optimization unit.
            gradient = get_optimizer(entry.spec.optimizer).scale_gradient(entry.gradient, coefficient)
            direction, new_states = get_optimizer(entry.spec.optimizer).update_direction(
                gradient, inputs, entry.spec.optimizer, loaded.step)
            tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(direction)
            for name, value in new_states.items():
                states[name].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(value)
        result = DeviceUpdate(bucket_id, loaded.version, loaded.step, tensors["direction"], states, buffers)
        ctx.retain(loaded, result, template)
        return result

    def copy_bucket_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        templates = {"direction": update.direction, **{f"state:{name}": tensor for name, tensor in update.states.items()}}
        host = self.pool.allocate(templates, group="optimizer_out" if self.weights.slots_configured else None)
        for name, tensor in templates.items():
            host.tensors[name].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host)
        ctx.retain(update, result)
        return result

    def release_bucket_update(self, update: DeviceUpdate, loaded: DeviceOptimizerState) -> None:
        """CPU retirement after the optimizer and its output DMA have completed."""
        update.release()
        loaded.release()

    def apply_bucket_update(self, update: HostUpdate, *, commit: bool = True) -> int:
        import torch

        with self.lock, torch.no_grad():
            if update.consumed or update.host.released:
                raise RuntimeError("Bucket update has already been consumed")
            bucket = self.buckets[update.key]
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if (entry.active_leases or update.version != entry.version
                        or update.step != entry.optimizer_step + 1 or entry.master_version != entry.version
                        or entry.weight.backing_version != entry.version or entry.weight.pending_version is not None):
                    raise RuntimeError("Bucket update conflicts with readers or version ordering")
            if commit:
                for region in bucket.regions:
                    entry = self.entries[region.key]
                    config = entry.spec.optimizer
                    direction = update.host.tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape)
                    get_optimizer(config).apply_master_(entry.master, direction, config)
                    for name, state in entry.optimizer_state.items():
                        state.copy_(update.host.tensors[f"state:{name}"].narrow(
                            0, region.offset_elements, region.numel).view(region.shape))
                    entry.optimizer_step = update.step
                    entry.master_version = update.version + 1
                    self.weights.prepare_publication(region.key, entry.master, entry.master_version)
            update.host.release()
            update.consumed = True
            return update.version + int(commit)

    def publication_stage(self, key: str, version: int) -> PublicationStaging:
        with self.lock:
            entry = self.entries[key]
            if self.rank == entry.spec.owner_rank and entry.master_version != version:
                raise RuntimeError("Master update must precede publication")
            return self.weights.publication_stage(key, version)

    def load_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        return self.weights.load_publication(staging, ctx)

    def copy_publication_to_cpu(self, key: str, version: int, tensor: Any, ctx: TaskContext) -> HostPublication:
        return self.weights.copy_publication_to_cpu(key, version, tensor, ctx)

    def commit_publication(self, publication: HostPublication) -> int:
        with self.lock:
            entry = self.entries[publication.key]
            if self.rank == entry.spec.owner_rank and entry.master_version != publication.version:
                raise RuntimeError("Owner master and publication versions disagree")
            return self.weights.commit_publication(publication)

    def commit_local_publication(self, key: str, version: int, tensor: Any = None) -> int:
        """CPU commit for an owner with no remote parameter replicas."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if entry.master_version != version:
                raise RuntimeError("Owner master and local publication versions disagree")
            return self.weights.commit_local_publication(key, version, tensor)

    def publication_stage_bucket(self, bucket_id: str, version: int) -> PublicationStaging:
        with self.lock:
            bucket = self.buckets[bucket_id]
            for key in bucket.keys:
                entry = self.entries[key]
                if (entry.active_leases or version != entry.version + 1
                        or entry.weight.pending_version not in (None, version)):
                    raise RuntimeError("Bucket publication conflicts with readers or version ordering")
                if bucket.owner_for(self.rank) == self.rank and (
                        entry.master_version != version or entry.weight.backing_version != version
                        or entry.weight.pending_version != version):
                    raise RuntimeError("Owner update must precede bucket publication")
            templates = {"payload": self._bucket_backings[bucket_id]} if bucket.owner_for(self.rank) == self.rank else {}
            host = self.pool.allocate(templates, copy=True,
                                      group="publication_in" if self.weights.slots_configured and templates else None)
            for key in bucket.keys:
                self.entries[key].weight.pending_version = version
            return PublicationStaging(bucket_id, version, host)

    def load_publication_bucket(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        import torch

        with self.lock:
            bucket = self.buckets[staging.key]
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.active_leases or entry.weight.pending_version != staging.version or entry.version + 1 != staging.version:
                    raise RuntimeError("Publication staging has stale readers or versions")
            if bucket.residency == Residency.RESIDENT.value:
                # Persistent storage remains fixed; never adopt a recycled slot.
                tensor = self._bucket_residents[bucket.id]
            elif self.weights.device_pool is not None:
                if bucket.id in self._publication_buffers:
                    raise RuntimeError("A publication slot is already leased for this bucket")
                buffers = self.weights.device_pool.allocate(
                    {"payload": self._bucket_backings[bucket.id]}, group="publication")
                self._publication_buffers[bucket.id] = buffers
                tensor = buffers.tensors["payload"]
            else:
                tensor = torch.empty(bucket.numel, dtype=getattr(torch, bucket.dtype), device=self.device)
            if bucket.owner_for(self.rank) == self.rank:
                tensor.copy_(staging.host.tensors["payload"], non_blocking=True)
        ctx.retain(staging, tensor)
        return tensor

    def copy_bucket_publication_to_cpu(
        self, bucket_id: str, version: int, tensor: Any, ctx: TaskContext,
    ) -> HostPublication:
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_for(self.rank) == self.rank:
                raise RuntimeError("Owners already have current CPU backing; commit without D2H")
            if (tuple(tensor.shape) != (bucket.numel,) or tensor.dtype != self._bucket_backings[bucket_id].dtype
                    or tensor.device != self.device):
                raise ValueError("Bucket publication payload has the wrong shape, dtype or device")
            if bucket.residency == Residency.RESIDENT.value and tensor is not self._bucket_residents[bucket_id]:
                raise ValueError("Resident publication must use the fixed resident arena")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.version + 1 != version or entry.weight.pending_version != version:
                    raise RuntimeError("Bucket publication has a stale version")
            host = self.pool.allocate({"payload": tensor},
                                      group="publication_out" if self.weights.slots_configured else None)
            host.tensors["payload"].copy_(tensor, non_blocking=True)
            result = HostPublication(bucket_id, version, tensor, host)
            ctx.retain(result)
            return result

    def _finish_bucket_publication(self, bucket_id: str, version: int) -> int:
        bucket = self.buckets[bucket_id]
        for key in bucket.keys:
            entry = self.entries[key]
            entry.weight.version = version
            entry.weight.backing_version = version
            entry.weight.pending_version = None
            if entry.spec.residency is Residency.RESIDENT:
                entry.weight.gpu_version = version
        buffers = self._publication_buffers.pop(bucket_id, None)
        if buffers is not None:
            buffers.release()
        return version

    def _validate_bucket_commit(self, bucket_id: str, version: int) -> None:
        for key in self.buckets[bucket_id].keys:
            entry = self.entries[key]
            if (entry.active_leases or entry.version + 1 != version
                    or entry.weight.pending_version != version):
                raise RuntimeError("Bucket commit conflicts with readers or version ordering")

    def commit_bucket_publication(self, publication: HostPublication) -> int:
        with self.lock:
            if publication.consumed or publication.host.released:
                raise RuntimeError("Bucket publication has already been consumed")
            bucket = self.buckets[publication.key]
            if bucket.owner_for(self.rank) == self.rank:
                raise RuntimeError("Use the owner publication commit without D2H")
            self._validate_bucket_commit(bucket.id, publication.version)
            self._bucket_backings[bucket.id].copy_(publication.host.tensors["payload"])
            result = self._finish_bucket_publication(bucket.id, publication.version)
            publication.host.release()
            publication.tensor = None
            publication.consumed = True
            return result

    def commit_owner_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """CPU task after H2D/broadcast completion; owner backing needs no D2H."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_for(self.rank) != self.rank:
                raise RuntimeError("Only the owner can commit its authoritative backing")
            self._validate_bucket_commit(bucket_id, version)
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.master_version != version or entry.weight.backing_version != version:
                    raise RuntimeError("Owner master and publication versions disagree")
            if bucket.residency == Residency.RESIDENT.value and tensor is not self._bucket_residents[bucket_id]:
                raise ValueError("Resident publication must use the fixed resident arena")
            buffers = self._publication_buffers.get(bucket_id)
            if buffers is not None and tensor is not buffers.tensors["payload"]:
                raise ValueError("Streamed publication must commit its active slot payload")
            return self._finish_bucket_publication(bucket_id, version)

    def commit_local_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """Singleton streamed buckets publish CPU backing without a device trip."""
        return self.commit_owner_bucket_publication(bucket_id, version, tensor)

    def _checkpoint_optimizer_ownership(self) -> dict[str, Any]:
        """Global state-copy identities for local parameters, without native handles."""
        return {
            key: (bucket.owner_rank, tuple(
                (item.group.name, item.group.kind, item.group.ranks, item.owner_rank)
                for item in bucket.optimizer_owners))
            for bucket in self.buckets.values() if bucket.optimizer_owners for key in bucket.keys
        }

    def state_dict(self) -> dict[str, Any]:
        """CPU checkpoint at a drained step boundary.

        Device-resident authoritative components are copied synchronously to
        CPU here. Training must already be drained before checkpointing starts.
        """
        with self.lock:
            self.weights.require_drained()
            if any(
                entry.weight.pending_version is not None
                or entry.weight.backing_version != entry.version
                or (entry.master is not None and entry.master_version != entry.version)
                for entry in self.entries.values()
            ):
                raise RuntimeError("Checkpoint cannot contain an uncommitted weight publication")
            ownership = self._checkpoint_optimizer_ownership()
            return {
                "format_version": 2 if ownership else 1,
                **({"optimizer_ownership": ownership} if ownership else {}),
                "rank": self.rank,
                "parameters": {
                    key: {
                        "owner_rank": entry.spec.owner_rank,
                        "optimizer": asdict(entry.spec.optimizer),
                        "optimizer_plan_signature": get_optimizer(entry.spec.optimizer).plan(
                            tuple(entry.backing.shape), entry.spec.optimizer).signature,
                        "version": entry.version,
                        "optimizer_step": entry.optimizer_step,
                        "backing": entry.backing.detach().to(device="cpu", copy=True),
                        "master": entry.master.detach().to(device="cpu", copy=True) if entry.master is not None else None,
                        "optimizer_state": {name: value.detach().to(device="cpu", copy=True)
                                            for name, value in entry.optimizer_state.items()},
                    }
                    for key, entry in self.entries.items()
                },
            }

    def load_state_dict(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore on a drained runtime; sharding topology must match.

        This explicit initialization/checkpoint boundary may perform blocking
        CPU-to-device copies. Resharding belongs to a checkpoint adapter and is
        never guessed from rank numbers. With a CPU hierarchy, ALL world ranks
        restore collectively: validation and shared writes are fenced before
        any rank can reuse a gradient epoch. Replicated optimizer layouts also
        restore collectively and validate all state copies before writing;
        they use schema v2 with explicit shard memberships and owner identities.
        Legacy layouts retain the v1 schema.
        """
        import torch

        with self.lock, torch.no_grad():
            parameters, failure, fingerprints = {}, None, {}
            replicated = (self.layout_plan is not None and
                          any(len(bucket.owner_ranks) > 1 for bucket in self.layout_plan.buckets))
            try:
                parameters = self._validate_checkpoint(checkpoint)
                if replicated:
                    for bucket in self.buckets.values():
                        if not bucket.optimizer_owners:
                            continue
                        for key in bucket.keys:
                            saved = parameters[key]
                            owner_state = None if saved["master"] is None else (
                                saved["optimizer_step"], _tensor_fingerprint(saved["master"]),
                                tuple((name, _tensor_fingerprint(value))
                                      for name, value in sorted(saved["optimizer_state"].items())),
                            )
                            fingerprints[key] = _tensor_fingerprint(saved["backing"]), owner_state
            except Exception as error:
                failure = error
            collective = (self._communicator is not None and self.layout_plan is not None
                          and (bool(self.layout_plan.hierarchies) or replicated))
            if collective:
                packet = (None if failure is None else f"{type(failure).__name__}: {failure}",
                          {key: saved["version"] for key, saved in parameters.items()}, fingerprints)
                # Explicit checkpoint boundary: propagate local validation
                # failures and retire every rank before changing shared bytes.
                packets = self._communicator.groups.exchange_cpu_metadata(packet)
                failures = [packet[0] for packet in packets if packet[0] is not None]
                if failures:
                    raise ValueError("Distributed checkpoint validation failed: " + "; ".join(failures)) from failure
                versions = {}
                for _, saved_versions, _ in packets:
                    for key, version in saved_versions.items():
                        if versions.setdefault(key, version) != version:
                            raise ValueError("Checkpoint replicas disagree on parameter versions")
                if replicated:
                    groups = {group.name: group for group in self.layout_plan.groups}
                    for bucket in self.layout_plan.buckets:
                        if not bucket.optimizer_owners:
                            continue
                        for key in bucket.keys:
                            backings = [packets[rank][2][key][0] for rank in groups[bucket.group].ranks]
                            states = [packets[rank][2][key][1] for rank in bucket.owner_ranks]
                            if any(value != backings[0] for value in backings[1:]):
                                raise ValueError(f"Checkpoint replicas disagree on parameter backing for {key}")
                            if any(value != states[0] for value in states[1:]):
                                raise ValueError(f"Checkpoint optimizer state replicas disagree for {key}")
            elif failure is not None:
                raise failure
            self.weights.restore_many({
                key: (saved["backing"], saved["version"]) for key, saved in parameters.items()
                if key not in self._gradient_arenas
            })
            for key in self._gradient_arenas:
                if self.layout_plan.region(key, "backing")[0].cpu_location(self.rank) == self.rank:
                    self.entries[key].backing.copy_(parameters[key]["backing"])
            for key, entry in self.entries.items():
                saved = parameters[key]
                if entry.master is not None:
                    entry.master.copy_(saved["master"])
                for name, tensor in entry.optimizer_state.items():
                    tensor.copy_(saved["optimizer_state"][name])
                entry.master_version = saved["version"]
                entry.optimizer_step = saved["optimizer_step"]
                if key not in self._gradient_arenas:
                    entry.gradient.zero_()
            for arena in {id(value): value for value in self._gradient_arenas.values()}.values():
                with arena.lock():
                    # Restore runs after all producers retire; the barrier below
                    # keeps every participant's reset ahead of new contributions.
                    arena.tensor.zero_()
                    arena.write_version(-1)
            self._gradient_version = -1
            if collective:
                self._communicator.groups.cpu_world_barrier()
            for key in self._gradient_arenas:
                entry = self.entries[key]
                version = parameters[key]["version"]
                entry.weight.version = entry.weight.backing_version = version
                entry.weight.pending_version = None
                if entry.spec.residency is Residency.RESIDENT:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.gpu_version = version

    def _validate_checkpoint(self, checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
        import torch

        self.weights.require_drained()
        ownership = self._checkpoint_optimizer_ownership()
        if (checkpoint.get("format_version") != (2 if ownership else 1)
                or checkpoint.get("rank") != self.rank):
            raise ValueError("Checkpoint format or rank does not match")
        if checkpoint.get("optimizer_ownership", {}) != ownership:
            raise ValueError("Checkpoint optimizer shard groups or owners changed")
        parameters = checkpoint.get("parameters", {})
        if set(parameters) != set(self.entries):
            raise ValueError("Checkpoint parameter identities do not match")
        # Validate everything before changing any authoritative state.
        for key, entry in self.entries.items():
            saved = parameters[key]
            if saved["owner_rank"] != entry.spec.owner_rank:
                raise ValueError(f"Optimizer ownership changed for {key}")
            if saved["optimizer"] != asdict(entry.spec.optimizer):
                raise ValueError(f"Optimizer configuration changed for {key}")
            # Older v1 checkpoints have no phase metadata. New checkpoints
            # also reject changed algorithm recipes or state/phase layouts.
            if ("optimizer_plan_signature" in saved and saved["optimizer_plan_signature"]
                    != get_optimizer(entry.spec.optimizer).plan(
                        tuple(entry.backing.shape), entry.spec.optimizer).signature):
                raise ValueError(f"Optimizer implementation plan changed for {key}")
            if (isinstance(saved["version"], bool) or not isinstance(saved["version"], int)
                    or saved["version"] < 0):
                raise ValueError("Checkpoint versions must be nonnegative integers")
            if (isinstance(saved["optimizer_step"], bool) or not isinstance(saved["optimizer_step"], int)
                    or saved["optimizer_step"] < 0):
                raise ValueError("Optimizer steps must be nonnegative integers")
            tensors = [(saved["backing"], entry.backing)]
            if (saved["master"] is None) != (entry.master is None):
                raise ValueError(f"Master state ownership mismatch for {key}")
            if entry.master is not None:
                tensors.append((saved["master"], entry.master))
            if set(saved["optimizer_state"]) != set(entry.optimizer_state):
                raise ValueError(f"Optimizer state names differ for {key}")
            tensors.extend((saved["optimizer_state"][name], tensor) for name, tensor in entry.optimizer_state.items())
            for source, target in tensors:
                if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                        or source.shape != target.shape or source.dtype != target.dtype):
                    raise ValueError(f"Checkpoint tensor shape, dtype, or device mismatch for {key}")
        for bucket in self.buckets.values():
            versions = {parameters[key]["version"] for key in bucket.keys}
            steps = {parameters[key]["optimizer_step"] for key in bucket.keys}
            if len(versions) != 1 or len(steps) != 1:
                raise ValueError("Checkpoint bucket members must have matching versions and optimizer steps")
        return parameters

    def _optimizer_plan(self, spec: ParameterSpec, shape: tuple[int, ...]) -> OptimizerPlan:
        plan = get_optimizer(spec.optimizer).plan(shape, spec.optimizer)
        cpu_offload = (spec.gradient_residency == "cpu" and spec.master_weight_residency == "cpu"
                       and spec.optimizer_state_residency == "cpu")
        plan.validate_execution(self.device.type, cpu_offload=cpu_offload)
        return plan

    @staticmethod
    def _require_owner(entry: ParameterEntry) -> None:
        if entry.master is None:
            raise RuntimeError(f"This rank does not own optimizer state for {entry.spec.key}")

    @staticmethod
    def _require_cpu_components(entry: ParameterEntry) -> None:
        if entry.spec.master_weight_residency != "cpu" or entry.spec.optimizer_state_residency != "cpu":
            raise ValueError("Device-resident components require the component update API")

"""ParameterStore construction, arena ownership and weight-transfer delegation.

Navigation: records.py defines entries/transfer packets; gradients.py handles
accumulation; optimizer_updates.py manages candidate updates; publication.py
commits visible weights; snapshots.py implements drained state export/restore.
optimizer_tasks.py holds complete-unit state on an independent compute rank.
Private implementation fragments share this one store and lock, own no state
and do not initialize a separate lifecycle. WeightStore remains responsible
for compute-weight copies, transfer leases and published versions.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import traceback
import warnings
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from ...core import TaskContext
from ...core.cache import VersionedDict
from ...core.collectives import CpuCommunicationPlan
from ...core.parameter_layout import ParameterLayoutIndex
from ..optimizers.base import disjoint_candidates, tensor_byte_interval
from ..optimizers.contracts import OptimizerPlan
from ..optimizers.runtime import plain_optimizer_settings
from ..policy.contracts import cpu_optimizer_inputs
from .layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketLayout, BucketLayoutPlan, ParameterRegion, PersistentBufferSpec
from ...runtime.memory import HostBatch, PinnedPool
from ...runtime.profiling import profile_lock
from ...runtime.backends.compilation import prepare_compile_options
from ...runtime.parameter_layout import complete_layouts, packed_view
from ...runtime.host_memory import PosixSharedMemoryBackend, SharedArena, SharedMemoryBackend
from ...runtime.weights import (
    DEFAULT_MAX_PINNED_BYTES, Residency, WeightEntry, WeightLease, WeightStaging, WeightStore,
)
from .buffers import BufferSlotPlan, TEMPORARY_DEVICE_SLOT_GROUPS, buffer_plan_metadata, buffer_slot_bytes, plan_buffer_slots
from ..optimizers import OptimizerConfig, OptimizerUnitLayout, get_optimizer

# Keep record aliases available to existing state.store callers; the private
# lifecycle implementations import their records directly from records.py.
from .records import (
    ParameterSpec, ParameterEntry, OptimizerStaging, DeviceOptimizerState,
    DeviceUpdate, HostUpdate, GradientTransfer, GradientReductionTransfer, CpuOptimizerUpdate, ComponentOptimizerUpdate,
)
from .gradients import _GradientLifecycle
from .optimizer_updates import _OptimizerUpdates
from .optimizer_compilation import _OptimizerCompilation
from .optimizer_tasks import _OptimizerTasks
from .publication import _PublicationLifecycle
from .sharded import _ShardedWeights
from .sliced import HybridShardGroups, SlicedPlan, plan_optimizer_partition
from .sliced_updates import _SlicedUpdates
from .snapshots import _StateSnapshots, _tensor_fingerprint, hybrid_initialization


class _TransferRetirement(Protocol):
    cancel_retirement: Callable[[], None] | None

    def discard(self) -> None: ...


def _matches_placement(spec: ParameterSpec, bucket: BucketLayout) -> bool:
    return (spec.dtype == bucket.dtype and spec.residency.value == bucket.residency
            and spec.gradient_residency == bucket.gradient_residency
            and spec.host_gradient_reduction == bucket.host_gradient_reduction
            and spec.master_weight_residency == bucket.master_weight_residency
            and spec.optimizer_state_residency == bucket.optimizer_state_residency
            and spec.grad_storage_dtype == bucket.grad_storage_dtype)


class ParameterStore(_GradientLifecycle, _OptimizerUpdates, _SlicedUpdates, _ShardedWeights, _OptimizerCompilation, _OptimizerTasks,
                     _PublicationLifecycle, _StateSnapshots):
    """One rank's training state, with weights delegated to WeightStore.

    Owner ranks are global ranks. Every replica must register the same initial
    value or explicitly synchronize before training. Master owners allocate FP32
    parameters; local optimizers colocate their state with that ownership.
    Distributed optimizer tasks instead retain full-unit state on their declared
    compute hosts, independently of parameter shards and CPU/device placement.
    CPU gradients use FP32 storage; device gradients
    may use FP32 or BF16 storage with FP32 arithmetic in accumulation kernels.
    Backward gradients are transient inputs to that accumulation buffer.
    """

    def __init__(self, device: Any = "cuda", rank: int = 0, max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES,
                 *, optimizer_compile_options: Mapping[str, Any] | None = None,
                 optimizer_matrix_batch_bytes: int = 0) -> None:
        self._set_optimizer_matrix_batch_bytes(optimizer_matrix_batch_bytes)
        self._optimizer_compile_options = (None if optimizer_compile_options is None else
                                           prepare_compile_options(optimizer_compile_options))
        self._replicated_optimizer_boundaries: frozenset[Any] = frozenset()
        self._replicated_optimizer_configs: dict[str, OptimizerConfig] = {}
        self._replicated_optimizer_compile_options: dict[str, Any] | None = None
        self._optimizer_compile_environment: Any = None
        self._optimizer_artifact_groups: tuple[Any, ...] = ()
        self._optimizer_artifact_controls: tuple[str, ...] = ()
        self._optimizer_artifact_key: Any = None
        self._optimizer_artifact_buckets: dict[str, Any] = {}
        self._compiled_optimizer_math: dict[Any, Any] = {}
        self._optimizer_branch_storage: dict[str, tuple[Any, ...]] = {}
        self.weights = WeightStore(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        self.entries: VersionedDict[str, ParameterEntry] = VersionedDict()
        self.layout_plan: BucketLayoutPlan | None = None
        self._sliced_plan: SlicedPlan | None = None
        self._sliced_master = None
        self._sliced_moments: dict[str, Any] = {}
        self._sliced_version = 0
        self._sliced_storage: dict[str, tuple[Any, ...]] = {}
        self.buckets: dict[str, BucketLayout] = {}
        self.bucket_order: tuple[str, ...] = ()
        self.arenas: dict[str, Any] = {}
        self._bucket_backings: dict[str, Any] = {}
        self._bucket_gradients: dict[str, Any] = {}
        self._owner_reduced_buckets: dict[str, Any] = {}
        self._owner_reduced_gradients: dict[str, Any] = {}
        self._bucket_residents: dict[str, Any] = {}
        self._publication_buffers: dict[str, HostBatch] = {}
        self._slot_signature: Any = None
        self._live_cpu_transfers: dict[int, tuple[Any, _TransferRetirement]] = {}
        self._aborted_transfer_bindings: Any = None
        self._host_arenas: dict[str, SharedArena] = {}
        self._gradient_arenas: dict[str, SharedArena] = VersionedDict()
        self._gradient_version = -1
        self._communicator: Any = None
        self._checkpoint_replicas: dict[str, tuple[int, ...]] = {}
        self._cpu_publication_mirrors: dict[str, tuple[int, HostBatch]] = {}
        self._bf16_gradient_warning_emitted = False
        self.parameter_layouts: tuple[Any, ...] = ()
        self._parameter_layout_index = ParameterLayoutIndex(())
        self._state_structure_generation = 0
        self._storage_bindings_token = None
        self._configure_optimizer_tasks(None)

    def _set_optimizer_matrix_batch_bytes(self, budget: int) -> None:
        if type(budget) is not int or budget < 0:
            raise ValueError("optimizer_matrix_batch_bytes must be a nonnegative integer")
        self._optimizer_matrix_batch_bytes = budget

    def _state_structure_changed(self) -> None:
        self._state_structure_generation += 1

    @property
    def parameter_layout_index(self) -> ParameterLayoutIndex:
        layouts = getattr(self, "parameter_layouts", ())
        current = getattr(self, "_parameter_layout_index", None)
        if current is None or current.layouts is not layouts:
            self._parameter_layout_index = ParameterLayoutIndex(layouts)
        return self._parameter_layout_index

    @property
    def parameter_layout_by_name(self) -> Mapping[str, Any]:
        return self.parameter_layout_index.by_name

    def _state_cache_token(self) -> Any:
        if not isinstance(self.entries, VersionedDict) or not isinstance(self.weights.entries, VersionedDict):
            return None  # Legacy external mutable mappings remain conservatively uncached.
        # Either registry can replace a record independently. A valid pair
        # must still share one weight entry and its invalidation callback.
        weights = self.weights.entries
        identity = (id(self.entries), self.entries.revision, id(weights), weights.revision)
        if identity != getattr(self, "_guarded_entries", None):
            for key, entry in self.entries.items():
                if not isinstance(entry, ParameterEntry) or weights.get(key) is not entry.weight:
                    return None
                entry.bind_structure_guard(self._state_structure_changed)
            self._guarded_entries = identity
        arenas_revision = getattr(getattr(self, "_gradient_arenas", None), "revision", None)
        if arenas_revision is None:
            return None
        return (identity, getattr(self, "_state_structure_generation", 0), id(getattr(self, "parameter_layouts", ())),
                id(self._gradient_arenas), arenas_revision)

    def _check_transfer_bindings(self, ctx: TaskContext | None) -> None:
        if (ctx is not None and ctx.bindings is not None and self._aborted_transfer_bindings is not None
                and self._aborted_transfer_bindings() is ctx.bindings):
            raise RuntimeError("Transfer belongs to a failed step")

    def _arm_transfer_retirement(self, packet: _TransferRetirement, ctx: TaskContext | None) -> bool:
        """Retain a transfer through its last consumer or a confirmed backend drain."""
        if ctx is None:
            return False
        try:
            register = getattr(ctx.backend, "retire_on_close", None)
            if callable(register):
                packet.cancel_retirement = register(packet.discard)
            elif ctx.bindings is not None:
                with self.lock:
                    self._check_transfer_bindings(ctx)
                    self._live_cpu_transfers[id(packet)] = (ctx.bindings, packet)
            else:
                return False
            return True
        except BaseException:
            packet.discard()
            raise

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
        optimizer_compile_options: Mapping[str, Any] | None = None,
        optimizer_matrix_batch_bytes: int = 0,
        optimizer_partition: str = "bucket",
        sliced_unit_layouts: Mapping[str, OptimizerUnitLayout] | None = None,
        weight_partition: str = "replicated",
        initial_value_layout: str = "full",
        hybrid_groups: Mapping[str, HybridShardGroups] | None = None,
    ) -> ParameterStore:
        """Allocate final arenas once; the plan is authoritative for ownership.

        optimizer_partition="bucket" uses whole owners. "sliced" distributes
        contiguous valid ranges of FP32 optimizer fields across the replica group.
        With weight_partition="sharded" each key has its own cuts. Its local
        master is also its committed compute shard, without a full mirror.
        initial_value_layout="owned" accepts just the valid flat CPU elements
        per sharded key, including a zero-length vector for an empty owner.
        hybrid_groups maps the parent group to shard rows and replica columns.
        Register the groups on the communicator before collective setup.
        For Muon, sliced_unit_layouts names independent row or column units by
        storage key. A missing key uses its entire local matrix.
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
        # Validate compilation inside coordinated setup, so one rank's invalid
        # declaration cannot strand its peers in a later storage collective.
        store = cls(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        store._communicator = communicator
        optimizer_plan = getattr(plan, "optimizer_plan", None)
        store.optimizer_plan = optimizer_plan
        store.optimizer_tasks = {} if optimizer_plan is None else dict(optimizer_plan.task_by_id)
        store.optimizer_task_keys = frozenset(
            shard.key for task in store.optimizer_tasks.values() for shard in task.shards)
        replicated_optimizers = any(len(bucket.owner_ranks) > 1 for bucket in plan.buckets)
        task_copies = [task.replica_key for task in store.optimizer_tasks.values()]
        replicated_optimizers |= len(set(task_copies)) != len(task_copies)
        if replicated_optimizers and communicator is None:
            raise ValueError("Replicated optimizer state requires communicator= on every world rank")
        cpu_buckets = tuple(bucket for bucket in plan.buckets if bucket.gradient_residency == "cpu")
        explicit_placement = plan.topology is not None and any(
            buffer.location == "cpu" and any(
                plan.topology.cpu_locality(buffer.cpu_location(member)) is not None for member in buffer.ranks
            ) for buffer in plan.buffers
        )
        host_reductions = tuple(bucket for bucket in plan.buckets if bucket.host_gradient_reduction)
        # Only groups used by parameter buckets describe compute replicas.
        # A TP or pipeline group can also appear in the layout registry.
        bucket_groups = {bucket.group for bucket in plan.buckets}
        store._checkpoint_replicas = {group.name: group.ranks for group in plan.groups
                                      if group.name in bucket_groups and group.size > 1}
        cpu_setup = bool(cpu_buckets or host_reductions) or explicit_placement or replicated_optimizers or optimizer_plan is not None
        if cpu_setup and communicator is not None:
            communicator.groups.configure_cpu(plan.cpu_communication_plan())
        elif store._checkpoint_replicas and communicator is not None:
            # Reuse the same plan's CPU routes when present. Otherwise only
            # the metadata group is needed. Private buffer allocation stays local.
            control = communicator.groups.cpu_layout
            signature = plan.signature
            if control is None or control.source_signature != signature:
                control = CpuCommunicationPlan((), source_signature=signature)
            communicator.groups.configure_cpu(control)
        if communicator is None and any(
                len(group.ranks) > 1 for group in plan.groups
                if group.name in {bucket.group for bucket in (*cpu_buckets, *host_reductions)}):
            raise ValueError("Distributed CPU gradients require communicator= during from_plan setup on all ranks")
        local_buffers = tuple(plan.buffers_for_rank(rank))
        local_keys = {region.key for buffer in local_buffers if buffer.kind == "backing"
                      for region in buffer.regions}
        specs: dict[str, ParameterSpec] = {}
        backend: SharedMemoryBackend | None = None
        domain = None
        allocations: dict[str, tuple[int, str | None, bool]] = {}

        # All replica ranks must agree before a sharded initializer starts its
        # own collectives. Compare only the fixed-size recipe and value digests.
        fingerprints = None

        def finish_setup(failure: Exception | None, phase: str) -> None:
            try:
                if phase == "setup" and store._checkpoint_replicas and communicator is not None:
                    # Keep the default bucket setup packet empty on success.
                    packet = None
                    if failure is not None:
                        packet = f"{type(failure).__name__}: {failure}"
                    elif optimizer_partition == "sliced":
                        packet = (weight_partition, fingerprints and fingerprints[:2], fingerprints and fingerprints[2])
                    packets = communicator.groups.exchange_cpu_metadata(packet)
                    errors = [msg for msg in packets if isinstance(msg, str)]
                    if errors:
                        raise ValueError(f"CPU storage setup rejected: {errors}") from failure
                    declarations = {record[:2] if record else None for record in packets}
                    if len(declarations) != 1:
                        raise ValueError("Storage partitions, hybrid groups or optimizer recipes disagree across ranks")
                    if fingerprints is not None:
                        for group in sliced.transfers[0].hybrid.replicas:
                            if len({packets[r][2] for r in group.ranks}) != 1:
                                raise ValueError(f"Sharded replicas disagree on initial values in {group.name!r}")
                elif (cpu_setup or weight_partition == "sharded") and communicator is not None:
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
            store._sliced_plan = plan_optimizer_partition(optimizer_partition, plan,
                sliced_unit_layouts=sliced_unit_layouts, weight_partition=weight_partition,
                hybrid_groups=hybrid_groups)
            sharded = weight_partition == "sharded"
            owned = initial_value_layout == "owned"
            if initial_value_layout not in ("full", "owned") or (owned and not sharded):
                raise ValueError("initial_value_layout must be 'full' or, for sharded weights, 'owned'")
            sliced = store.sliced_plan
            if sliced is not None:
                if rank not in sliced.ranks:
                    raise ValueError("The store rank is not in the sliced replica group")
                if sliced.muon_keys and optimizer_compile_options is not None:
                    raise ValueError("Sliced Muon requires eager optimizer execution")
                if sharded and optimizer_compile_options is not None:
                    raise ValueError("Sharded weights require eager AdamW")
                if optimizer_compile_options is not None and any(
                        sliced.cpu_master(r) and sliced.cpu_moments(r) for r in sliced.ranks):
                    raise ValueError("Sliced CPU master and moments require eager AdamW")
                # Admit the actual private allocations, including ranks that
                # owned no whole bucket in the original plan.
                local_buffers = () if sharded else tuple(b for b in local_buffers if b.kind not in {"master", "state"})
                sliced_buffers = sliced.persistent_buffers(rank) if sharded else sliced.buffers(rank)
            else:
                sliced_buffers = ()
            store._set_optimizer_matrix_batch_bytes(optimizer_matrix_batch_bytes)
            store._prepare_optimizer_compilation(plan, optimizer_compile_options)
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
            for buffer in (*local_buffers, *sliced_buffers):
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
                if sliced is not None:
                    sliced.validate_config(key, spec.optimizer)
                shape = region.shape
                if owned:
                    part = sliced.local_region(rank, key)
                    shape = (0 if part is None else part.numel,)
                if (not isinstance(initial, torch.Tensor) or initial.device.type != "cpu"
                        or not initial.is_floating_point() or tuple(initial.shape) != shape):
                    raise ValueError(f"Initial value must be a matching floating CPU tensor: {key}")
                if not _matches_placement(spec, bucket):
                    raise ValueError(f"Parameter dtype/residency differs from the layout: {key}")
                if key in store.optimizer_task_keys:
                    tasks = store.optimizer_plan.tasks_by_key[key]
                    if any(task.optimizer != spec.optimizer for task in tasks):
                        raise ValueError(f"Optimizer task configuration differs from its parameter: {key}")
                    expected_states = set()
                else:
                    math_plan = store._optimizer_plan(spec, region.shape)
                    expected_states = set(math_plan.state_names)
                declared = declared_parameters[key]
                if set(declared.state_names) != expected_states:
                    raise ValueError(f"Optimizer state schema differs from the layout: {key}")
                specs[key] = replace(spec, owner_rank=bucket.owner_for(rank))
            if sharded:
                fingerprints = hybrid_initialization(sliced, mesh, rank, specs, initial_values, owned)
            # Keep warning-as-error failures inside the collective setup error
            # exchange before any rank starts allocating shared storage.
            store._warn_bf16_gradients(key for key, spec in specs.items()
                                       if spec.grad_storage_dtype == "bfloat16")
        except Exception as error:
            failure = error
        finish_setup(failure, "setup")

        if optimizer_plan is not None and communicator is not None:
            signatures = communicator.groups.exchange_cpu_metadata(optimizer_plan.signature)
            if any(signature != signatures[0] for signature in signatures[1:]):
                store.close()
                raise ValueError("Distributed optimizer task plans disagree across ranks")

        if replicated_optimizers:
            # Distinct optimizer owners must start from the same complete
            # parameters and algorithm. Exchange fingerprints, not model data.
            records, failure = {}, None
            try:
                records = {
                    key: (_tensor_fingerprint(initial_values[key]), asdict(spec.optimizer),
                          (tuple(task.math_plan.signature for task in store.optimizer_plan.tasks_by_key[key])
                           if key in store.optimizer_task_keys else
                           store._optimizer_plan(spec, tuple(initial_values[key].shape)).signature))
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
                        # Keep the agreed base across engine reconstruction
                        # and snapshot operations outside the engine.
                        if len(bucket.owner_ranks) > 1 and key in specs:
                            store._replicated_optimizer_configs[key] = specs[key].optimizer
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
            if buffer.kind in {"gradient", "reduced_gradient", "state"} and not shared:
                store.arenas[buffer.id].zero_()

        def initialize() -> None:
            def view(key: str, kind: str, state_name: str | None = None) -> Any:
                buffer, region = plan.region(key, kind, state_name)
                return store.arenas[buffer.id].narrow(0, region.offset_elements, region.numel).view(region.shape)

            sliced = store.sliced_plan
            if sliced is not None:
                fields = {}
                states_by_key = {}
                gradients = None
                for buffer in sliced_buffers:
                    if buffer.id in store.arenas:
                        raise ValueError(f"Sliced buffer id collision: {buffer.id}")
                    allocate(buffer)
                    if buffer.kind == "gradient":
                        gradients = store.arenas[buffer.id]
                        continue
                    tensor = fields[buffer.state_name] = store.arenas[buffer.id]
                    if buffer.kind == "state":
                        for region in buffer.regions:
                            states_by_key.setdefault(region.key, {})[buffer.state_name] = tensor.narrow(
                                0, region.offset_elements, region.numel)
                store._sliced_master = (fields.pop(None) if fields else
                                        torch.empty(0, dtype=torch.float32, device=store.device))
                store._sliced_moments = fields
                parts = {part.key: part for part in sliced.slices(rank)}
            for key in (key for key in plan.parameter_order if key in local_keys):
                spec, initial = specs[key], initial_values[key]
                if sharded:
                    backing = resident = None
                    part = parts.get(key)
                    gradient = (gradients.narrow(0, part.offset, part.numel) if part is not None
                                else store._sliced_master.new_empty(0))
                else:
                    gradient = view(key, "gradient")
                    backing = view(key, "backing")
                    if spec.gradient_residency != "cpu" or plan.region(key, "backing")[0].cpu_location(rank) == rank:
                        backing.copy_(initial)
                    resident = view(key, "resident") if spec.residency is Residency.RESIDENT else None
                    if resident is not None and spec.gradient_residency != "cpu":
                        resident.copy_(backing)
                weight = WeightEntry(spec.weight_spec(), backing, gpu_weight=resident)
                master, states = None, {}
                if sliced is not None:
                    part = parts.get(key)
                    if part is not None:
                        master = store._sliced_master.narrow(0, part.offset, part.numel)
                        source = initial if sharded else backing
                        master.copy_(source.reshape(-1).narrow(0, 0 if owned else part.start, part.numel))
                        states = states_by_key[key]
                        store._owner_reduced_gradients[key] = (gradient if sharded else
                            gradient.view(-1).narrow(0, part.start, part.numel))
                elif spec.owner_rank == rank:
                    if spec.host_gradient_reduction:
                        store._owner_reduced_gradients[key] = view(key, "reduced_gradient")
                    master = view(key, "master")
                    master.copy_(initial)
                    if key not in store.optimizer_task_keys:
                        names = get_optimizer(spec.optimizer).plan(tuple(initial.shape), spec.optimizer).state_names
                        states = {name: view(key, "state", name) for name in names}
                        get_optimizer(spec.optimizer).initialize_state_(master, states, spec.optimizer)
                store.weights.entries[key] = weight
                store.entries[key] = ParameterEntry(spec, weight, gradient, master, states,
                                                    _logical_shape=plan.region(key, "backing")[1].shape if sharded else None)
                store.entries[key].bind_structure_guard(store._state_structure_changed)
                if sharded or (sliced is not None and master is not None):
                    store._sliced_storage[key] = store._sliced_identity(store.entries[key])
            for bucket in plan.buckets:
                if not set(bucket.keys).issubset(local_keys):
                    continue
                store.buckets[bucket.id] = bucket
                if sharded:
                    continue
                for kind, target in (("backing", store._bucket_backings),
                                     ("gradient", store._bucket_gradients),
                                     ("reduced_gradient", store._owner_reduced_buckets),
                                     ("resident", store._bucket_residents)):
                    if kind == "resident" and bucket.residency != Residency.RESIDENT.value:
                        continue
                    if kind == "reduced_gradient" and (not bucket.host_gradient_reduction or rank not in bucket.owner_ranks):
                        continue
                    buffer, first = plan.region(bucket.keys[0], kind)
                    for relative in bucket.regions:
                        other_buffer, absolute = plan.region(relative.key, kind)
                        if other_buffer.id != buffer.id or absolute.offset_elements != first.offset_elements + relative.offset_elements:
                            raise ValueError("Bucket parameters must occupy one contiguous arena range")
                    target[bucket.id] = store.arenas[buffer.id].narrow(0, first.offset_elements, bucket.numel)
            layouts = complete_layouts(local_keys, getattr(plan, "parameter_layouts", ()))
            for layout in layouts:
                entries = [store.entries[key] for key in layout.keys]
                if len({(entry.spec.gradient_residency, entry.spec.grad_storage_dtype) for entry in entries}) != 1:
                    raise ValueError("A parameter layout requires matching gradient placement/dtype")
                packed_view({key: store.entries[key].gradient for key in layout.keys}, layout)
                arenas = [store._gradient_arenas.get(key) for key in layout.keys]
                if any(arena is not arenas[0] for arena in arenas):
                    raise ValueError("A parameter layout cannot span shared gradient arenas")
            store.weights.configure_parameter_layouts(layouts)
            store.parameter_layouts = layouts
            store._configure_optimizer_tasks(optimizer_plan)

        def refresh_residents() -> None:
            for bucket in store.buckets.values():
                if bucket.gradient_residency == "cpu" and bucket.residency == Residency.RESIDENT.value:
                    store._bucket_residents[bucket.id].copy_(store._bucket_backings[bucket.id])

        with torch.no_grad():
            # All ranks follow the same certified buffer order. A subgroup or
            # private allocation failure cannot strand a later overlapping group.
            buffers = plan.buffers if cpu_setup and communicator is not None else local_buffers
            for buffer in () if sharded else buffers:
                if store.sliced_plan is not None and buffer.kind in {"master", "state"}:
                    continue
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
                    records, task_records, controls, failure = {}, {}, (), None
                    try:
                        from ..optimizers.adamw import has_fused_cpu_adamw
                        from .optimizer_buckets import cpu_adamw_split, plan_cpu_optimizer_work

                        cpu_adamw = {}
                        config_for_key = lambda key: specs[key].optimizer
                        compiled = optimizer_compile_options is not None
                        replicated_work = {key: work.kind for work in plan_cpu_optimizer_work(
                            store.buckets.values(), rank, config_for_key, compiled=compiled,
                            target_bytes=plan.optimizer_group_bytes) if work.replicated for key in work.keys}
                        for bucket in store.buckets.values():
                            if len(bucket.owner_ranks) < 2 or rank not in bucket.owner_ranks:
                                continue
                            selected, _ = cpu_adamw_split(bucket, config_for_key, compiled=compiled)
                            if selected is not None:
                                recipe = ("cpu_adamw", has_fused_cpu_adamw())
                                cpu_adamw.update(dict.fromkeys(selected.keys, recipe))
                        records = {
                            key: (_tensor_fingerprint(entry.master), tuple(
                                (name, _tensor_fingerprint(value))
                                for name, value in sorted(entry.optimizer_state.items())),
                                store._optimizer_compile_record(("parameter", key),
                                    (store.optimizer_gradient(key), entry.master, *entry.optimizer_state.values())),
                                cpu_adamw.get(key), replicated_work.get(key))
                            for key, entry in store.entries.items()
                            if entry.master is not None and plan.bucket_for_parameter(key).optimizer_owners
                        }
                        task_records = {task_id: (tuple((name, _tensor_fingerprint(value))
                            for name, value in sorted(state.states.items())),
                            store._optimizer_compile_record(("task", task_id), tuple(state.states.values())))
                            for task_id, state in store.optimizer_unit_states.items()}
                        controls = store._optimizer_static_controls()
                    except Exception as error:
                        failure = error
                    finish_setup(failure, "initialized optimizer state")
                    packets = communicator.groups.exchange_cpu_metadata((records, task_records, controls))
                    try:
                        for bucket in plan.buckets:
                            if not bucket.optimizer_owners:
                                continue
                            for key in bucket.keys:
                                states = [packets[owner][0][key] for owner in bucket.owner_ranks]
                                if any(value[:2] != states[0][:2] for value in states[1:]):
                                    raise ValueError(f"Initialized optimizer state replicas disagree for {key}")
                                if any(value[2:] != states[0][2:] for value in states[1:]):
                                    raise ValueError(f"Replicated optimizer computation choices disagree for {key}")
                        if optimizer_plan is not None:
                            copies = {}
                            for task in optimizer_plan.tasks:
                                states = packets[task.host_rank][1][task.id]
                                previous = copies.setdefault(task.replica_key, states)
                                if previous[0] != states[0]:
                                    raise ValueError(f"Initialized optimizer task replicas disagree for {task.unit_key}")
                                if previous[1] != states[1]:
                                    raise ValueError(f"Replicated optimizer computation choices disagree for {task.unit_key}")
                        store._admit_optimizer_artifact_groups(packets)
                    except BaseException:
                        store.close()
                        raise
        store.layout_plan = plan
        store.bucket_order = tuple(store.buckets)
        return store

    @property
    def sliced_plan(self) -> SlicedPlan | None:
        return self._sliced_plan

    @property
    def weight_partition(self) -> str:
        return self.sliced_plan.weight_partition if self.sliced_plan is not None else "replicated"

    @property
    def device(self) -> Any:
        return self.weights.device

    @property
    def device_operations(self) -> Any:
        return self.weights.device_operations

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
            entry.bind_structure_guard(self._state_structure_changed)
            region = ParameterRegion(spec.key, 0, initial.numel(), tuple(initial.shape))
            self.buckets[spec.key] = BucketLayout(
                id=spec.key, keys=(spec.key,), group=f"local/{self.rank}", stage=0,
                owner_rank=spec.owner_rank, dtype=spec.dtype, residency=spec.residency.value,
                numel=initial.numel(), regions=(region,),
                gradient_residency=spec.gradient_residency,
                master_weight_residency=spec.master_weight_residency,
                optimizer_state_residency=spec.optimizer_state_residency,
                grad_storage_dtype=spec.grad_storage_dtype,
                gradient_reduction_device=spec.gradient_reduction_device,
            )
            self._bucket_backings[spec.key] = weight.backing.view(-1)
            self._bucket_gradients[spec.key] = gradient.view(-1)
            if spec.host_gradient_reduction and spec.owner_rank == self.rank:
                result = torch.zeros_like(gradient, device="cpu")
                self._owner_reduced_gradients[spec.key] = result
                self._owner_reduced_buckets[spec.key] = result.view(-1)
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

    def _validate_replica_configs(self) -> None:
        """Keep the agreed base recipe fixed while step controls vary."""
        for key, base in self._replicated_optimizer_configs.items():
            current = self.entries[key].spec.optimizer
            if current is base:
                continue
            # Only built-in immutable settings can certify a replacement
            # by value without invoking arbitrary extension equality.
            if not (plain_optimizer_settings(base) and plain_optimizer_settings(current) and current == base):
                raise ValueError(f"Replicated optimizer configuration changed for {key}; "
                                 "use step controls or rebuild the store collectively")

    def _validate_storage_bindings(self) -> None:
        """Admit replica recipes and all persistent views before any step or restore writes."""
        self._validate_bucket_bindings()
        # State mappings can replace individual moments without replacing
        # the entry. Check once at admission, never per bucket in the transfer.
        if self.sliced_plan is not None:
            for key, entry in self.entries.items():
                if self._sliced_identity(entry) != self._sliced_storage.get(key):
                    raise ValueError(f"Sliced optimizer storage changed for {key!r}")

    def _sliced_identity(self, entry: ParameterEntry) -> tuple[Any, ...] | None:
        identity = self._optimizer_task_tensor_identity
        gradient = (identity(entry.gradient),) if self.weight_partition == "sharded" else ()
        if entry.master is None and not entry.optimizer_state:
            return gradient or None
        states = tuple((name, identity(tensor)) for name, tensor in entry.optimizer_state.items())
        return identity(entry.master), states, *gradient

    def _validate_bucket_bindings(self) -> None:
        token = self._state_cache_token()
        if token is not None and token == self._storage_bindings_token:
            return
        with self.lock:
            if len(self.entries) != len(self.weights.entries):
                raise ValueError("Parameter and registered weight counts differ")
            self._validate_replica_configs()
            replacements = self._bucket_view_replacements()
            if replacements:
                self.weights.require_drained()
                if any(entry.weight.pending_version is not None for entry in self.entries.values()):
                    raise RuntimeError("Cannot replace bucket storage during publication")
                self._check_replacement_aliases(replacements)
                for views, key, tensor in replacements:
                    views[key] = tensor
            self._storage_bindings_token = token

    def _bucket_view_replacements(self) -> list[tuple[dict[str, Any], str, Any]]:
        import torch

        replacements = []
        fields = (("gradient", self._bucket_gradients), ("backing", self._bucket_backings),
                  ("gpu_weight", self._bucket_residents))
        for bucket in self.buckets.values():
            for region in bucket.regions:
                entry = self.entries[region.key]
                if self.sliced_plan is not None and not _matches_placement(entry.spec, bucket):
                    raise ValueError(f"Sliced optimizer placement changed for {region.key!r}")
                if entry.weight is not self.weights.entries.get(region.key):
                    raise ValueError(f"Parameter {region.key!r} lost its registered weight entry")
                if self.weight_partition == "sharded":
                    if (entry.backing is not None or entry.gpu_weight is not None
                            or entry._logical_shape != region.shape):
                        raise ValueError(f"Sharded weight layout changed for {region.key!r}")
                    continue
                for name, views in fields:
                    value = getattr(entry, name)
                    flat = views.get(bucket.id)
                    if flat is None and name == "gpu_weight" and value is None:
                        continue
                    if (flat is None or not isinstance(value, torch.Tensor) or value.layout != torch.strided
                            or value.shape != region.shape or value.device != flat.device or value.dtype != flat.dtype
                            or not value.is_contiguous() or value.requires_grad
                            or value.is_neg() or value.is_inference()):
                        raise ValueError(f"Invalid {name} storage for parameter {region.key!r}")
                    if (value.untyped_storage()._cdata == flat.untyped_storage()._cdata
                            and value.storage_offset() == flat.storage_offset() + region.offset_elements):
                        continue
                    # A single-region planned bucket may share its underlying
                    # arena with another bucket or another rank.
                    if self.layout_plan is not None:
                        raise ValueError(f"Parameter {region.key!r} {name} must retain its planned bucket region")
                    replacements.append((views, bucket.id, value.view(-1)))
        return replacements

    def _check_replacement_aliases(self, replacements: Sequence[tuple[dict[str, Any], str, Any]]) -> None:
        # A newly bound destination must not clobber an existing parameter,
        # gradient or optimizer state. Preserve unrelated optimizer aliases.
        replaced = {(id(views), key) for views, key, _ in replacements}
        spans = {}
        for key, entry in self.entries.items():
            for views in (self._bucket_gradients, self._bucket_backings, self._bucket_residents,
                          self._owner_reduced_buckets):
                if key in views and (id(views), key) not in replaced:
                    value = views[key]
                    spans.setdefault(value.device, []).append((*tensor_byte_interval(value), False))
            for value in (entry.master, *entry.optimizer_state.values()):
                if value is not None and value.numel():
                    spans.setdefault(value.device, []).append((*tensor_byte_interval(value), False))
        for _, _, value in replacements:
            spans.setdefault(value.device, []).append((*tensor_byte_interval(value), True))
        if not all(disjoint_candidates(intervals) for intervals in spans.values()):
            raise ValueError("Rebound gradient or weight overlaps another persistent tensor")

    def bucket_gradient(self, bucket_id: str) -> Any:
        """Return the persistent flat gradient view; never pack a temporary."""
        if self.weight_partition == "sharded":
            raise RuntimeError("Sharded gradients have no persistent full bucket")
        self._validate_bucket_bindings()
        return self._bucket_gradients[bucket_id]

    def bucket_backing(self, bucket_id: str) -> Any:
        if self.weight_partition == "sharded":
            raise RuntimeError("Sharded weights have no persistent full backing")
        self._validate_storage_bindings()
        return self._bucket_backings[bucket_id]

    def close(self) -> None:
        """Release host mappings after the executor and every reader are drained.

        External tensor views must also be retired. The backing files were
        already unlinked during initialization; closing releases local mappings
        and file descriptors, and performs no collective or device synchronize.
        """
        with self.lock:
            self.weights.require_drained()
            for candidate in self._optimizer_task_candidates.values():
                candidate.release()
            self._optimizer_task_candidates.clear()
            self.optimizer_unit_states.clear()
            self._replicated_optimizer_configs.clear()
            self.entries.clear()
            self.weights.entries.clear()
            self._bucket_backings.clear()
            self._bucket_gradients.clear()
            self._owner_reduced_buckets.clear()
            self._owner_reduced_gradients.clear()
            self._sliced_master = None
            self._sliced_moments.clear()
            self._sliced_storage.clear()
            self._bucket_residents.clear()
            self._gradient_arenas.clear()
            getattr(self, "_gradient_targets", {}).clear()
            getattr(self, "_gradient_recipes", {}).clear()
            getattr(self, "_optimizer_recipes", {}).clear()
            getattr(self, "_optimizer_branch_storage", {}).clear()
            getattr(self, "_compiled_optimizer_math", {}).clear()
            self._optimizer_artifact_key = None
            self.arenas.clear()
            for arena in self._host_arenas.values():
                arena.close()
            self._host_arenas.clear()

    def _buffer_slot_plan(
        self, prefetch_depth: int, optimizer_window: int,
        invocation_keys: Sequence[Sequence[str]], *, retained_keys: Sequence[str] = (),
        grad_transfer_window: int = 2,
    ) -> BufferSlotPlan:
        return plan_buffer_slots(
            buckets=tuple(self.buckets.values()), rank=self.rank, prefetch_depth=prefetch_depth,
            optimizer_window=optimizer_window, invocation_keys=invocation_keys,
            max_pinned_bytes=self.pool.capacity_bytes, retained_keys=retained_keys,
            sliced_plan=self.sliced_plan,
            grad_transfer_window=grad_transfer_window, parameter_layouts=self.parameter_layouts,
            optimizer_group_bytes=getattr(self.layout_plan, "optimizer_group_bytes", DEFAULT_OPTIMIZER_GROUP_BYTES),
            **buffer_plan_metadata(self.entries, self.optimizer_plan,
                                   compiled_optimizer=self._optimizer_compile_options is not None),
        )

    def _slot_layouts(self, *args, **kwargs):
        return self._buffer_slot_plan(*args, **kwargs).layouts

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
        plan = self._buffer_slot_plan(prefetch_depth, optimizer_window, invocation_keys,
                                     retained_keys=retained_keys, grad_transfer_window=grad_transfer_window)
        self._install_buffer_plan(plan, retained_keys)

    def _install_buffer_plan(self, plan: BufferSlotPlan, retained_keys: Sequence[str]) -> None:
        """Install the very work geometry used to compile this rank's step."""
        host, device = plan.layouts
        retained_keys = tuple(retained_keys)
        signature = (host, device, retained_keys)
        with self.lock:
            self.weights.require_drained()
            self._require_optimizer_tasks_drained()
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
            self._cpu_optimizer_work = plan.optimizer_work

    def stage_weights(self, keys: Iterable[str], version: int) -> WeightStaging:
        if self.weight_partition == "sharded":
            raise RuntimeError("Sharded weights require an explicit all-gather")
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

    def acquire_weights(self, keys: Iterable[str], version: int) -> WeightLease:
        if self.weight_partition == "sharded":
            raise RuntimeError("Sharded weights require an explicit all-gather")
        keys = tuple(dict.fromkeys(keys))
        with profile_lock(self.lock, "weights.store"):
            for key in keys:
                entry = self.entries[key]
                if entry.master is not None and entry.master_version != version:
                    raise RuntimeError(f"Cannot read {key} while a new publication is pending")
            return self.weights.acquire_weights(keys, version)

    def release_weights(self, lease: WeightLease, *, ctx: TaskContext | None = None) -> None:
        if self.weight_partition == "sharded":
            self._retire_sharded_lease(lease, ctx)
        else:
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

    def _optimizer_plan(self, spec: ParameterSpec, shape: tuple[int, ...]) -> OptimizerPlan:
        plan = get_optimizer(spec.optimizer).plan(shape, spec.optimizer)
        if any(state.shape != shape or state.dtype != "float32" for state in plan.states):
            raise ValueError("Local optimizer storage requires same-shape FP32 state; use an optimizer task")
        plan.validate_execution(self.device.type, cpu_offload=cpu_optimizer_inputs(spec))
        return plan

    def _require_owner(self, entry: ParameterEntry) -> None:
        if self.sliced_plan is not None:
            raise RuntimeError("Whole-owner updates cannot use sliced optimizer storage")
        if entry.master is None:
            raise RuntimeError(f"This rank does not own optimizer state for {entry.spec.key}")

    @staticmethod
    def _require_cpu_components(entry: ParameterEntry) -> None:
        if entry.spec.master_weight_residency != "cpu" or entry.spec.optimizer_state_residency != "cpu":
            raise ValueError("Device-resident components require the component update API")

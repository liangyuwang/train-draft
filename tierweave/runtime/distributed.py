"""PyTorch process groups and execution of explicit communication contracts.

PyTorch is imported only by runtime methods. Shared communication implementations
own backend calls; this module owns routes, leases and task completion.
"""
from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..core.communication import (
    SHARD_COLLECTIVES, CommunicationCall, GroupSpec, P2PTransfer, ParallelLayout, as_parallel_topology,
    validate_manifests, validate_splits,
)
from ..core.graph import Lane, TaskContext
from ..core.collectives import CpuCommunicationPlan, CpuCommunicationSource, SharedCollectiveRoute
from ..core.cache import VersionedDict
from ..communication.binding import bind_communication
from ..communication.collectives.coalesced import NCCL_BATCH, NCCL_PRIMITIVES
from ..communication.registry import default_implementations, get_communication_implementation
from ..communication.backends.coalescing import coalescing_manager
from ..communication.backends.torch_distributed import (
    GROUP_BACKENDS, create_group, destroy_group, transport_device, validate_group_backend,
)
from .communication_policy import CommunicationCapability, prepare_nccl_environment
from .backends.coalescing import CoalescingCapability, probe_coalescing_capability
from .coalescing import submit_collective_batch, validate_collective_batch

_RUNTIME_OPERATIONS = ("reduce", "broadcast", "all_reduce", "all_to_all", "p2p", "barrier")
# Only these explicitly selected CPU references complete on the calling thread.
_GLOO_REFERENCES = frozenset({"torch_all_gather_concat", "torch_all_reduce_slice"})


def _agree_group_creation(dist: Any, world_size: int, manifest: Any, error: str | None, group: Any) -> None:
    """Reject divergent setup before native subgroup names/store keys are allocated."""
    packet = (manifest, error)
    packets = [packet] if world_size == 1 else [None] * world_size
    if world_size > 1:
        dist.all_gather_object(packets, packet, group=group)
    failures = [f"rank {rank}: {item[1]}" for rank, item in enumerate(packets) if item[1] is not None]
    if failures:
        raise ValueError("Process group setup failed before subgroup creation: " + "; ".join(failures))
    different = [rank for rank, item in enumerate(packets) if item[0] != packets[0][0]]
    if different:
        raise ValueError(
            f"Process group creation settings differ from rank 0 on ranks {different}; "
            "every rank must supply the same complete group registry, backends, warmup and timeout "
            "(including groups it does not belong to)"
        )


class ProcessGroups:
    """Own subgroup handles created in the SAME order on every world rank."""

    def __init__(
        self, mesh: ParallelLayout, rank: int, handles: Mapping[str, Any], backend: str,
        *, group_backends: Mapping[str, str] | None = None,
    ) -> None:
        # Keep the caller's legacy view available, while runtime routing uses
        # one neutral, immutable registry and explicit pipeline paths.
        self.mesh = mesh
        self.parallel = as_parallel_topology(mesh)
        self.parallel.stage_of(rank)
        self.rank = rank
        self._routing_revision = 0
        self.specs = {spec.name: spec for spec in self.parallel.groups()}
        self.handles = dict(handles)
        self.backend = backend
        if group_backends is not None and set(group_backends) - self.specs.keys():
            raise ValueError("Backend selections reference unknown communication groups")
        if any(not isinstance(value, str) or not value.strip() for value in (group_backends or {}).values()):
            raise ValueError("Communication backend selections must be nonempty names")
        self._requested_backends = MappingProxyType(dict(group_backends or {}))
        # External/metadata handles have no verified backend until binding.
        self._group_backends: Mapping[str, str] = MappingProxyType({})
        self.cpu_layout: CpuCommunicationPlan | None = None
        self._cpu_routing_revision = 0
        self.cpu_specs = {}
        self.cpu_handles = {}
        self.parent_group = None
        self._cpu_configured = False
        self._closed = False
        self._communication_capability = CommunicationCapability(False, "Externally supplied process groups have unknown initialization settings")
        self._communication_handles: dict[str, Any] = {}
        self._communication_specs: dict[str, GroupSpec] = {}
        self._verified_routes: Any = None

    @property
    def requested_backends(self) -> Mapping[str, str]:
        return self._requested_backends

    @property
    def group_backends(self) -> Mapping[str, str]:
        """Verified WORLD and created subgroup choices, empty for borrowed metadata."""
        return self._group_backends

    @property
    def handles(self) -> VersionedDict[str, Any]:
        return self._handles

    @handles.setter
    def handles(self, handles: Mapping[str, Any]) -> None:
        self._handles = VersionedDict(handles)
        self._routing_revision += 1

    @property
    def specs(self) -> VersionedDict[str, GroupSpec]:
        return self._specs

    @specs.setter
    def specs(self, specs: Mapping[str, GroupSpec]) -> None:
        self._specs = VersionedDict(specs)
        self._routing_revision += 1

    def route_token(self) -> tuple[Any, ...]:
        """Owned routing metadata revision; handles themselves remain owner-managed."""
        return (self._routing_revision, self.handles.revision, self.specs.revision, self.rank, self._closed)

    @property
    def cpu_handles(self) -> VersionedDict[str, Any]:
        return self._cpu_handles

    @cpu_handles.setter
    def cpu_handles(self, handles: Mapping[str, Any]) -> None:
        self._cpu_handles = VersionedDict(handles)
        self._cpu_routing_revision += 1

    @property
    def cpu_specs(self) -> VersionedDict[str, GroupSpec]:
        return self._cpu_specs

    @cpu_specs.setter
    def cpu_specs(self, specs: Mapping[str, GroupSpec]) -> None:
        self._cpu_specs = VersionedDict(specs)
        self._cpu_routing_revision += 1

    def cpu_route_token(self) -> tuple[Any, ...]:
        """CPU route revision is independent of native device queue evidence."""
        return (self._cpu_routing_revision, self.cpu_handles.revision, self.cpu_specs.revision, self.rank, self._closed)

    @classmethod
    def create(
        cls, mesh: ParallelLayout, *, backend: str = "nccl", warmup: bool = True,
        timeout: timedelta | None = None,
        group_backends: Mapping[str, str] | None = None, parent_group: Any = None,
    ) -> ProcessGroups:
        """Caller initializes torch.distributed and binds the CUDA device first.

        With parent_group, only its members create groups and it becomes the
        runtime world. The trainer currently uses global ranks 0..N-1. All its
        members visit subgroups in the same order. The caller owns parent_group.

        All participating ranks collectively validate the complete group registry and
        settings before any subgroup is created. A rank-local registry is not
        sufficient, even when separate TP groups use disjoint ranks.
        Warmup barriers occur only at setup. They initialize NCCL communicators
        so a later subset of PP-group ranks can safely use batched P2P calls.
        """
        import torch.distributed as dist

        if not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed explicitly before creating groups")
        world = dist.group.WORLD if parent_group is None else parent_group
        world_size = dist.get_world_size() if parent_group is None else dist.get_world_size(parent_group)
        rank = dist.get_rank()
        if world_size < 1:
            raise ValueError("Only members may create process groups inside a parent group")
        manifest, error = None, None
        try:
            parallel = as_parallel_topology(mesh)
            if parent_group is not None and tuple(dist.get_process_group_ranks(parent_group)) != tuple(range(world_size)):
                raise ValueError("The parent group must use consecutive global ranks starting at zero")
            requested = dict(group_backends or {})
            if set(requested) - {spec.name for spec in parallel.groups()}:
                raise ValueError("Backend selections reference unknown communication groups")
            if any(not isinstance(value, str) or not value.strip() for value in requested.values()):
                raise ValueError("Communication backend selections must be nonempty names")
            if world_size != parallel.world_size:
                raise ValueError("Distributed world size does not match the mesh")
            if type(warmup) is not bool:
                raise TypeError("warmup must be a bool")
            if timeout is not None and not isinstance(timeout, timedelta):
                raise TypeError("timeout must be a timedelta or None")
            actual_world = str(dist.get_backend(world)).lower() if hasattr(dist, "get_backend") else None
            if "world" in requested and actual_world != requested["world"].lower():
                raise ValueError("Existing WORLD backend differs from its explicit selection")
            selected = {spec.name: requested.get(spec.name, backend)
                        for spec in parallel.groups() if spec.name != "world"}
            # Collect local validation failures as well as mismatches. Raising
            # on only one rank would strand peers in new_group or warmup.
            for name, value in selected.items():
                selected[name] = validate_group_backend(value, dist_module=dist)
            if actual_world is not None:
                validate_group_backend(actual_world, dist_module=dist)
            # Preserve preparation before the first possible NCCL collective,
            # including the WORLD object exchange used for setup agreement.
            capability = (prepare_nccl_environment() if any(value == "nccl" for value in selected.values()) or actual_world == "nccl" else
                          CommunicationCapability(False, "Concurrent CUDA queues require NCCL process groups"))
            manifest = (tuple((spec.name, spec.kind, spec.ranks,
                               actual_world if spec.name == "world" else selected[spec.name])
                              for spec in parallel.groups()), warmup, timeout)
        except Exception as failure:
            error = f"{type(failure).__name__}: {failure}"
        _agree_group_creation(dist, world_size, manifest, error, world)
        handles: dict[str, Any] = {"world": world}
        try:
            for spec in parallel.groups():
                if spec.name == "world":
                    continue
                handles[spec.name] = create_group(ranks=spec.ranks, backend=selected[spec.name],
                                                timeout=timeout, dist_module=dist,
                                                local_synchronization=parent_group is not None)
            instance = cls(mesh, rank, handles, backend, group_backends=requested)
            instance.parent_group = parent_group
            actual = dict(selected)
            if actual_world is not None:
                actual["world"] = actual_world
            instance._group_backends = MappingProxyType(actual)
            if capability.supported:
                try:
                    nccl = all(str(dist.get_backend(handles[spec.name])).lower() == "nccl"
                               for spec in parallel.groups() if rank in spec.ranks)
                except (AttributeError, RuntimeError, ValueError):
                    nccl = False
                if not nccl:
                    capability = CommunicationCapability(False, "Device group backends are not uniformly verified NCCL",
                                                         capability.nccl_version)
            instance._communication_capability = capability
            instance._communication_handles = dict(handles)
            instance._communication_specs = dict(instance.specs)
            if warmup:
                for spec in parallel.groups():
                    if rank in spec.ranks and spec.size > 1:
                        dist.barrier(group=handles[spec.name])
            return instance
        except BaseException:
            for spec in reversed(tuple(parallel.groups())):
                if spec.name != "world" and spec.name in handles and rank in spec.ranks:
                    try:
                        destroy_group(handles[spec.name], dist_module=dist)
                    except BaseException:
                        # Preserve the setup failure even if backend teardown fails.
                        pass
            raise

    def communication_capability(self) -> CommunicationCapability:
        """Return immutable setup evidence, rejecting later route/config changes."""
        capability = self._communication_capability
        if self._closed:
            return CommunicationCapability(False, "Process groups are closed")
        token = self.route_token()
        if token != self._verified_routes:
            if (self.handles.keys() != self._communication_handles.keys()
                    or any(self.handles[key] is not value for key, value in self._communication_handles.items())
                    or self.specs != self._communication_specs):
                return CommunicationCapability(False, "Process group handles changed or were supplied externally")
            self._verified_routes = token
        if capability.supported:
            current = prepare_nccl_environment()
            if not current.supported or current.nccl_version != capability.nccl_version:
                return current
        return capability

    def local(self, kind: str) -> GroupSpec:
        """Compatibility lookup; execution contracts reference explicit names."""
        return self.parallel.group_for_rank(kind, self.rank)

    def resolve(self, name: str, *, cpu: bool = False) -> tuple[GroupSpec, Any]:
        if self._closed:
            raise RuntimeError("Process groups are closed")
        specs, handles = (self.cpu_specs, self.cpu_handles) if cpu else (self.specs, self.handles)
        spec = specs[name]
        if self.rank not in spec.ranks:
            raise ValueError(f"Rank {self.rank} is not a member of {name}")
        return spec, handles[name]

    def configure_cpu(
        self, layout: CpuCommunicationPlan | CpuCommunicationSource, *, create: bool = True,
    ) -> None:
        """Bind CPU routes and create all Gloo data groups in a stable world order.

        Every world rank calls this at setup, even ranks without local routes.
        ``create=False`` only installs metadata for graph previews. Existing
        workload plans may supply a pure ``cpu_communication_plan`` projection;
        only that neutral result is retained. Local sharing groups and their
        representatives are explicit and need not follow physical hosts.
        """
        if self._closed:
            raise RuntimeError("Process groups are closed")
        if not isinstance(layout, CpuCommunicationPlan):
            projection = getattr(layout, "cpu_communication_plan", None)
            layout = projection() if callable(projection) else None
        if not isinstance(layout, CpuCommunicationPlan):
            raise TypeError("CPU groups require a CpuCommunicationPlan")
        if self.cpu_layout is not None and self.cpu_layout.signature != layout.signature:
            raise ValueError("CPU groups are already bound to a different layout")
        if self._cpu_configured:
            return
        specs = {"world": self.specs["world"]}
        for spec in layout.groups:
            if spec.name in specs and specs[spec.name].ranks != spec.ranks:
                raise ValueError("CPU group name collision")
            specs[spec.name] = spec
        self.cpu_layout = layout
        self.cpu_specs = dict(sorted(specs.items()))
        if not create:
            self.cpu_handles = {name: None for name in self.cpu_specs}
            return
        import torch.distributed as dist

        # Creating only this fixed group before comparing signatures avoids
        # entering different subgroup creation sequences on different ranks.
        world = create_group(ranks=self.specs["world"].ranks, backend="gloo", dist_module=dist,
                             local_synchronization=self.parent_group is not None)
        self.cpu_handles = {"world": world}
        signatures: list[Any] = [None] * self.parallel.world_size
        dist.all_gather_object(signatures, layout.signature, group=world)
        if any(signature != signatures[0] for signature in signatures):
            raise ValueError("CPU hierarchy layouts differ across ranks")
        for name, spec in self.cpu_specs.items():
            if name != "world":
                self.cpu_handles[name] = create_group(ranks=spec.ranks, backend="gloo", dist_module=dist,
                                                      local_synchronization=self.parent_group is not None)
        self._cpu_configured = True

    def cpu_local(self, bucket_id: str) -> tuple[GroupSpec, Any]:
        """Return this rank's replica-group/shared-memory-domain intersection."""
        if self.cpu_layout is None:
            raise RuntimeError("Configure CPU communication before accessing its groups")
        group = self.cpu_layout.route(bucket_id).local_group(self.rank)
        return self.resolve(group.name, cpu=True)

    def cpu_local_barrier(self, bucket_id: str) -> None:
        """Setup-only visibility fence after initializing shared domain storage."""
        import torch.distributed as dist

        spec, handle = self.cpu_local(bucket_id)
        if spec.size > 1:
            dist.barrier(group=handle)

    def exchange_cpu_metadata(self, value: Any) -> list[Any]:
        """World metadata exchange at collective setup/restore boundaries only."""
        import torch.distributed as dist

        spec, handle = self.resolve("world", cpu=True)
        gathered: list[Any] = [None] * spec.size
        dist.all_gather_object(gathered, value, group=handle)
        return gathered

    def broadcast_cpu_bytes(self, value: bytes | None, *, source: int) -> bytes:
        """Broadcast one trusted payload at a coordinated setup boundary.

        All world ranks participate; the caller admits the source and payload
        before transport. The runtime does not interpret or retain these bytes.
        """
        import torch.distributed as dist

        spec, handle = self.resolve("world", cpu=True)
        if source not in spec.ranks:
            raise ValueError("Byte broadcast source must belong to the world group")
        packet = [value if self.rank == source else None]
        dist.broadcast_object_list(packet, src=source, group=handle)
        if not isinstance(packet[0], bytes) or not packet[0]:
            raise ValueError("Setup byte broadcast requires a nonempty payload")
        return packet[0]

    def cpu_world_barrier(self) -> None:
        """Fence shared-storage restore before ranks resume graph execution."""
        import torch.distributed as dist

        spec, handle = self.resolve("world", cpu=True)
        if spec.size > 1:
            dist.barrier(group=handle)

    def preflight(self, calls: Sequence[CommunicationCall], *, control_group: Any) -> None:
        """Collect and validate plans through an explicit world-sized Gloo group.

        This is a host setup/graph-compilation operation, never a hot-path call.
        The caller owns and creates ``control_group`` on every rank.
        """
        self._preflight(tuple(calls), control_group)

    def _preflight(self, calls: tuple[CommunicationCall, ...], control_group: Any, *,
                   selection_digest: bytes | None = None, error: Exception | None = None) -> None:
        import torch.distributed as dist

        if str(dist.get_backend(control_group)).lower() != "gloo":
            raise ValueError("Preflight requires an explicit Gloo control group")
        if dist.get_world_size(control_group) != self.parallel.world_size:
            raise ValueError("Control group must contain all world ranks")
        gathered: list[Any] = [None] * self.parallel.world_size
        failure = None if error is None else f"{type(error).__name__}: {error}"
        packet = (self.rank, calls if error is None else (), selection_digest, failure)
        dist.all_gather_object(gathered, packet, group=control_group)
        errors = [f"rank {rank}: {message}" for rank, _, _, message in gathered if message]
        if errors:
            raise ValueError("Communication preflight failed: " + "; ".join(errors)) from error
        if any(digest != selection_digest for _, _, digest, _ in gathered):
            raise ValueError("Communication implementation selections differ across ranks")
        manifests = {rank: manifest for rank, manifest, _, _ in gathered}
        specs = dict(self.specs)
        for name in {call.group for manifest in manifests.values() for call in manifest if call.domain == "cpu"}:
            if name in self.cpu_specs:
                cpu = self.cpu_specs[name]
                if specs.setdefault(name, cpu).ranks != cpu.ranks:
                    raise ValueError("CPU and device groups with the same name must have matching ranks")
        validate_manifests(tuple(specs.values()), manifests)

    def close(self) -> None:
        """Call on all ranks after backend work is drained; does not destroy WORLD."""
        if self._closed:
            return
        import torch.distributed as dist

        for name in reversed(tuple(self.cpu_handles)):
            if self.cpu_handles[name] is not None and self.rank in self.cpu_specs[name].ranks:
                destroy_group(self.cpu_handles[name], dist_module=dist)
        self.cpu_handles.clear()
        for spec in reversed(tuple(self.specs.values())):
            if spec.name != "world" and self.rank in spec.ranks and self.handles.get(spec.name) is not None:
                destroy_group(self.handles[spec.name], dist_module=dist)
        self._closed = True


def _implementation_choices(value: Mapping[str, Mapping[str, str]] | None) -> Mapping[str, Mapping[str, str]]:
    """Freeze explicit per-route choices without probing a backend."""
    choices = {}
    for group, operations in (value or {}).items():
        if not isinstance(group, str) or not group or not isinstance(operations, Mapping):
            raise TypeError("Communication selections map group names to operation selections")
        prepared = {}
        for operation, name in operations.items():
            if operation not in _RUNTIME_OPERATIONS and operation not in SHARD_COLLECTIVES:
                raise ValueError(f"Runtime communication does not expose operation {operation!r}")
            info = get_communication_implementation(name)
            if info.operation != operation:
                raise ValueError("Selected implementation does not implement its declared operation")
            prepared[operation] = name
        choices[group] = MappingProxyType(dict(sorted(prepared.items())))
    return MappingProxyType(dict(sorted(choices.items())))


def _shard_implementation(binding: Any, operation: str) -> str:
    name = binding.implementations.get(operation)
    if name is None:
        raise ValueError(f"Explicitly select {operation!r} for group {binding.group_spec.name!r}")
    return name


def _check_clone_budget(temporary_bytes: int, required: int) -> None:
    if temporary_bytes < required:
        raise ValueError(f"torch_all_reduce_slice requires {required} temporary bytes for its input clone")


def _check_collective_device(binding: Any, device: Any) -> None:
    # A device-stream wait cannot make a host read safe. CPU payloads on an
    # accelerator executor must use the host communication lane.
    if device.type not in GROUP_BACKENDS[binding.backend].devices:
        raise ValueError(f"Collective on {binding.backend} cannot run on execution device {device}")
    transport_device(binding.group, binding.backend, device)


class Communicator:
    """In-place communication primitives for explicitly ordered COMM tasks.

    Operations use SUM, never implicit AVG. Callers own normalization and the
    choice of replica groups.
    NCCL operations may enqueue without host completion; consumers depend on
    the enclosing task completion. All tensors must be contiguous.
    """

    def __init__(
        self, groups: ProcessGroups, *,
        implementations: Mapping[str, Mapping[str, str]] | None = None,
        cpu_implementations: Mapping[str, Mapping[str, str]] | None = None,
        topologies: Mapping[str, str] | None = None,
    ) -> None:
        self.groups = groups
        self._implementations = _implementation_choices(implementations)
        self._cpu_implementations = _implementation_choices(cpu_implementations)
        if set(self.implementations) - groups.specs.keys():
            raise ValueError("Implementation selections reference unknown device communication groups")
        cpu_names = {"world", *getattr(groups, "cpu_specs", {})}
        if set(self.cpu_implementations) - cpu_names:
            raise ValueError("Implementation selections reference unknown CPU communication groups; configure CPU route metadata first")
        self._topologies = MappingProxyType(dict(sorted((topologies or {}).items())))
        if any(not isinstance(name, str) or not name or not isinstance(value, str) or not value
               for name, value in self.topologies.items()):
            raise ValueError("Communication topology declarations require nonempty names")
        if set(self.topologies) - (groups.specs.keys() | cpu_names):
            raise ValueError("Topology declarations reference unknown communication groups; configure CPU route metadata first")
        defaults = default_implementations(_RUNTIME_OPERATIONS, backends=GROUP_BACKENDS)
        operation_names = {*defaults.values(), NCCL_BATCH.info.name}
        operation_names.update(name for values in (self.implementations, self.cpu_implementations)
                               for selections in values.values() for name in selections.values())
        self._selection_signature = (
            tuple((name, tuple(operations.items())) for name, operations in self.implementations.items()),
            tuple((name, tuple(operations.items())) for name, operations in self.cpu_implementations.items()),
            tuple(self.topologies.items()),
            (getattr(groups, "backend", None), tuple(sorted(getattr(groups, "requested_backends", {}).items())),
             tuple(sorted(getattr(groups, "group_backends", {}).items()))),
            tuple(sorted(defaults.items())),
            tuple(get_communication_implementation(name).signature for name in sorted(operation_names)),
        )
        # Bind all route and contract details once. Per-step consensus exchanges
        # a fixed-size digest, independent of registry size or group count.
        encoded = json.dumps(self._selection_signature, separators=(",", ":"), allow_nan=False)
        self._selection_digest = hashlib.sha256(encoded.encode("utf-8")).digest()
        self._bindings: dict[tuple[bool, str], tuple[Any, Any, Any]] = {}
        self._prepared_routes_token: Any = None
        self._prepared_routes: tuple[Any, ...] = ()
        self._native_coalescing = all(
            defaults.get((operation, "nccl")) == native.info.name
            and all(choices.get(operation, native.info.name) == native.info.name
                    for choices in self.implementations.values())
            for operation, native in NCCL_PRIMITIVES.items())
        self._coalescing_configuration: CoalescingCapability | None = None
        self._batch_plans: dict[int, Any] = {}

    @property
    def implementations(self) -> Mapping[str, Mapping[str, str]]:
        return self._implementations

    @property
    def cpu_implementations(self) -> Mapping[str, Mapping[str, str]]:
        return self._cpu_implementations

    @property
    def topologies(self) -> Mapping[str, str]:
        return self._topologies

    @property
    def selection_signature(self) -> tuple[Any, ...]:
        """Global immutable choices and implementation contracts for agreement."""
        return self._selection_signature

    @property
    def selection_digest(self) -> bytes:
        """Stable cross-rank identity of the complete immutable selection."""
        return self._selection_digest

    def _route_binding(self, cpu: bool, group: str, spec: GroupSpec, handle: Any, dist: Any) -> Any:
        """Bind one live route once; replaced handles/specs invalidate that entry."""
        key = (cpu, group)
        previous = self._bindings.get(key)
        if previous is None or previous[0] is not spec or previous[1] is not handle:
            selections = (self.cpu_implementations if cpu else self.implementations).get(group, {})
            extra = tuple(operation for operation in selections if operation in SHARD_COLLECTIVES)
            binding = bind_communication(
                handle, group_spec=spec, implementations=selections,
                operations=(*_RUNTIME_OPERATIONS, *extra),
                topology=self.topologies.get(group, "unknown"), dist_module=dist, global_rank=self.groups.rank,
            )
            expected = getattr(self.groups, "requested_backends", {}).get(group) if not cpu else "gloo"
            if expected is not None and binding.backend != expected.lower():
                raise ValueError("Bound communication backend differs from its explicit selection")
            for name in binding.implementations.values():
                info = get_communication_implementation(name)
                if binding.backend == "gloo" and name in _GLOO_REFERENCES:
                    continue
                if not any(condition.matches_group(binding.backend, binding.topology, spec.size)
                           and True in condition.async_modes for condition in info.conditions):
                    raise ValueError(f"Runtime communication requires async submission support from {name!r}")
            self._bindings[key] = (spec, handle, binding)
            return binding
        return previous[2]

    def _binding(self, context: TaskContext, group: str, spec: GroupSpec, handle: Any, dist: Any) -> Any:
        return self._route_binding(context.lane is Lane.CPU_COMM, group, spec, handle, dist)

    def prepare_communication(self) -> tuple[Any, ...]:
        """Validate live routes before collective admission, without submitting work.

        The communicator owns one binding per local route. Group-map revisions
        invalidate setup; unchanged calls are constant-time. Replaced/removed
        routes release the old handle references on the next setup. Tensor
        dtype/device/layout checks still apply to each numerical invocation.
        """
        if self.groups._closed:
            raise RuntimeError("Process groups are closed")
        token = (self.groups.route_token(), self.groups.cpu_route_token())
        if token == self._prepared_routes_token:
            return self._prepared_routes
        import torch.distributed as dist

        prepared, live = [], set()
        for cpu, specs, handles in ((False, self.groups.specs, self.groups.handles),
                                   (True, self.groups.cpu_specs, self.groups.cpu_handles)):
            for name, spec in sorted(specs.items()):
                if self.groups.rank not in spec.ranks:
                    continue
                if handles.get(name) is None:
                    raise RuntimeError("Create process groups before preparing live communication")
                binding = self._route_binding(cpu, name, spec, handles[name], dist)
                live.add((cpu, name))
                prepared.append((cpu, name, binding.signature))
        self._bindings = {key: value for key, value in self._bindings.items() if key in live}
        self._prepared_routes = tuple(prepared)
        self._prepared_routes_token = token
        return self._prepared_routes

    def validate_all_reduce(
        self, group: GroupSpec, *, execution_device: Any, dtype: str, reduction: str,
    ) -> None:
        """Check a device all-reduce against its live route before plan agreement."""
        self.prepare_communication()
        route = self._bindings.get((False, group.name))
        if route is None or route[0] != group:
            raise ValueError(f"All-reduce route differs from declared group {group.name!r}")
        binding = route[2]
        _check_collective_device(binding, execution_device)
        info = get_communication_implementation(binding.implementations["all_reduce"])
        info.require(backend=binding.backend, device=execution_device.type, dtype=dtype,
                     topology=binding.topology, group_size=group.size, reduction=reduction, async_op=True)

    def validate_shard_collectives(
        self, calls: Sequence[CommunicationCall], *, execution_device: Any = None,
    ) -> None:
        """Check local AG/RS declarations against live routes without posting payloads."""
        self.prepare_communication()
        for call in calls:
            if call.operation not in SHARD_COLLECTIVES:
                continue
            cpu = call.domain == "cpu"
            if cpu and not self.groups._cpu_configured:
                raise ValueError("Shard collective requires a configured CPU data group")
            route = self._bindings.get((cpu, call.group))
            if route is None:
                raise ValueError(f"No local communication route for {call.group!r} in {call.domain}")
            spec, _, binding = route
            if call.rank_order != spec.ranks:
                raise ValueError(f"Shard collective rank order differs from group {call.group!r}")
            if not cpu and execution_device is not None:
                _check_collective_device(binding, execution_device)
            # CommunicationCall checks the tensor geometry and reduction. The
            # selected implementation can further constrain dtype and transport.
            name = _shard_implementation(binding, call.operation)
            info = get_communication_implementation(name)
            info.require(backend=binding.backend, device=GROUP_BACKENDS[binding.backend].devices[0],
                         dtype=call.dtype, topology=binding.topology, group_size=spec.size,
                         reduction=call.reduction or "none", async_op=name not in _GLOO_REFERENCES)
            if name == "torch_all_reduce_slice":
                import torch
                _check_clone_budget(call.temporary_bytes, math.prod(call.shape) * getattr(torch, call.dtype).itemsize)

    def preflight(
        self, calls: Sequence[CommunicationCall], *, control_group: Any, execution_device: Any = None,
    ) -> None:
        """Agree on live route admission, implementation choices and manifests in one exchange."""
        error = None
        try:
            calls = tuple(calls)
            self.validate_shard_collectives(calls, execution_device=execution_device)
        except Exception as failure:
            error = failure
        self.groups._preflight(calls, control_group, selection_digest=self.selection_digest, error=error)

    def describe_communication(self) -> dict[str, Any]:
        """Requested choices and routes actually bound so far; no implicit probes."""
        return {
            "implementations": {name: dict(value) for name, value in self.implementations.items()},
            "cpu_implementations": {name: dict(value) for name, value in self.cpu_implementations.items()},
            "topologies": dict(self.topologies),
            "bound_routes": [{"cpu": cpu, "name": name, **entry[2].to_dict()}
                             for (cpu, name), entry in sorted(self._bindings.items())],
        }

    def coalescing_capability(self, device: Any) -> CoalescingCapability:
        """Local setup evidence; negotiate support/compatibility across ranks."""
        if not self._native_coalescing:
            return CoalescingCapability(False, "Selected collective implementations do not support the native NCCL batch adapter")
        return probe_coalescing_capability(self.groups, device)

    def configure_coalescing(self, device: Any, *, enabled: bool) -> CoalescingCapability:
        """Freeze a collectively negotiated capability before graph execution."""
        if type(enabled) is not bool:
            raise TypeError("Collective coalescing enablement must be a bool")
        capability = self.coalescing_capability(device)
        old = self._coalescing_configuration
        if old is not None and (not enabled or capability.signature != old.signature or not capability.supported):
            raise ValueError("Rebuild the communicator to change its negotiated coalescing configuration")
        if enabled:
            if not capability.supported:
                raise ValueError(f"Collective coalescing is unsupported: {capability.reason}")
            self._coalescing_configuration = capability
        return capability

    def validate_coalescing(self, device: Any) -> None:
        """Recheck frozen evidence at each drained execution/preflight boundary."""
        old = self._coalescing_configuration
        if old is None:
            raise ValueError("Collective coalescing requires negotiated configuration")
        current = self.coalescing_capability(device)
        if not current.supported or current.signature != old.signature:
            raise ValueError("Collective coalescing capability changed; rebuild collectively")

    def collective_batch(
        self, context: TaskContext, tensors: Sequence[Any], *, calls: Sequence[CommunicationCall],
    ) -> tuple[Any, ...]:
        """Submit one certified homogeneous NCCL batch with one completion.

        No dynamic grouping or fallback occurs here. The planner and all-rank
        setup select the batch before execution. CPU/Gloo retain ordinary tasks.
        """
        if not self._native_coalescing:
            raise ValueError("Native collective batching would bypass explicitly selected implementations")
        tensors, calls = validate_collective_batch(context, tensors, calls, self.groups, cache=self._batch_plans)
        capability = self._coalescing_configuration
        if capability is None:
            raise ValueError("Collective coalescing requires negotiated configuration")
        if str(tensors[0].device) != capability.signature[1]:
            raise ValueError("Collective batch device differs from its negotiated configuration")
        backend_device = getattr(context.backend, "device", None)
        if backend_device is not None and str(backend_device) != capability.signature[1]:
            raise ValueError("Collective batch device differs from its execution backend")
        # The full probe runs at graph boundaries. These inexpensive checks
        # protect the action's selected route without probing every PG per batch.
        import torch.distributed as dist

        route = capability.routes.get(calls[0].group)
        spec, handle = self.groups.resolve(calls[0].group)
        if (route is None or tuple(spec.ranks) != route[1] or id(handle) != route[3]
                or id(coalescing_manager(dist)) != capability.signature[3]):
            raise ValueError("Collective batch process-group route or manager changed")
        spec, handle, dist = self._prepare(context, calls[0].group, *tensors)
        if spec.size > 1:
            submit_collective_batch(context, tensors, calls, handle=handle, dist=dist)
        return tensors

    def _prepare(self, context: TaskContext, group: str, *tensors: Any) -> tuple[GroupSpec, Any, Any]:
        if context.lane not in {Lane.COMM, Lane.CPU_COMM} or context.communication_order is None:
            raise ValueError("Distributed calls require an ordered communication task")
        import torch.distributed as dist

        cpu = context.lane is Lane.CPU_COMM
        queue = getattr(context, "communication_queue", None)
        if queue is not None:
            if cpu or queue != group:
                raise ValueError("Communication queue must match its declared device process group")
            validate_queue = getattr(context.backend, "validate_communication_queue", None)
            if callable(validate_queue):
                validate_queue(queue, self.groups)
        if cpu and not self.groups._cpu_configured:
            raise RuntimeError("Create the CPU data groups before executing host communication")
        spec, handle = self.groups.resolve(group, cpu=cpu)
        for tensor in tensors:
            if not tensor.is_contiguous():
                raise ValueError("Communication tensors must be contiguous")
            if cpu and tensor.device.type != "cpu":
                raise ValueError("CPU communication requires CPU tensors")
        context.retain(*tensors)
        # Calls from multiple groups inside a single action still establish
        # current-stream ordering before entering the next communicator.
        context.join_works()
        return spec, handle, dist

    def _host_barrier(self, context: TaskContext, group: str) -> None:
        spec, handle, dist = self._prepare(context, group)
        if spec.size > 1:
            work = self._binding(context, group, spec, handle, dist).barrier(async_op=True)
            context.track_work(work)
            context.join_works()

    def _host_route(self, context: TaskContext, route_id: str, tensor: Any) -> SharedCollectiveRoute:
        if context.lane is not Lane.CPU_COMM or self.groups.cpu_layout is None:
            raise ValueError("Hierarchical communication requires a configured CPU_COMM task")
        try:
            route = self.groups.cpu_layout.route(route_id)
        except KeyError as error:
            raise ValueError("Unknown shared CPU communication route") from error
        if tensor.device.type != "cpu" or not tensor.is_contiguous() or tensor.numel() != route.numel:
            raise ValueError("Hierarchical communication requires the declared contiguous CPU view")
        return route

    def host_reduce(self, context: TaskContext, bucket_id: str, tensor: Any) -> Any:
        """SUM shared partials exactly once per memory domain, then expose completion.

        Local producers already accumulated into the shared tensor. The first
        barrier waits for every local producer; only one representative sends
        that partial. All members finish together before the buffer is reused.
        """
        route = self._host_route(context, bucket_id, tensor)
        if str(tensor.dtype).removeprefix("torch.") != route.reduce_dtype:
            raise ValueError("CPU reduction dtype differs from the declared route")
        local = route.local_group(self.groups.rank)
        context.retain(tensor)
        self._host_barrier(context, local.name)
        if self.groups.rank == route.representative(self.groups.rank):
            self.reduce_to_owner(context, tensor, group=route.representative_group.name,
                                 owner=route.root_rank)
            context.join_works()
        self._host_barrier(context, local.name)
        return tensor

    def host_broadcast(
        self, context: TaskContext, bucket_id: str, tensor: Any, *, prepare: Any = None,
    ) -> Any:
        """Broadcast shared payloads after each local reader fence.

        The root callback prepares its payload after its local readers crossed
        the first fence. Other representatives enter broadcast only after their
        local readers crossed the same fence.
        """
        route = self._host_route(context, bucket_id, tensor)
        if str(tensor.dtype).removeprefix("torch.") != route.broadcast_dtype:
            raise ValueError("CPU broadcast dtype differs from the declared route")
        local = route.local_group(self.groups.rank)
        context.retain(tensor)
        self._host_barrier(context, local.name)
        if self.groups.rank == route.root_rank and prepare is not None:
            prepare()
        if self.groups.rank == route.representative(self.groups.rank):
            self.broadcast(context, tensor, group=route.representative_group.name,
                           owner=route.root_rank)
            context.join_works()
        self._host_barrier(context, local.name)
        return tensor

    def cpu_all_reduce(
        self, context: TaskContext, tensor: Any, *, group: str = "world", operation: str = "sum",
    ) -> Any:
        if context.lane is not Lane.CPU_COMM:
            raise ValueError("CPU reduction requires a CPU_COMM task")
        return self.all_reduce(context, tensor, group=group, operation=operation)

    def reduce_to_owner(self, context: TaskContext, tensor: Any, *, group: str, owner: int) -> Any:
        """SUM to a global owner rank. Nonowner tensor contents are unspecified."""
        spec, handle, dist = self._prepare(context, group, tensor)
        if owner not in spec.ranks:
            raise ValueError("Owner is not a member of the reduction group")
        if spec.size > 1:
            context.track_work(self._binding(context, group, spec, handle, dist).reduce(
                tensor, dst=owner, op="sum", async_op=True))
        return tensor

    def broadcast(self, context: TaskContext, tensor: Any, *, group: str, owner: int) -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if owner not in spec.ranks:
            raise ValueError("Owner is not a member of the broadcast group")
        if spec.size > 1:
            context.track_work(self._binding(context, group, spec, handle, dist).broadcast(
                tensor, src=owner, async_op=True))
        return tensor

    def all_reduce(self, context: TaskContext, tensor: Any, *, group: str = "world", operation: str = "sum") -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if operation not in {"sum", "max"}:
            raise ValueError("Supported reductions are sum and max")
        if spec.size > 1:
            context.track_work(self._binding(context, group, spec, handle, dist).all_reduce(
                tensor, op=operation, async_op=True))
        return tensor

    def shard_collective(
        self, context: TaskContext, call: CommunicationCall, output: Any, input: Any,
    ) -> Any:
        """Submit a declared AG or RS using its admitted order, route and scratch budget."""
        if not isinstance(call, CommunicationCall) or call.operation not in SHARD_COLLECTIVES:
            raise ValueError("Expected an all_gather_into_tensor or reduce_scatter declaration")
        lane = Lane.CPU_COMM if call.domain == "cpu" else Lane.COMM
        if (context.lane is not lane or context.communication_order != call.order
                or context.communication_queue != call.communication_queue):
            raise ValueError(f"Task order, domain or queue differs from the declaration for {call.group!r}")
        if (tuple(input.shape) != call.shape or tuple(output.shape) != call.output_shape
                or str(input.dtype).removeprefix("torch.") != call.dtype or output.dtype != input.dtype):
            raise ValueError(f"Tensor shape or dtype differs from the declaration for {call.group!r}")
        return self._shard_collective(context, output, input, call.group, call.operation,
                                      call.temporary_bytes, call.rank_order)

    def all_gather_into_tensor(
        self, context: TaskContext, output: Any, input: Any, *, group: str,
    ) -> Any:
        """Concatenate equal input shards on dimension zero in group rank order."""
        return self._shard_collective(context, output, input, group, "all_gather_into_tensor", 0)

    def reduce_scatter(
        self, context: TaskContext, output: Any, input: Any, *, group: str,
        operation: str = "sum", temporary_bytes: int = 0,
    ) -> Any:
        """Sum across ranks and deliver a contiguous, equal-sized leading slice.

        The explicit Gloo reference requires an input-sized temporary allocation.
        The caller reserves that budget for the duration of the task.
        """
        if operation != "sum":
            raise ValueError("Runtime reduce_scatter requires a sum reduction")
        if type(temporary_bytes) is not int or temporary_bytes < 0:
            raise ValueError("temporary_bytes must be a nonnegative integer")
        return self._shard_collective(context, output, input, group, "reduce_scatter", temporary_bytes)

    def _shard_collective(
        self, context: TaskContext, output: Any, input: Any, group: str, operation: str, temporary_bytes: int,
        rank_order: tuple[int, ...] | None = None,
    ) -> Any:
        spec, handle, dist = self._prepare(context, group, output, input)
        if rank_order is not None and rank_order != spec.ranks:
            raise ValueError(f"Shard collective rank order differs from group {group!r}")
        if handle is None:
            raise RuntimeError("Create process groups before executing a shard collective")
        binding = self._binding(context, group, spec, handle, dist)
        name = _shard_implementation(binding, operation)
        if context.lane is Lane.COMM:
            device = getattr(context.backend, "device", None)
            _check_collective_device(binding, input.device)
            if device is not None and (device.type != input.device.type
                                       or (device.type != "cpu" and device != input.device)):
                raise ValueError("Shard collective tensors must match the execution device")
        if not input.numel() or not output.numel():
            raise ValueError("Shard collective input and output must be nonempty")
        source, destination = input.data_ptr(), output.data_ptr()
        if source < destination + output.nbytes and destination < source + input.nbytes:
            raise ValueError("Shard collective input and output must not overlap")
        if name == "torch_all_reduce_slice":
            _check_clone_budget(temporary_bytes, input.nbytes)
        if temporary_bytes > context.resources.get("communication_temporary_bytes", 0):
            raise ValueError("Task did not reserve the declared communication_temporary_bytes")
        async_op = name not in _GLOO_REFERENCES
        on_post_error = context.record_completion_failure if async_op else None
        if operation == "reduce_scatter":
            work = binding.reduce_scatter_tensor(output, input, op="sum", async_op=async_op,
                                                 on_post_error=on_post_error)
        else:
            work = binding.all_gather_into_tensor(output, input, async_op=async_op, on_post_error=on_post_error)
        if async_op:
            if not callable(getattr(work, "wait", None)):
                error = RuntimeError(f"Asynchronous {operation} returned no completion")
                context.record_completion_failure(error)
                raise error
            context.track_work(work)
        return output

    def all_to_all(
        self, context: TaskContext, output: Any, input: Any, *, group: str,
        input_splits: Sequence[int] | None = None, output_splits: Sequence[int] | None = None,
    ) -> Any:
        spec, handle, dist = self._prepare(context, group, output, input)
        if input.ndim < 1 or output.ndim < 1:
            raise ValueError("All-to-all tensors require a leading split dimension")
        if input.shape[1:] != output.shape[1:] or input.dtype != output.dtype or input.device != output.device:
            raise ValueError("All-to-all input/output tails, dtype, and device must match")
        validate_splits(input_splits, input.shape[0], spec.size)
        validate_splits(output_splits, output.shape[0], spec.size)
        if spec.size == 1:
            if input.shape != output.shape:
                raise ValueError("Single-rank all-to-all shapes must match")
            output.copy_(input)
        else:
            context.track_work(self._binding(context, group, spec, handle, dist).all_to_all_single(
                output, input,
                output_split_sizes=list(output_splits) if output_splits is not None else None,
                input_split_sizes=list(input_splits) if input_splits is not None else None,
                async_op=True,
            ))
        return output

    def batch_p2p(self, context: TaskContext, transfers: Sequence[P2PTransfer], *, group: str) -> tuple[Any, ...]:
        """Post matching send/recv batches; all peers are GLOBAL ranks.

        Compile matching peer order on both ends (NCCL does not support tags).
        Use ProcessGroups.create(warmup=True) before subset P2P participation.
        Receives need preallocated tensors with agreed shape and dtype.
        """
        if not transfers:
            raise ValueError("P2P batch cannot be empty")
        tensors = tuple(transfer.tensor for transfer in transfers)
        spec, handle, dist = self._prepare(context, group, *tensors)
        for transfer in transfers:
            if transfer.direction not in {"send", "recv"}:
                raise ValueError("P2P direction must be send or recv")
            if transfer.peer not in spec.ranks or transfer.peer == self.groups.rank:
                raise ValueError("P2P peer must be another member of its group")
        binding = self._binding(context, group, spec, handle, dist)
        context.track_works(binding.batch_p2p(transfers, on_post_error=context.record_completion_failure))
        return tensors

"""PyTorch process groups and execution of explicit communication contracts.

PyTorch is imported only by runtime methods. Scheduling and training policy
remain with callers; this module depends only on core contracts.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Mapping, Sequence

from ..core.communication import (
    CommunicationCall, GroupSpec, P2PTransfer, ParallelLayout, as_parallel_topology,
    validate_manifests, validate_splits,
)
from ..core.graph import Lane, TaskContext
from ..core.collectives import CpuCommunicationPlan, CpuCommunicationSource, SharedCollectiveRoute
from ..core.cache import VersionedDict
from .communication_policy import CommunicationCapability, prepare_nccl_environment
from .coalescing import (
    CoalescingCapability, probe_coalescing_capability, submit_collective_batch,
    validate_collective_batch,
)


class ProcessGroups:
    """Own subgroup handles created in the SAME order on every world rank."""

    def __init__(self, mesh: ParallelLayout, rank: int, handles: Mapping[str, Any], backend: str) -> None:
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
        self.cpu_layout: CpuCommunicationPlan | None = None
        self.cpu_specs: dict[str, GroupSpec] = {}
        self.cpu_handles: dict[str, Any] = {}
        self._cpu_configured = False
        self._closed = False
        self._communication_capability = CommunicationCapability(False, "Externally supplied process groups have unknown initialization settings")
        self._communication_handles: dict[str, Any] = {}
        self._communication_specs: dict[str, GroupSpec] = {}
        self._verified_routes: Any = None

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

    @classmethod
    def create(
        cls, mesh: ParallelLayout, *, backend: str = "nccl", warmup: bool = True,
        timeout: timedelta | None = None,
    ) -> ProcessGroups:
        """Caller initializes torch.distributed and binds the CUDA device first.

        Warmup barriers occur only at setup. They initialize NCCL communicators
        so a later subset of PP-group ranks can safely use batched P2P calls.
        """
        import torch.distributed as dist

        parallel = as_parallel_topology(mesh)
        if not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed explicitly before creating groups")
        if dist.get_world_size() != parallel.world_size:
            raise ValueError("Distributed world size does not match the mesh")
        rank = dist.get_rank()
        capability = (prepare_nccl_environment() if str(backend).lower() == "nccl" else
                      CommunicationCapability(False, "Concurrent CUDA queues require NCCL process groups"))
        handles: dict[str, Any] = {"world": dist.group.WORLD}
        for spec in parallel.groups():
            if spec.name == "world":
                continue
            kwargs: dict[str, Any] = {"ranks": list(spec.ranks), "backend": backend}
            if timeout is not None:
                kwargs["timeout"] = timeout
            # Every global rank participates, including nonmembers. Never set
            # use_local_synchronization=True for overlapping groups here.
            handles[spec.name] = dist.new_group(**kwargs)
        instance = cls(mesh, rank, handles, backend)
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
        world = dist.new_group(ranks=list(self.specs["world"].ranks), backend="gloo")
        self.cpu_handles = {"world": world}
        signatures: list[Any] = [None] * self.parallel.world_size
        dist.all_gather_object(signatures, layout.signature, group=world)
        if any(signature != signatures[0] for signature in signatures):
            raise ValueError("CPU hierarchy layouts differ across ranks")
        for name, spec in self.cpu_specs.items():
            if name != "world":
                self.cpu_handles[name] = dist.new_group(ranks=list(spec.ranks), backend="gloo")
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
        import torch.distributed as dist

        if str(dist.get_backend(control_group)).lower() != "gloo":
            raise ValueError("Preflight requires an explicit Gloo control group")
        if dist.get_world_size(control_group) != self.parallel.world_size:
            raise ValueError("Control group must contain all world ranks")
        gathered: list[Any] = [None] * self.parallel.world_size
        dist.all_gather_object(gathered, (self.rank, tuple(calls)), group=control_group)
        manifests = {rank: manifest for rank, manifest in gathered}
        validate_manifests(tuple(self.specs.values()), manifests)

    def close(self) -> None:
        """Call on all ranks after backend work is drained; does not destroy WORLD."""
        if self._closed:
            return
        import torch.distributed as dist

        for name in reversed(tuple(self.cpu_handles)):
            if self.cpu_handles[name] is not None and self.rank in self.cpu_specs[name].ranks:
                dist.destroy_process_group(self.cpu_handles[name])
        self.cpu_handles.clear()
        for spec in reversed(tuple(self.specs.values())):
            if spec.name != "world" and self.rank in spec.ranks:
                dist.destroy_process_group(self.handles[spec.name])
        self._closed = True


class Communicator:
    """In-place communication primitives for explicitly ordered COMM tasks.

    Operations use SUM, never implicit AVG. Callers own normalization and the
    choice of replica groups.
    NCCL operations may enqueue without host completion; consumers depend on
    the enclosing task completion. All tensors must be contiguous.
    """

    def __init__(self, groups: ProcessGroups) -> None:
        self.groups = groups
        self._coalescing_configuration: CoalescingCapability | None = None
        self._batch_plans: dict[int, Any] = {}

    def coalescing_capability(self, device: Any) -> CoalescingCapability:
        """Local setup evidence; negotiate support/compatibility across ranks."""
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
                or id(dist.distributed_c10d._coalescing_manager) != capability.signature[3]):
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
            work = dist.barrier(group=handle, async_op=True)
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
            context.track_work(dist.reduce(tensor, dst=owner, op=dist.ReduceOp.SUM, group=handle, async_op=True))
        return tensor

    def broadcast(self, context: TaskContext, tensor: Any, *, group: str, owner: int) -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if owner not in spec.ranks:
            raise ValueError("Owner is not a member of the broadcast group")
        if spec.size > 1:
            context.track_work(dist.broadcast(tensor, src=owner, group=handle, async_op=True))
        return tensor

    def all_reduce(self, context: TaskContext, tensor: Any, *, group: str = "world", operation: str = "sum") -> Any:
        spec, handle, dist = self._prepare(context, group, tensor)
        if operation not in {"sum", "max"}:
            raise ValueError("Supported reductions are sum and max")
        if spec.size > 1:
            op = dist.ReduceOp.SUM if operation == "sum" else dist.ReduceOp.MAX
            context.track_work(dist.all_reduce(tensor, op=op, group=handle, async_op=True))
        return tensor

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
            context.track_work(dist.all_to_all_single(
                output, input,
                output_split_sizes=list(output_splits) if output_splits is not None else None,
                input_split_sizes=list(input_splits) if input_splits is not None else None,
                group=handle, async_op=True,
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
        operations = []
        for transfer in transfers:
            if transfer.direction not in {"send", "recv"}:
                raise ValueError("P2P direction must be send or recv")
            if transfer.peer not in spec.ranks or transfer.peer == self.groups.rank:
                raise ValueError("P2P peer must be another member of its group")
            operation = dist.isend if transfer.direction == "send" else dist.irecv
            operations.append(dist.P2POp(operation, transfer.tensor, transfer.peer, group=handle))
        for work in dist.batch_isend_irecv(operations):
            context.track_work(work)
        return tensors

"""Shared lowering of owner-sharded optimizer and publication work.

This compiler appends ordinary tasks to an existing training graph. It never
runs a nested executor, initializes a process group, or imports PyTorch while
compiling. The same lowering is used by a local block sequence and by PP stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from ...core.communication import CommunicationCall
from ...runtime.distributed import Communicator
from ...runtime.weights import Residency
from ...runtime.backends.device import device_operations_for
from ...core.graph import Lane, Task, TaskContext, TaskGraph
from ...core.task_values import TaskValue
from ..state.layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketLayout, ParameterRegion
from ..state.optimizer_buckets import CpuOptimizerBucket, cpu_adamw_split, plan_cpu_optimizer_work
from ..state.store import ParameterStore
from ..state.records import logical_shape
from .bindings import require_step_bindings
from .cpu_optimizer import lower_cpu_optimizer_work, lower_cpu_update, respect_publication_order
from .joint import bucket_collective_call
from .owner_transfer import OwnerTransfer, gather_weights, lower_sliced_update, reduce_gradients
from .optimizer_tasks import collective_schedule, collective_token, lower_optimizer_tasks, lower_sliced_muon
from ..state.sliced_optimizer import SlicedOptimizerPlan
from ..optimizers.norms import accepted_coefficient, finite_statistics, merge_statistics, squared_norm_statistics
from ..optimizers import get_optimizer
from ..optimizers.registry import cpu_update_route, independent_optimizer_commit


class RejectedGradientStatistics(FloatingPointError):
    """The acceptance task rejected the completed world statistics."""


class UpdateConfig(Protocol):
    optimizer_window: int
    grad_transfer_window: int
    check_finite: bool
    max_grad_norm: float | None


@dataclass(frozen=True)
class _Settings:
    optimizer_window: int
    grad_transfer_window: int
    check_finite: bool
    max_grad_norm: float | None

    @classmethod
    def snapshot(cls, config: UpdateConfig) -> _Settings:
        window = config.optimizer_window
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError("Optimizer window must be a positive integer")
        if not isinstance(config.check_finite, bool):
            raise ValueError("check_finite must be a bool")
        maximum = config.max_grad_norm
        if maximum is not None and (
            isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or maximum <= 0
        ):
            raise ValueError("Gradient norm bound must be positive and finite")
        transfer_window = getattr(config, "grad_transfer_window", 2)
        if type(transfer_window) is not int or transfer_window < 1:
            raise ValueError("Gradient transfer window must be a positive integer")
        return cls(window, transfer_window, config.check_finite, maximum)


@dataclass(frozen=True)
class UpdateGraphPlan:
    commits: tuple[str, ...]
    cleanup: tuple[str, ...]
    manifest: tuple[CommunicationCall, ...]
    reduction_ids: Mapping[str, str]
    publication_ids: Mapping[str, str]
    statistics_id: str | None
    acceptance_id: str | None
    # Each local optimizer-owner parameter maps to one local statistics task.
    # Parameters sharing a final contribution and bucket share that task.
    local_statistics_ids: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    # Actual subgroup reductions, before any owner-copy synchronization. CPU
    # hierarchy resource binding applies to these tasks, not owner_sync tasks.
    subgroup_reduction_ids: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    collective_inputs: Mapping[str, Callable[[TaskContext], Any]] = field(default_factory=lambda: MappingProxyType({}), repr=False)


def _task_ids(values: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of task ids")
    result = tuple(values)
    if any(not isinstance(value, str) or not value for value in result):
        raise ValueError(f"{label} must contain nonempty task ids")
    return tuple(dict.fromkeys(result))


def describe_local_buckets(
    store: Any, keys: Sequence[str], parameter_groups: Mapping[str, str],
) -> tuple[BucketLayout, ...]:
    """Use planned storage buckets, or describe legacy singleton registrations.

    The fallback only reads tensor metadata, so compile-only adapters need not
    construct a numerical store. Legacy keys remain their bucket identifiers.
    """
    registered = getattr(store, "buckets", None)
    if registered:
        plan = getattr(store, "layout_plan", None)
        order = plan.bucket_ids if plan is not None else tuple(keys)
        buckets = tuple(registered[key] for key in order if key in registered)
        if {key for bucket in buckets for key in bucket.keys} != set(keys):
            raise ValueError("Update keys must cover complete local storage buckets")
        return buckets
    result = []
    for key in keys:
        entry = store.entries[key]
        shape = logical_shape(entry)
        size = math.prod(shape)
        result.append(BucketLayout(
            key, (key,), parameter_groups.get(key, "world"), 0,
            entry.spec.owner_rank, entry.spec.dtype, entry.spec.residency.value, size,
            (ParameterRegion(key, 0, size, shape),),
            gradient_residency=getattr(entry.spec, "gradient_residency", "device"),
            master_weight_residency=getattr(entry.spec, "master_weight_residency", "cpu"),
            optimizer_state_residency=getattr(entry.spec, "optimizer_state_residency", "cpu"),
            grad_storage_dtype=getattr(entry.spec, "grad_storage_dtype", "float32"),
            gradient_reduction_device=getattr(entry.spec, "gradient_reduction_device", None),
        ))
    return tuple(result)


class UpdateGraphBuilder:
    """Compile reduction, offloaded updates and replica publication together.

    ``last_backward`` names the *last contribution* for each local parameter,
    including every repeated/shared use. ``reader_releases`` must cover all
    leases for the old version. Commit dependencies may add a PP version fence
    without unnecessarily delaying optimizer-state prefetch or speculative GPU
    work. Reduction dependencies can add a shared prerequisite when required.

    A caller integrating P2P and collectives supplies globally agreed order IDs
    under ``reduce/{bucket_id}``, ``owner_sync/{bucket_id}`` (hybrid owners only),
    ``statistics`` and ``publish/{bucket_id}``. Otherwise the default ordering is
    each bucket's subgroup reduction followed by its owner synchronization,
    then statistics and publications. The declared global bucket order is
    preserved; rank-local completion timing never selects collective order.
    Only local keys (and statistics when enabled) need custom entries. Keys are
    processed in the supplied order to bound optimizer/publication windows;
    custom communication order must be compatible with those slot lifetimes.

    This compiler uses SUM and counts each parameter's canonical owner once in
    the global norm. Every optimizer owner contributes its finite flag.
    Loss normalization and choosing actual replica groups remain caller duties.
    Local statistics are partitioned by final block contribution and reduction
    bucket, so each partition can run as soon as its own reduction completes.
    GPU statistics use the optimizer lane independently of backward compute.
    CPU-resident optimizer states enter their bounded GPU update pipeline only
    after the local forward/backward phase and its temporary readers retire.
    """

    def __init__(
        self, store: ParameterStore, keys: Sequence[str], parameter_order: Sequence[str],
        config: UpdateConfig, communicator: Communicator | None,
        parameter_groups: Mapping[str, str], version: int, *, prefix: str = "step0",
        communication_orders: Mapping[str, int] | None = None, dynamic_step: bool = False,
        update_parameters: bool = True,
        cpu_optimizer_work: tuple[CpuOptimizerBucket, ...] | None = None,
        owner_transfers: tuple[OwnerTransfer, ...] = (),
        sliced_optimizer_plan: SlicedOptimizerPlan | None = None,
    ) -> None:
        self.store = store
        if isinstance(keys, (str, bytes)) or isinstance(parameter_order, (str, bytes)):
            raise ValueError("Parameter orders must be sequences of keys")
        self.keys = tuple(keys)
        self.parameter_order = tuple(parameter_order)
        if any(not isinstance(key, str) or not key for key in (*self.keys, *self.parameter_order)):
            raise ValueError("Parameter keys must be nonempty strings")
        if len(set(self.keys)) != len(self.keys) or len(set(self.parameter_order)) != len(self.parameter_order):
            raise ValueError("Parameter orders must contain unique keys")
        if set(self.keys) - set(self.parameter_order) or set(self.keys) - set(store.entries):
            raise ValueError("Every local key must exist in the store and global parameter order")
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError("Version must be a nonnegative integer")
        if not isinstance(prefix, str) or not prefix or prefix.endswith("/"):
            raise ValueError("Task prefix must be nonempty and must not end with '/'")
        if not isinstance(dynamic_step, bool):
            raise TypeError("dynamic_step must be a bool")
        if not isinstance(update_parameters, bool):
            raise TypeError("update_parameters must be a bool")
        self.update_parameters = update_parameters
        self.cpu_optimizer_work = cpu_optimizer_work
        installed = getattr(store, "_cpu_optimizer_work", None)
        if cpu_optimizer_work is None and installed is not None:
            # A directly constructed graph may select a subset of singleton
            # registrations. Its scratch must still fit the installed slots.
            active = frozenset(self.keys)
            self.cpu_optimizer_work = tuple(
                work if active.issuperset(work.keys) else work.subset(active, id=work.id)
                for work in installed if not active.isdisjoint(work.keys))
        self.settings = _Settings.snapshot(config)
        self.communicator = communicator
        self.parameter_groups = MappingProxyType(dict(parameter_groups))
        self.version = version
        self.dynamic_step = dynamic_step
        self.prefix = prefix
        self.buckets = describe_local_buckets(store, self.keys, self.parameter_groups)
        members = tuple(key for bucket in self.buckets for key in bucket.keys)
        if len(set(members)) != len(members) or set(members) != set(self.keys):
            raise ValueError("Each parameter must occur in exactly one local bucket")
        layout = getattr(store, "layout_plan", None)
        planned_tasks = getattr(layout, "optimizer_plan", None)
        self.optimizer_plan = planned_tasks if update_parameters else None
        self.sliced_optimizer_plan = sliced_optimizer_plan
        self.managed_keys = frozenset(() if planned_tasks is None else planned_tasks.tasks_by_key)
        if self.optimizer_plan is not None and self.optimizer_plan.groups and communicator is None:
            raise ValueError("Distributed optimizer tasks require a communicator")
        task_schedule = collective_schedule(sliced_optimizer_plan or self.optimizer_plan,
                                            self.settings.optimizer_window)
        self.host_statistics = any((getattr(bucket, "gradient_reduction_device", None)
                                    or bucket.gradient_residency) == "cpu"
                                   for bucket in (layout.buckets if layout is not None else self.buckets))
        self.bucket_order = layout.bucket_ids if layout is not None else self.parameter_order
        index = {key: position for position, key in enumerate(self.bucket_order)}
        self.local_owners = MappingProxyType({bucket.id: bucket.owner_for(store.rank)
                                              for bucket in self.buckets})
        self.update_groups = MappingProxyType({
            bucket.id: (bucket.optimizer_group_for(store.rank).name
                        if bucket.optimizer_group_for(store.rank) is not None else bucket.group)
            for bucket in self.buckets
        })
        self.owner_groups = MappingProxyType({
            bucket.id: bucket.owner_group for bucket in self.buckets
            if bucket.owner_group is not None and bucket.owner_group.size > 1
        })
        self.owner_transfers = tuple(item for item in owner_transfers if store.rank in item.ranks)
        self.sliced = getattr(store, "sliced_plan", None)
        self.sharded = self.sliced is not None and self.sliced.weight_partition == "sharded"
        planned = () if self.sliced is None else self.sliced.for_rank(store.rank)
        local = tuple(item.sliced for item in self.owner_transfers if item.sliced is not None)
        if len(planned) != len(local) or any(a is not b for a, b in zip(planned, local)):
            raise ValueError("Sliced optimizer storage requires its matching owner transfers")
        if bool(self.sliced and self.sliced.muon_keys) != (sliced_optimizer_plan is not None):
            raise ValueError("Sliced Muon requires its matching unit plan")
        if owner_transfers and (communication_orders is None or communicator is None or not update_parameters):
            raise ValueError("Owner transfers require a joint communication plan and an active optimizer")
        transfers = () if self.sharded else (self.owner_transfers or self.buckets)
        required = [token for transfer in transfers
                    for token in (f"reduce/{transfer.id}", f"publish/{transfer.id}")]
        required.extend(f"owner_sync/{bucket.id}" for bucket in self.buckets
                        if bucket.id in self.owner_groups and self.local_owners[bucket.id] == store.rank)
        if self.settings.check_finite or self.settings.max_grad_norm is not None:
            required.append("statistics")
        required.extend(collective_token(group, phase) for group, phase in task_schedule
                        if store.rank in group.group.ranks)
        if communication_orders is None:
            # Keep a ready bucket's owner synchronization ahead of later
            # reductions. Use the global layout even on ranks with no local
            # owner sync, so reserved ordinals remain world-consistent.
            has_owner_sync = any(getattr(bucket, "owner_group", None) is not None and bucket.owner_group.size > 1
                                 for bucket in (layout.buckets if layout is not None else self.buckets))
            stride = 2 if has_owner_sync else 1
            statistics_order = len(index) * stride
            orders = {
                **{f"reduce/{bucket.id}": stride * index[bucket.id] for bucket in self.buckets},
                **{f"owner_sync/{bucket.id}": stride * index[bucket.id] + 1
                   for bucket in self.buckets if bucket.id in self.owner_groups},
                **{collective_token(group, phase): statistics_order + 1 + position
                   for position, (group, phase) in enumerate(task_schedule)},
                **{f"publish/{bucket.id}": statistics_order + 1 + len(task_schedule) + index[bucket.id]
                   for bucket in self.buckets},
                "statistics": statistics_order,
            }
        else:
            orders = dict(communication_orders)
            if set(required) - orders.keys():
                raise ValueError(f"Missing communication orders: {sorted(set(required) - orders.keys())}")
        values = [orders[token] for token in required]
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
            raise ValueError("Communication orders must be nonnegative integers")
        if len(set(values)) != len(values):
            raise ValueError("Local communication order IDs must be unique")
        self.orders = MappingProxyType(orders)
        local_publications = set()
        for bucket in self.buckets:
            owner = self.local_owners[bucket.id]
            if any(store.entries[key].spec.owner_rank != owner for key in bucket.keys):
                raise ValueError("All bucket members must share their local optimizer owner")
            if communicator is None:
                if owner != store.rank or bucket.id in self.owner_groups:
                    raise ValueError("Remote owners require a communicator")
                local_publications.add(bucket.id)
            else:
                if any(self.parameter_groups.get(key) != bucket.group for key in bucket.keys):
                    raise ValueError(f"Bucket {bucket.id} members must share its replica group")
                replica_group, _ = communicator.groups.resolve(bucket.group)
                group, _ = communicator.groups.resolve(self.update_groups[bucket.id])
                if not set(group.ranks) <= set(replica_group.ranks):
                    raise ValueError("Optimizer subgroup must belong to the parameter replica group")
                if store.rank not in group.ranks or owner not in group.ranks:
                    raise ValueError(f"Bucket {bucket.id} owner and local rank must belong to its optimizer group")
                if bucket.id in self.owner_groups and owner == store.rank:
                    owner_group, _ = communicator.groups.resolve(self.owner_groups[bucket.id].name)
                    if tuple(owner_group.ranks) != self.owner_groups[bucket.id].ranks:
                        raise ValueError("Optimizer-owner synchronization group differs from the layout")
                if len(group.ranks) == 1:
                    local_publications.add(bucket.id)
        self.local_publications = frozenset(local_publications)

    def _version(self, ctx: TaskContext) -> int:
        return require_step_bindings(ctx).version if self.dynamic_step else self.version

    def build(
        self, graph: TaskGraph, *, begin_id: str, last_backward: Mapping[str, str],
        reader_releases: Mapping[str, Sequence[str]],
        commit_dependencies: Sequence[str] = (), reduction_dependencies: Sequence[str] = (),
        optimizer_dependencies: Sequence[str] = (),
    ) -> UpdateGraphPlan:
        """Append a validated update subgraph; do not mutate ``graph`` on failure.

        ``optimizer_dependencies`` supplies local phase retirement tasks, also
        covering parameterless blocks and their saved activations. The builder
        additionally waits for every final gradient contribution and old reader
        before staging CPU-offloaded optimizer state. This is a local memory
        lifetime boundary, not an added distributed collective.
        """
        commit_dependencies = _task_ids(commit_dependencies, "Commit dependencies")
        reduction_dependencies = _task_ids(reduction_dependencies, "Reduction dependencies")
        optimizer_dependencies = _task_ids(optimizer_dependencies, "Optimizer dependencies")
        releases: dict[str, tuple[str, ...]] = {}
        external = [begin_id, *commit_dependencies, *reduction_dependencies, *optimizer_dependencies]
        for key in self.keys:
            if key not in last_backward or key not in reader_releases:
                raise ValueError(f"Missing last-use metadata for {key}")
            releases[key] = _task_ids(reader_releases[key], f"Readers for {key}")
            external.extend((last_backward[key], *releases[key]))
        external_ids = _task_ids(external, "External dependencies")
        if set(external_ids) - graph.tasks.keys():
            raise ValueError(f"Unknown update dependency tasks: {sorted(set(external_ids) - graph.tasks.keys())}")
        pending = TaskGraph()

        def add(
            name: str, lane: Lane, action: Callable[[TaskContext], Any],
            dependencies: Sequence[str] = (), *, order: int | None = None, priority: int = 0,
            communication_queue: str | None = None, temporary_bytes: int = 0,
        ) -> str:
            task_id = f"{self.prefix}/{name}"
            pending.add(Task(task_id, lane, action, tuple(dict.fromkeys(dependencies)), priority,
                             resources={"communication_temporary_bytes": temporary_bytes} if temporary_bytes else {},
                             communication_order=order, communication_queue=communication_queue))
            return task_id

        manifest: list[CommunicationCall] = []
        reductions: dict[str, str] = {}
        subgroup_reductions: dict[str, str] = {}
        publications: dict[str, str] = {}
        cleanup: list[str] = []
        collective_inputs: dict[str, Callable[[TaskContext], Any]] = {}
        # Reuse pinned D2H slots in declared subgroup reduction order. Waiting
        # for owner_sync or global clipping here could stall a later subgroup.
        staged_buckets = sorted((bucket.id for bucket in self.buckets if bucket.host_gradient_reduction),
                                key=lambda key: self.orders[f"reduce/{key}"])
        previous_copy = dict(zip(staged_buckets[self.settings.grad_transfer_window:], staged_buckets))
        final_orders = {}
        owner_calls = tuple((item, *item.calls(self.orders)) for item in self.owner_transfers if not item.sharded)
        if self.sharded:
            # Each final producer is already an RS accumulating the local
            # interval. Several keys can share the same original bucket.
            reductions.update(last_backward)
        for transfer, rs, _ in owner_calls:
            reduced = add(f"reduce/{transfer.id}", Lane.COMM,
                lambda ctx, item=transfer, call=rs: reduce_gradients(ctx, item, self.store, self.communicator, call),
                (*(last_backward[key] for key in transfer.keys), *reduction_dependencies),
                order=rs.order, priority=10, communication_queue=rs.communication_queue,
                temporary_bytes=transfer.staging_bytes + rs.temporary_bytes)
            manifest.append(rs)
            for bucket in transfer.buckets:
                reductions[bucket.id] = subgroup_reductions[bucket.id] = reduced
        for bucket in self.buckets if not self.owner_transfers else ():
            key = bucket.id
            deps = (*(last_backward[member] for member in bucket.keys), *reduction_dependencies)
            staged = None
            if bucket.host_gradient_reduction:
                if key in previous_copy:
                    deps = (*deps, f"{self.prefix}/reduce/{previous_copy[key]}/host_retire")
                staged = add(f"reduce/{key}/host_copy", Lane.D2H,
                    lambda ctx, key=key: self.store.stage_gradient_reduction(key, ctx), deps, priority=10)
                deps = (staged,)

            def reduce(ctx: TaskContext, bucket: BucketLayout = bucket, staged: str | None = staged) -> Any:
                gradient = ctx.get(staged).tensor if staged is not None else self.store.bucket_gradient(bucket.id)
                if self.communicator is not None:
                    if bucket.gradient_residency == "cpu":
                        return self.communicator.host_reduce(ctx, bucket.cpu_route_for(self.store.rank), gradient)
                    return self.communicator.reduce_to_owner(
                        ctx, gradient, group=self.update_groups[bucket.id], owner=self.local_owners[bucket.id],
                    )
                return gradient

            order = self.orders[f"reduce/{key}"]
            cpu = bucket.effective_gradient_reduction_device == "cpu"
            owner = self.local_owners[key]
            queue = None
            if self.communicator is not None:
                call = bucket_collective_call(bucket, "reduce", self.store.rank, order)
                manifest.append(call)
                queue = call.communication_queue
            reductions[key] = add(f"reduce/{key}", Lane.CPU_COMM if cpu else Lane.COMM, reduce,
                                  deps, order=order, priority=10, communication_queue=queue)
            subgroup_reductions[key] = reductions[key]
            if staged is not None:
                reductions[key] = add(f"reduce/{key}/host_retire", Lane.CPU,
                    lambda ctx, key=key, src=staged: self.store.finish_gradient_reduction(key, ctx.get(src), ctx),
                    (reductions[key], staged), priority=20)
            if not cpu and self.communicator is not None:
                collective_inputs[reductions[key]] = lambda ctx, key=key: self.store.bucket_gradient(key)
            if key in self.owner_groups and owner == self.store.rank:
                order = self.orders[f"owner_sync/{key}"]
                call = bucket_collective_call(bucket, "all_reduce_sum", self.store.rank, order)
                manifest.append(call)

                def synchronize_owners(ctx: TaskContext, bucket: BucketLayout = bucket,
                                       group: str = call.group, cpu: bool = cpu) -> Any:
                    gradient = (self.store.owner_reduced_bucket(bucket.id) if bucket.host_gradient_reduction
                                else self.store.bucket_gradient(bucket.id))
                    operation = self.communicator.cpu_all_reduce if cpu else self.communicator.all_reduce
                    return operation(ctx, gradient, group=group, operation="sum")

                reductions[key] = add(f"owner_sync/{key}", Lane.CPU_COMM if cpu else Lane.COMM,
                    synchronize_owners, (reductions[key],), order=order, priority=10,
                    communication_queue=call.communication_queue)
                if not cpu:
                    collective_inputs[reductions[key]] = lambda ctx, key=key: self.store.bucket_gradient(key)
            final_orders[key] = order

        norm_id: str | None = None
        acceptance_id: str | None = None
        local_statistics_ids: dict[str, str] = {}
        if self.settings.check_finite or self.settings.max_grad_norm is not None:
            copy_to_host = device_operations_for(self.store).copy_to_host

            def copy_statistics(ctx: TaskContext, source: str) -> Any:
                import torch

                return copy_to_host(ctx.get(source), ctx, dtype=torch.float32)

            clipping = self.settings.max_grad_norm is not None
            calculation = squared_norm_statistics if clipping else finite_statistics

            def statistics_for_copy(gradients, device, canonical):
                if not clipping or canonical:
                    return calculation(gradients, device=device)
                import torch

                # Replicated optimizer owners must not multiply the squared norm.
                result = torch.zeros(2, dtype=torch.float32, device=device)
                result[1:].copy_(finite_statistics(gradients, device=device))
                return result

            operation, size = ("sum", 2) if clipping else ("max", 1)
            partials: dict[str, list[str]] = {"cpu": [], "device": []}
            # Each chunk can scan its valid intersections as soon as its RS
            # completes, independently of other chunks on this physical rank.
            for index, part in enumerate(self.sliced.for_rank(self.store.rank) if self.sliced else ()):
                sliced_keys = tuple(region.key for region in part.slices(self.store.rank))
                source = part.buckets[0].keys[0] if self.sharded else part.buckets[0].id
                canonical = part.hybrid is None or part.hybrid.canonical(self.store.rank) == self.store.rank
                partial = add(f"gradient_statistics/part{index}", Lane.AUX_COMPUTE,
                    lambda ctx, members=sliced_keys, canonical=canonical: statistics_for_copy(
                        (self.store.optimizer_gradient(key) for key in members), self.store.device, canonical),
                    (reductions[source],), priority=10)
                partials["device"].append(partial)
                local_statistics_ids.update(dict.fromkeys(sliced_keys, partial))
            for bucket in self.buckets if self.sliced is None else ():
                if self.local_owners[bucket.id] != self.store.rank:
                    continue
                # The lowerer records the FINAL contribution, including all
                # shared uses and microbatches. A CPU key points at its final
                # accumulation task, while a device key points at backward.
                # Intersect with the bucket: a collective cannot finish only
                # part of a packed bucket, even if its block is ready sooner.
                by_ready: dict[str, list[str]] = {}
                for key in bucket.keys:
                    by_ready.setdefault(last_backward[key], []).append(key)
                cpu = bucket.effective_gradient_reduction_device == "cpu"
                device = "cpu" if cpu else self.store.device
                for keys in by_ready.values():
                    entries = tuple(self.store.entries[key] for key in keys)

                    def statistics(ctx: TaskContext, entries=entries, device=device,
                                   canonical: bool = bucket.owner_rank == self.store.rank,
                                   host_keys: tuple[str, ...] = tuple(keys) if bucket.host_gradient_reduction else ()) -> Any:
                        gradients = ((self.store.optimizer_gradient(key) for key in host_keys) if host_keys
                                     else (entry.gradient for entry in entries))
                        return statistics_for_copy(gradients, device, canonical)

                    partial = add(f"gradient_statistics/part{sum(map(len, partials.values()))}",
                        Lane.CPU if cpu else Lane.AUX_COMPUTE,
                        statistics,
                        (reductions[bucket.id],), priority=10)
                    partials["cpu" if cpu else "device"].append(partial)
                    local_statistics_ids.update((key, partial) for key in keys)

            def aggregate(name: str, sources: Sequence[str], *, cpu: bool) -> str:
                sources = tuple(sources)
                device = "cpu" if cpu else self.store.device
                return add(name, Lane.CPU if cpu else Lane.AUX_COMPUTE,
                    lambda ctx: merge_statistics((ctx.get(source) for source in sources),
                                                 device=device, clipping=clipping),
                    sources or (begin_id,))

            # Each partial owns its small summary; no concurrent scans write
            # the same accumulator. Fixed-order scalar merges avoid tying an
            # early block's scan to unrelated later backward/reduction tasks.
            stats = (aggregate("gradient_statistics", partials["device"], cpu=False)
                     if not self.host_statistics or partials["device"] else None)
            if self.host_statistics:
                cpu_stats = aggregate("cpu_gradient_statistics", partials["cpu"], cpu=True)
                if stats is not None:
                    device_stats = add("device_statistics_host", Lane.D2H,
                        lambda ctx, source=stats: copy_statistics(ctx, source), (stats,))
                    stats = aggregate("merge_gradient_statistics", (cpu_stats, device_stats), cpu=True)
                else:
                    stats = cpu_stats

            def reduce_statistics(ctx: TaskContext) -> Any:
                value = ctx.get(stats)
                if self.communicator is None:
                    return value
                reduction = (self.communicator.cpu_all_reduce if self.host_statistics
                             else self.communicator.all_reduce)
                return reduction(ctx, value, operation=operation)

            # All ranks choose the collective domain from the global layout,
            # even ranks with no local CPU gradient or no owned parameters.
            # Retain the reduction fence before entering this world collective.
            norm_id = add("global_statistics", Lane.CPU_COMM if self.host_statistics else Lane.COMM,
                          reduce_statistics, (stats, *reductions.values()), order=self.orders["statistics"])
            if self.communicator is not None:
                manifest.append(CommunicationCall(self.orders["statistics"], "world", f"all_reduce_{operation}",
                    (size,), "float32", domain="cpu" if self.host_statistics else "device"))

            host_stats = norm_id if self.host_statistics else add("statistics_host", Lane.D2H,
                lambda ctx, source=norm_id: copy_statistics(ctx, source), (norm_id,))

            def accept(ctx: TaskContext) -> float:
                summary = ctx.get(host_stats)
                squared_norm, bad = summary.tolist() if clipping else (0.0, summary.item())
                try:
                    return accepted_coefficient(bad, maximum=self.settings.max_grad_norm, squared_norm=squared_norm)
                except FloatingPointError as error:
                    raise RejectedGradientStatistics(str(error)) from error

            acceptance_id = add("accept_gradients", Lane.CPU, accept, (host_stats,))

        optimizer_phase: str | None = None
        if self.sliced is None and self.update_parameters and any(
                self.local_owners[bucket.id] == self.store.rank and bucket.optimizer_state_residency == "cpu"
                for bucket in self.buckets):
            optimizer_phase = add("optimizer_phase_ready", Lane.CPU, TaskValue(),
                (begin_id, *optimizer_dependencies, *(last_backward[key] for key in self.keys),
                 *(task for readers in releases.values() for task in readers), *commit_dependencies))

        commits: list[str] = []
        task_applied = {}
        if self.optimizer_plan is not None:
            task_applied, task_cleanup, task_calls = lower_optimizer_tasks(
                self.optimizer_plan, store=self.store, communicator=self.communicator,
                add=add, orders=self.orders, window=self.settings.optimizer_window,
                begin_id=begin_id, reductions=reductions, acceptance_id=acceptance_id,
                reader_releases=releases, commit_dependencies=commit_dependencies,
                optimizer_dependencies=optimizer_dependencies, version=self._version,
                device_publication_keys=frozenset(key for bucket in self.buckets
                                                 if bucket.device_publication for key in bucket.keys),
            )
            cleanup.extend(task_cleanup)
            manifest.extend(task_calls)
        compiled = getattr(self.store, "_optimizer_compile_options", None) is not None

        def config_for_key(key: str):
            return getattr(self.store.entries[key].spec, "optimizer", None)

        work_applied = {}
        if optimizer_phase is not None:
            work = self.cpu_optimizer_work
            if work is None:
                layout = getattr(self.store, "layout_plan", None)
                work = plan_cpu_optimizer_work(self.buckets, self.store.rank, config_for_key, compiled=compiled,
                    target_bytes=getattr(layout, "optimizer_group_bytes", DEFAULT_OPTIMIZER_GROUP_BYTES))
            elif work:
                # Standalone builders can reuse installed or supplied work without
                # engine admission. A fallback may require different transfer slots.
                route_for = cache(cpu_update_route)
                for group in work:
                    if (compiled or route_for(group.kind) != group.route
                            or any(getattr(config_for_key(r.key), "kind", None) != group.kind for r in group.regions)):
                        raise ValueError(f"CPU optimizer work route changed for {group.id!r}. "
                                         "Rebuild the work plan and transfer slots")
            work = respect_publication_order(work, final_orders,
                [order for token, order in self.orders.items() if token.startswith("publish/")])
            work_applied = lower_cpu_optimizer_work(work, store=self.store, add=add,
                phase=optimizer_phase, reductions=reductions, acceptance_id=acceptance_id,
                reader_releases=releases, commit_dependencies=commit_dependencies,
                window=self.settings.optimizer_window, version=self._version, cleanup=cleanup)

        previous_device_publication: str | None = None
        transfer_sources: dict[str, str] = {}
        local_update = None
        if self.sliced is not None:
            # One optimizer slot covers all local segments. No bucket can
            # wait for an earlier commit because they share this update.
            update = "sliced" if len(self.sliced.transfers) > 1 else self.owner_transfers[0].id
            ready = (begin_id, *reductions.values(), *((acceptance_id,) if acceptance_id is not None else ()),
                     *(task for readers in releases.values() for task in readers), *commit_dependencies)
            if self.sliced_optimizer_plan is not None and self.sliced.muon_keys.intersection(self.keys):
                local_update = lower_sliced_muon(self.sliced_optimizer_plan, store=self.store, add=add,
                    prefix=f"optimizer/{update}", ready=ready, version=self._version, acceptance_id=acceptance_id,
                    communicator=self.communicator, orders=self.orders, window=self.settings.optimizer_window,
                    calls=manifest)
            else:
                local_update = lower_sliced_update(self.store, add=add, prefix=f"optimizer/{update}",
                    ready=ready, version=self._version, acceptance_id=acceptance_id, cleanup=cleanup)
            if self.sharded:
                commits.append(add("optimizer/sharded/commit", Lane.CPU,
                    lambda ctx: self.store.commit_sharded_weights(self._version(ctx) + 1), (local_update,)))
        independent_commit = cache(independent_optimizer_commit)
        for position, bucket in enumerate(() if self.sharded else self.buckets):
            key = bucket.id
            owner = self.local_owners[key]
            bucket_releases = tuple(dict.fromkeys(
                task for member in bucket.keys for task in releases[member]
            ))
            # A shared transfer has just one local update before publication.
            window_deps = (
                (commits[position - self.settings.optimizer_window],)
                if not owner_calls and position >= self.settings.optimizer_window else (begin_id,)
            )
            slot_deps = window_deps
            if (owner == self.store.rank and bucket.optimizer_state_residency == "cpu"
                    and optimizer_phase is not None):
                slot_deps = (*slot_deps, optimizer_phase)
            update_deps: tuple[str, ...] = slot_deps
            component_update = (bucket.master_weight_residency == "device"
                                or bucket.optimizer_state_residency == "device")
            managed = bool(self.managed_keys.intersection(bucket.keys))
            adamw = remaining = None
            if managed and not self.managed_keys.issuperset(bucket.keys):
                raise ValueError("Distributed optimizer parameters require independent buckets")
            if local_update is not None:
                update_deps = (local_update,)
            elif not self.update_parameters:
                # A globally selected no-update phase keeps collective ordering
                # and ordinary publication, but never enters optimizer math.
                if owner == self.store.rank:
                    prepared = add(f"publish/{key}/prepare_unchanged", Lane.CPU,
                        lambda ctx, key=key: self.store.prepare_unchanged_bucket_publication(
                            key, self._version(ctx) + 1),
                        (*slot_deps, reductions[key], *bucket_releases, *commit_dependencies,
                         *optimizer_dependencies, *((acceptance_id,) if acceptance_id is not None else ())))
                    update_deps = (prepared,)
                elif acceptance_id is not None:
                    update_deps = (*slot_deps, acceptance_id)
            elif managed:
                if owner == self.store.rank:
                    update_deps = (*slot_deps, *(task_applied[member] for member in bucket.keys))
                elif acceptance_id is not None:
                    update_deps = (*slot_deps, acceptance_id)
            elif key in work_applied:
                update_deps = (*slot_deps, *work_applied[key])
            elif component_update:
                if owner == self.store.rank:
                    def stage_component(ctx: TaskContext, key: str = key) -> Any:
                        coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
                        return self.store.stage_component_update(key, coefficient)

                    staged = add(f"optimizer/{key}/component_stage", Lane.CPU, stage_component,
                        (*slot_deps, reductions[key],
                         *((acceptance_id,) if acceptance_id is not None else ())))
                    loaded = add(f"optimizer/{key}/component_load", Lane.H2D,
                        lambda ctx, src=staged: self.store.load_component_update(ctx.get(src), ctx), (staged,))
                    computed = add(f"optimizer/{key}/component_compute", Lane.AUX_COMPUTE,
                        lambda ctx, src=loaded: self.store.compute_component_update(ctx.get(src), ctx), (loaded,))
                    committed = add(f"optimizer/{key}/component_device_commit", Lane.AUX_COMPUTE,
                        lambda ctx, src=computed: self.store.commit_component_device(ctx.get(src), ctx),
                        (computed, *bucket_releases, *commit_dependencies))
                    copied = committed
                    if not bucket.device_publication or bucket.optimizer_state_residency == "cpu":
                        copied = add(f"optimizer/{key}/component_copy", Lane.D2H,
                            lambda ctx, src=committed: self.store.copy_component_update(ctx.get(src), ctx), (committed,))
                    applied = add(f"optimizer/{key}/component_apply", Lane.CPU,
                        lambda ctx, src=copied: self.store.apply_component_update(ctx.get(src), ctx=ctx), (copied,))
                    update_deps = (applied,)
                elif acceptance_id is not None:
                    update_deps = (*slot_deps, acceptance_id)
            elif owner == self.store.rank:
                adamw, remaining = cpu_adamw_split(bucket, config_for_key, compiled=compiled)
            elif acceptance_id is not None:
                update_deps = (*slot_deps, acceptance_id)
            if remaining is not None and bucket.effective_gradient_reduction_device == "cpu":
                prepare_deps = (*slot_deps, reductions[key],
                                *((acceptance_id,) if acceptance_id is not None else ()))

                has_transform = any(get_optimizer(entry.spec.optimizer).plan(
                    tuple(entry.backing.shape), entry.spec.optimizer).has_cpu_transform
                    for entry in (self.store.entries[member] for member in remaining.keys))
                applied = lower_cpu_update(remaining, store=self.store, add=add, prefix=f"optimizer/{key}",
                    has_transform=has_transform, ready=prepare_deps, commit=(*bucket_releases, *commit_dependencies),
                    acceptance_id=acceptance_id, cleanup=cleanup)
                update_deps = (applied,)
            elif remaining is not None:
                staged = add(f"optimizer/{key}/stage", Lane.CPU,
                             lambda ctx, view=remaining: self.store.stage_optimizer_bucket(view, ctx=ctx), slot_deps)
                loaded = add(f"optimizer/{key}/load", Lane.H2D,
                             lambda ctx, source=staged: self.store.load_optimizer_bucket(ctx.get(source), ctx), (staged,))
                input_release = add(f"optimizer/{key}/input_release", Lane.CPU,
                                    lambda ctx, source=staged: ctx.get(source).release(),
                                    (loaded, staged), priority=20)
                cleanup.append(input_release)
                gpu_deps = [loaded, reductions[key]]
                if self.settings.max_grad_norm is not None and acceptance_id is not None:
                    gpu_deps.append(acceptance_id)

                def compute(ctx: TaskContext, view: BucketLayout = remaining, source: str = loaded) -> Any:
                    coefficient = 1.0
                    if self.settings.max_grad_norm is not None:
                        coefficient = ctx.get(acceptance_id)
                    return self.store.compute_bucket_update(view, ctx.get(source), ctx,
                                                            coefficient=coefficient)

                computed = add(f"optimizer/{key}/compute", Lane.AUX_COMPUTE, compute, gpu_deps)
                copied = add(f"optimizer/{key}/copy", Lane.D2H,
                             lambda ctx, source=computed: self.store.copy_bucket_update_to_cpu(ctx.get(source), ctx),
                             (computed, input_release))
                device_release = add(f"optimizer/{key}/device_release", Lane.CPU,
                    lambda ctx, update=computed, state=loaded: self.store.release_bucket_update(
                        ctx.get(update), ctx.get(state)), (computed, loaded, copied), priority=20)
                cleanup.append(device_release)
                apply_deps = [copied, device_release, *bucket_releases, *commit_dependencies]
                if acceptance_id is not None:
                    apply_deps.append(acceptance_id)
                applied = add(f"optimizer/{key}/apply", Lane.CPU,
                              lambda ctx, source=copied, view=remaining: self.store.apply_bucket_update(
                                  ctx.get(source), ctx=ctx, bucket=view), apply_deps)
                update_deps = (applied,)

            if adamw is not None:
                accepted = (acceptance_id,) if acceptance_id is not None else ()
                ready = (*update_deps, reductions[key], *accepted)
                gradient_copy = None
                sibling_commits = ()
                if bucket.effective_gradient_reduction_device == "device":
                    # The owner can snapshot a reduced gradient while the CPU
                    # coefficient or a disjoint update is pending. Keep opaque
                    # callbacks ahead of both the snapshot and the commit.
                    storage_check = getattr(self.store, "optimizer_branches_disjoint", None)
                    independent = remaining is None or (storage_check is not None
                        and all(independent_commit(getattr(config_for_key(member), "kind", ""))
                                for member in remaining.keys) and storage_check(bucket))
                    copy_deps = (*window_deps, reductions[key]) if independent else ready
                    gradient_copy = add(f"optimizer/{key}/gradient_to_cpu", Lane.D2H,
                        lambda ctx, view=adamw: self.store.copy_cpu_adamw_gradients(view, ctx), copy_deps)
                    ready = (gradient_copy, *slot_deps, *accepted)
                    if independent and remaining is not None:
                        sibling_commits = update_deps

                def apply_adamw(ctx: TaskContext, view: BucketLayout = adamw,
                                source: str | None = gradient_copy) -> Any:
                    coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
                    return self.store.apply_cpu_adamw(view, self._version(ctx), coefficient, ctx,
                        gradients=ctx.get(source) if source is not None else None)

                applied = add(f"optimizer/{key}/adamw_apply", Lane.CPU, apply_adamw,
                    (*ready, *bucket_releases, *commit_dependencies))
                update_deps = (*sibling_commits, applied)

            if bucket.gradient_residency == "cpu":
                def publish_cpu(ctx: TaskContext, key: str = key,
                                route: str = bucket.cpu_route_for(self.store.rank)) -> Any:
                    tensor = self.store.bucket_backing(key)
                    prepare = lambda: self.store.prepare_cpu_publication(key, self._version(ctx) + 1)
                    if self.communicator is None:
                        prepare()
                    else:
                        self.communicator.host_broadcast(ctx, route, tensor, prepare=prepare)
                    return tensor

                order = self.orders[f"publish/{key}"]
                published = add(f"publish/{key}/cpu_broadcast", Lane.CPU_COMM, publish_cpu,
                    (*update_deps, reductions[key], *bucket_releases, *commit_dependencies), order=order)
                publications[key] = published
                if self.communicator is not None:
                    manifest.append(bucket_collective_call(bucket, "broadcast", self.store.rank, order))
                if bucket.residency == Residency.RESIDENT.value:
                    staged = add(f"publish/{key}/cpu_stage", Lane.CPU,
                        lambda ctx, key=key: self.store.stage_cpu_publication(key, self._version(ctx) + 1), (published,))
                    loaded = add(f"publish/{key}/cpu_load", Lane.H2D,
                        lambda ctx, src=staged: self.store.load_cpu_publication(ctx.get(src), ctx), (staged,))
                    retired = add(f"publish/{key}/cpu_release", Lane.CPU,
                        lambda ctx, src=staged: ctx.get(src).release(), (staged, loaded), priority=20)
                    cleanup.append(retired)
                    publication_deps = (loaded, retired)
                else:
                    publication_deps = (published,)
                commits.append(add(f"publish/{key}/commit", Lane.CPU,
                    lambda ctx, key=key: self.store.commit_cpu_publication(key, self._version(ctx) + 1), publication_deps))
                continue

            # A sliced apply already joins all reader releases once. Avoid
            # repeating that full dependency set on every prepared bucket.
            publication_deps = update_deps if local_update is not None else (
                *update_deps, *bucket_releases, *commit_dependencies,
                *((reductions[key],) if bucket.host_gradient_reduction else ()))
            if key in self.local_publications and bucket.residency == Residency.STREAMED.value:
                committed = add(f"publish/{key}/commit", Lane.CPU,
                                lambda ctx, key=key: self.store.commit_local_bucket_publication(key, self._version(ctx) + 1),
                                publication_deps)
                publications[key] = committed
                commits.append(committed)
                continue

            if self.sliced is not None or bucket.device_publication:
                loaded_pub = add(f"publish/{key}/device", Lane.AUX_COMPUTE,
                    lambda ctx, key=key: self.store.prepare_device_bucket_publication(key, self._version(ctx) + 1, ctx),
                    publication_deps)
                if owner_calls:
                    transfer_sources[key] = loaded_pub
                    continue
                publication_ready = (loaded_pub,)
            else:
                staged_pub = add(f"publish/{key}/stage", Lane.CPU,
                                 lambda ctx, key=key: self.store.publication_stage_bucket(key, self._version(ctx) + 1),
                                 publication_deps)
                loaded_pub = add(f"publish/{key}/load", Lane.H2D,
                                 lambda ctx, source=staged_pub: self.store.load_publication_bucket(ctx.get(source), ctx),
                                 (staged_pub,))
                pub_release = add(f"publish/{key}/input_release", Lane.CPU,
                                  lambda ctx, source=staged_pub: ctx.get(source).release(),
                                  (staged_pub, loaded_pub), priority=20)
                cleanup.append(pub_release)
                publication_ready = (loaded_pub, pub_release)

            if key in self.local_publications:
                committed = add(f"publish/{key}/commit", Lane.CPU,
                                lambda ctx, key=key, source=loaded_pub, direct=bucket.device_publication:
                                    (self.store.commit_device_bucket_publication if direct
                                     else self.store.commit_local_bucket_publication)(
                                        key, self._version(ctx) + 1, ctx.get(source)),
                                publication_ready)
                publications[key] = committed
                commits.append(committed)
                continue

            def publish(ctx: TaskContext, bucket: BucketLayout = bucket, source: str = loaded_pub) -> Any:
                tensor = ctx.get(source)
                if self.communicator is not None:
                    self.communicator.broadcast(ctx, tensor, group=self.update_groups[bucket.id],
                                                owner=self.local_owners[bucket.id])
                return tensor

            order = self.orders[f"publish/{key}"]
            call = bucket_collective_call(bucket, "broadcast", self.store.rank, order)
            publication_order = (() if previous_device_publication is None
                                 else (previous_device_publication,))
            published = add(f"publish/{key}/broadcast", Lane.COMM, publish,
                            (loaded_pub, *publication_order), order=order,
                            communication_queue=call.communication_queue)
            publications[key] = published
            if self.communicator is not None:
                collective_inputs[published] = lambda ctx, source=loaded_pub: ctx.get(source)
            # The global planner's publication order and the optimizer window
            # use the same bucket order. Keep its completion chain explicit
            # when different replica groups now use independent queues. A
            # value-free token avoids retaining A's weight payload until B.
            previous_device_publication = add(f"publish/{key}/communication_complete", Lane.CPU,
                TaskValue(), (published,), priority=20)
            cleanup.append(previous_device_publication)
            if self.communicator is not None:
                manifest.append(call)
            if bucket.device_publication:
                commits.append(add(f"publish/{key}/commit", Lane.CPU,
                    lambda ctx, key=key, source=published: self.store.commit_device_bucket_publication(
                        key, self._version(ctx) + 1, ctx.get(source)), (published,)))
                continue
            if owner == self.store.rank:
                commits.append(add(f"publish/{key}/commit", Lane.CPU,
                    lambda ctx, key=key, source=published: self.store.commit_owner_bucket_publication(
                        key, self._version(ctx) + 1, ctx.get(source)), (published, pub_release)))
                continue
            copied_pub = add(f"publish/{key}/copy", Lane.D2H,
                            lambda ctx, key=key, source=published: self.store.copy_bucket_publication_to_cpu(
                                key, self._version(ctx) + 1, ctx.get(source), ctx),
                            (published, pub_release))
            commits.append(add(f"publish/{key}/commit", Lane.CPU,
                               lambda ctx, source=copied_pub: self.store.commit_bucket_publication(ctx.get(source)),
                               (copied_pub,)))

        for transfer, _, ag in owner_calls:
            sources = tuple(transfer_sources[bucket.id] for bucket in transfer.buckets)
            published = add(f"publish/{transfer.id}", Lane.COMM,
                lambda ctx, item=transfer, call=ag, prepared=sources:
                    gather_weights(ctx, item, self.store.rank, self.communicator, call, prepared, local_update),
                sources if local_update is None else (*sources, local_update),
                order=ag.order, communication_queue=ag.communication_queue,
                temporary_bytes=transfer.staging_bytes)
            manifest.append(ag)
            for bucket in transfer.buckets:
                publications[bucket.id] = published
        for key, source in transfer_sources.items():
            commits.append(add(f"publish/{key}/commit", Lane.CPU,
                lambda ctx, key=key, source=source: self.store.commit_device_bucket_publication(
                    key, self._version(ctx) + 1, ctx.get(source)), (publications[key], source)))

        combined = graph.copy()
        for task in pending.tasks.values():
            combined.add(task)
        combined.validate()
        for task in pending.tasks.values():
            graph.add(task)
        return UpdateGraphPlan(
            tuple(commits), tuple(cleanup), tuple(sorted(manifest, key=lambda call: call.order)),
            MappingProxyType(reductions), MappingProxyType(publications), norm_id, acceptance_id,
            MappingProxyType(local_statistics_ids), MappingProxyType(subgroup_reductions),
            MappingProxyType(collective_inputs),
        )

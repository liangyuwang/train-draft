"""Shared lowering of owner-sharded optimizer and publication work.

This compiler appends ordinary tasks to an existing training graph. It never
runs a nested executor, initializes a process group, or imports PyTorch while
compiling. The same lowering is used by a local block sequence and by PP stages.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Protocol, Sequence

from ...core.communication import CommunicationCall
from ...runtime.distributed import Communicator
from ...runtime.weights import Residency
from ...runtime.backends.device import device_operations_for
from ...core.graph import Lane, Task, TaskContext, TaskGraph
from ...core.task_values import TaskValue
from ..state.layout import BucketLayout, ParameterRegion
from ..state.store import ParameterStore
from .bindings import require_step_bindings
from .optimizer_tasks import collective_schedule, collective_token, lower_optimizer_tasks
from ..optimizers.norms import accepted_coefficient, finite_statistics, merge_statistics, squared_norm_statistics
from ..optimizers import get_optimizer


class UpdateConfig(Protocol):
    optimizer_window: int
    check_finite: bool
    max_grad_norm: float | None


@dataclass(frozen=True)
class _Settings:
    optimizer_window: int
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
        return cls(window, config.check_finite, maximum)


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
        shape = tuple(entry.backing.shape)
        size = math.prod(shape)
        result.append(BucketLayout(
            key, (key,), parameter_groups.get(key, "world"), 0,
            entry.spec.owner_rank, entry.spec.dtype, entry.spec.residency.value, size,
            (ParameterRegion(key, 0, size, shape),),
            gradient_residency=getattr(entry.spec, "gradient_residency", "device"),
            master_weight_residency=getattr(entry.spec, "master_weight_residency", "cpu"),
            optimizer_state_residency=getattr(entry.spec, "optimizer_state_residency", "cpu"),
            grad_storage_dtype=getattr(entry.spec, "grad_storage_dtype", "float32"),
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
    ) -> None:
        self.store = store
        # A subclass can override staging, release or publication callbacks.
        # Only an explicit declaration on its own class preserves these joins.
        store_type = type(store)
        self.merge_optimizer_tasks = (type(store_type) is type
                                      and vars(store_type).get("supports_optimizer_task_merging") is True)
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
        self.managed_keys = frozenset(() if planned_tasks is None else planned_tasks.tasks_by_key)
        if self.optimizer_plan is not None and self.optimizer_plan.groups and communicator is None:
            raise ValueError("Distributed optimizer tasks require a communicator")
        task_schedule = collective_schedule(self.optimizer_plan, self.settings.optimizer_window)
        self.host_statistics = any(bucket.gradient_residency == "cpu" for bucket in (
            layout.buckets if layout is not None else self.buckets))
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
        required = [token for bucket in self.buckets
                    for token in (f"reduce/{bucket.id}", f"publish/{bucket.id}")]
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

    def _ready_stages(self, add: Callable, begin: str, phase: str | None) -> dict[str, TaskValue]:
        """Batch CPU staging with identical prerequisites inside the open slot window."""
        if phase is None or not self.merge_optimizer_tasks:
            return {}
        groups: dict[tuple, list[str]] = {}
        # Later buckets each await a different publication commit before
        # obtaining a slot. Joining them would delay an otherwise ready DMA.
        for bucket in self.buckets[:self.settings.optimizer_window]:
            if (self.local_owners[bucket.id] != self.store.rank
                    or bucket.gradient_residency != "device"
                    or bucket.master_weight_residency != "cpu" or bucket.optimizer_state_residency != "cpu"
                    or self.managed_keys.intersection(bucket.keys)):
                continue
            domain = (bucket.stage, bucket.group, self.update_groups[bucket.id], bucket.residency)
            groups.setdefault(domain, []).append(bucket.id)
        sources = {}
        for keys in groups.values():
            if len(keys) > 1:
                source = add(f"optimizer/{keys[0]}/stage_batch", Lane.CPU,
                             lambda ctx, keys=tuple(keys): self.store.stage_optimizer_buckets(keys), (begin, phase))
                sources.update((key, TaskValue(source, index)) for index, key in enumerate(keys))
        return sources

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
            communication_queue: str | None = None,
        ) -> str:
            task_id = f"{self.prefix}/{name}"
            pending.add(Task(task_id, lane, action, tuple(dict.fromkeys(dependencies)), priority,
                             communication_order=order, communication_queue=communication_queue))
            return task_id

        manifest: list[CommunicationCall] = []
        reductions: dict[str, str] = {}
        subgroup_reductions: dict[str, str] = {}
        publications: dict[str, str] = {}
        cleanup: list[str] = []
        collective_inputs: dict[str, Callable[[TaskContext], Any]] = {}
        for bucket in self.buckets:
            key = bucket.id

            def reduce(ctx: TaskContext, bucket: BucketLayout = bucket) -> Any:
                gradient = self.store.bucket_gradient(bucket.id)
                if self.communicator is not None:
                    if bucket.gradient_residency == "cpu":
                        return self.communicator.host_reduce(ctx, bucket.cpu_route_for(self.store.rank), gradient)
                    return self.communicator.reduce_to_owner(
                        ctx, gradient, group=self.update_groups[bucket.id], owner=self.local_owners[bucket.id],
                    )
                return gradient

            order = self.orders[f"reduce/{key}"]
            cpu = bucket.gradient_residency == "cpu"
            group = self.update_groups[key]
            owner = self.local_owners[key]
            reductions[key] = add(f"reduce/{key}", Lane.CPU_COMM if cpu else Lane.COMM, reduce,
                                  (*(last_backward[member] for member in bucket.keys),
                                   *reduction_dependencies), order=order, priority=10,
                                  communication_queue=group if not cpu and self.communicator is not None else None)
            subgroup_reductions[key] = reductions[key]
            if not cpu and self.communicator is not None:
                collective_inputs[reductions[key]] = lambda ctx, key=key: self.store.bucket_gradient(key)
            if self.communicator is not None:
                manifest.append(CommunicationCall(order, group, "reduce",
                    (bucket.numel,), bucket.grad_storage_dtype, root=owner,
                    domain="cpu" if cpu else "device", communication_queue=None if cpu else group))
            if key in self.owner_groups and owner == self.store.rank:
                owner_group = self.owner_groups[key].name

                def synchronize_owners(ctx: TaskContext, bucket: BucketLayout = bucket,
                                       group: str = owner_group) -> Any:
                    gradient = self.store.bucket_gradient(bucket.id)
                    operation = (self.communicator.cpu_all_reduce if bucket.gradient_residency == "cpu"
                                 else self.communicator.all_reduce)
                    return operation(ctx, gradient, group=group, operation="sum")

                order = self.orders[f"owner_sync/{key}"]
                reductions[key] = add(f"owner_sync/{key}", Lane.CPU_COMM if cpu else Lane.COMM,
                    synchronize_owners, (reductions[key],), order=order, priority=10,
                    communication_queue=None if cpu else owner_group)
                if not cpu:
                    collective_inputs[reductions[key]] = lambda ctx, key=key: self.store.bucket_gradient(key)
                manifest.append(CommunicationCall(order, owner_group, "all_reduce_sum",
                    (bucket.numel,), bucket.grad_storage_dtype,
                    domain="cpu" if cpu else "device", communication_queue=None if cpu else owner_group))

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
            operation, size = ("sum", 2) if clipping else ("max", 1)
            partials: dict[str, list[str]] = {"cpu": [], "device": []}
            for bucket in self.buckets:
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
                cpu = bucket.gradient_residency == "cpu"
                device = "cpu" if cpu else self.store.device
                for keys in by_ready.values():
                    entries = tuple(self.store.entries[key] for key in keys)

                    def statistics(ctx: TaskContext, entries=entries, device=device,
                                   canonical: bool = bucket.owner_rank == self.store.rank) -> Any:
                        gradients = (entry.gradient for entry in entries)
                        if not clipping or canonical:
                            return calculation(gradients, device=device)
                        import torch

                        # Replicated optimizer owners must not multiply the
                        # squared norm, but each still reports nonfinite data.
                        result = torch.zeros(2, dtype=torch.float32, device=device)
                        result[1:].copy_(finite_statistics(gradients, device=device))
                        return result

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
                if not clipping:
                    return accepted_coefficient(ctx.get(host_stats).item())
                squared_norm, bad = ctx.get(host_stats).tolist()
                return accepted_coefficient(bad, maximum=self.settings.max_grad_norm,
                                            squared_norm=squared_norm)

            acceptance_id = add("accept_gradients", Lane.CPU, accept, (host_stats,))

        optimizer_phase: str | None = None
        if self.update_parameters and any(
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
                merge_optimizer_tasks=self.merge_optimizer_tasks,
                device_publication_keys=frozenset(key for bucket in self.buckets
                                                 if bucket.device_publication for key in bucket.keys),
            )
            cleanup.extend(task_cleanup)
            manifest.extend(task_calls)
        stage_sources = self._ready_stages(add, begin_id, optimizer_phase)
        previous_device_publication: str | None = None
        for position, bucket in enumerate(self.buckets):
            key = bucket.id
            owner = self.local_owners[key]
            group = self.update_groups[key]
            bucket_releases = tuple(dict.fromkeys(
                task for member in bucket.keys for task in releases[member]
            ))
            slot_deps = (
                (commits[position - self.settings.optimizer_window],)
                if position >= self.settings.optimizer_window else (begin_id,)
            )
            if (owner == self.store.rank and bucket.optimizer_state_residency == "cpu"
                    and optimizer_phase is not None):
                slot_deps = (*slot_deps, optimizer_phase)
            update_deps: tuple[str, ...] = slot_deps
            component_update = (bucket.master_weight_residency == "device"
                                or bucket.optimizer_state_residency == "device")
            managed = bool(self.managed_keys.intersection(bucket.keys))
            if managed and not self.managed_keys.issuperset(bucket.keys):
                raise ValueError("Distributed optimizer parameters require independent buckets")
            if not self.update_parameters:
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
            if bucket.gradient_residency == "cpu":
                if self.update_parameters and not managed and not component_update and owner == self.store.rank:
                    prepare_deps = (*slot_deps, reductions[key],
                                    *((acceptance_id,) if acceptance_id is not None else ()))

                    def prepare_cpu(ctx: TaskContext, key: str = key) -> Any:
                        coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
                        return self.store.prepare_cpu_update(key, coefficient, ctx=ctx)

                    prepared = add(f"optimizer/{key}/cpu_prepare", Lane.CPU, prepare_cpu, prepare_deps)
                    source = prepared
                    has_transform = any(get_optimizer(entry.spec.optimizer).plan(
                        tuple(entry.backing.shape), entry.spec.optimizer).has_cpu_transform
                        for entry in (self.store.entries[member] for member in bucket.keys))
                    if has_transform:
                        loaded = add(f"optimizer/{key}/transform_load", Lane.H2D,
                            lambda ctx, src=prepared: self.store.load_cpu_transform(ctx.get(src), ctx), (prepared,))
                        computed = add(f"optimizer/{key}/transform_compute", Lane.AUX_COMPUTE,
                            lambda ctx, src=loaded: self.store.compute_cpu_transform(ctx.get(src), ctx), (loaded,))
                        copied = add(f"optimizer/{key}/transform_copy", Lane.D2H,
                            lambda ctx, src=computed: self.store.copy_cpu_transform(ctx.get(src), ctx), (computed,))
                        retired = add(f"optimizer/{key}/transform_retire", Lane.CPU,
                            lambda ctx, src=copied: self.store.retire_cpu_transform(ctx.get(src)), (copied,), priority=20)
                        cleanup.append(retired)
                        source = copied
                        retire_deps = (retired,)
                    else:
                        retire_deps = ()
                    applied = add(f"optimizer/{key}/cpu_apply", Lane.CPU,
                        lambda ctx, src=source: self.store.apply_cpu_update(ctx.get(src), ctx=ctx),
                        (source, *retire_deps, *bucket_releases, *commit_dependencies))
                    update_deps = (applied,)
                elif self.update_parameters and not managed and not component_update and acceptance_id is not None:
                    update_deps = (*slot_deps, acceptance_id)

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
                    manifest.append(CommunicationCall(order, group, "broadcast", (bucket.numel,), bucket.dtype,
                                                      root=owner, domain="cpu"))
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
            if self.update_parameters and not managed and not component_update and owner == self.store.rank:
                packet = stage_sources.get(key)
                if packet is None:
                    packet = TaskValue(add(f"optimizer/{key}/stage", Lane.CPU,
                        lambda ctx, key=key: self.store.stage_optimizer_bucket(key), slot_deps))
                staged = packet.source
                loaded = add(f"optimizer/{key}/load", Lane.H2D,
                             lambda ctx, packet=packet: self.store.load_optimizer_bucket(packet(ctx), ctx), (staged,))
                input_release = add(f"optimizer/{key}/input_release", Lane.CPU,
                                    lambda ctx, packet=packet: packet(ctx).release(),
                                    (loaded, staged), priority=20)
                cleanup.append(input_release)
                gpu_deps = [loaded, reductions[key]]
                if self.settings.max_grad_norm is not None and acceptance_id is not None:
                    gpu_deps.append(acceptance_id)

                def compute(ctx: TaskContext, key: str = key, source: str = loaded) -> Any:
                    coefficient = 1.0
                    if self.settings.max_grad_norm is not None:
                        coefficient = ctx.get(acceptance_id)
                    return self.store.compute_bucket_update(key, ctx.get(source), ctx,
                                                            coefficient=coefficient)

                computed = add(f"optimizer/{key}/compute", Lane.AUX_COMPUTE, compute, gpu_deps)
                copied = add(f"optimizer/{key}/copy", Lane.D2H,
                             lambda ctx, source=computed: self.store.copy_bucket_update_to_cpu(ctx.get(source), ctx),
                             (computed, input_release))

                def retire(ctx: TaskContext, update=computed, state=loaded) -> None:
                    self.store.release_bucket_update(ctx.get(update), ctx.get(state))

                apply_deps = [copied, *bucket_releases, *commit_dependencies]
                if acceptance_id is not None:
                    apply_deps.append(acceptance_id)
                # CPU-state staging waited for every reader and commit fence.
                # Clipping also waited for acceptance in compute. Only the
                # finite-only path can still be waiting after the copy ends.
                if not self.merge_optimizer_tasks or (acceptance_id is not None and self.settings.max_grad_norm is None):
                    device_release = add(f"optimizer/{key}/device_release", Lane.CPU, retire,
                                         (computed, loaded, copied), priority=20)
                    cleanup.append(device_release)
                    apply_deps.append(device_release)
                    retire = None
                else:
                    apply_deps.extend((computed, loaded))

                def apply(ctx: TaskContext, source=copied, retire=retire) -> int:
                    if retire is not None:
                        retire(ctx)
                    return self.store.apply_bucket_update(ctx.get(source), ctx=ctx)

                applied = add(f"optimizer/{key}/apply", Lane.CPU, apply, apply_deps,
                              priority=20 if retire is not None else 0)
                update_deps = (applied,)
            elif self.update_parameters and not managed and not component_update and acceptance_id is not None:
                update_deps = (*slot_deps, acceptance_id)

            publication_deps = (*update_deps, *bucket_releases, *commit_dependencies)
            if key in self.local_publications and bucket.residency == Residency.STREAMED.value:
                committed = add(f"publish/{key}/commit", Lane.CPU,
                                lambda ctx, key=key: self.store.commit_local_bucket_publication(key, self._version(ctx) + 1),
                                publication_deps)
                publications[key] = committed
                commits.append(committed)
                continue

            if bucket.device_publication:
                loaded_pub = add(f"publish/{key}/device", Lane.AUX_COMPUTE,
                    lambda ctx, key=key: self.store.prepare_device_bucket_publication(key, self._version(ctx) + 1, ctx),
                    publication_deps)
                publication_ready = (loaded_pub,)
            else:
                staged_pub = add(f"publish/{key}/stage", Lane.CPU,
                                 lambda ctx, key=key: self.store.publication_stage_bucket(key, self._version(ctx) + 1),
                                 publication_deps)
                loaded_pub = add(f"publish/{key}/load", Lane.H2D,
                                 lambda ctx, source=staged_pub: self.store.load_publication_bucket(ctx.get(source), ctx),
                                 (staged_pub,))
                if self.merge_optimizer_tasks and key in self.local_publications:
                    # This bucket has no intervening broadcast or peer reads.
                    # Both operations become eligible at the same H2D completion.
                    def commit_local(ctx: TaskContext, key=key, staging=staged_pub, payload=loaded_pub) -> int:
                        ctx.get(staging).release()
                        return self.store.commit_local_bucket_publication(key, self._version(ctx) + 1, ctx.get(payload))

                    committed = add(f"publish/{key}/commit", Lane.CPU, commit_local,
                                    (staged_pub, loaded_pub), priority=20)
                    publications[key] = committed
                    commits.append(committed)
                    continue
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
            publication_order = (() if previous_device_publication is None
                                 else (previous_device_publication,))
            published = add(f"publish/{key}/broadcast", Lane.COMM, publish,
                            (loaded_pub, *publication_order), order=order,
                            communication_queue=group if self.communicator is not None else None)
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
                manifest.append(CommunicationCall(order, group, "broadcast",
                    (bucket.numel,), bucket.dtype, root=owner, communication_queue=group))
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

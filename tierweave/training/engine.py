"""One training graph for resident/streamed parameters, PP, DP and CPU updates."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import inspect
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from .block_contracts import BlockPlan, Invocation
from ..core.fused import SchedulingPolicy
from ..core.communication import CommunicationCall, ParallelLayout, as_parallel_topology
from ..core.pipeline_layout import PipelineLayout
from ..runtime.distributed import Communicator
from ..core.graph import TaskGraph
from ..runtime.executor import Executor
from .state import ParameterStore
from .updates import describe_local_buckets
from ..compiler.validation import describe_rank_graph, validate_joint_graphs
from .joint_schedule import normalize_block_plans
from .contracts import CompiledStep, EngineConfig, Microbatch, PipelineConfig, StepResult
from .step_compilation import StepCompileRequest, compile_training_step
from .validation import (
    chunk_invocations, matches_block_plans, validate_bucket_layout,
    validate_chunk_invocations, validate_pipeline_registry, validate_precision_boundaries,
)
from .precision import resolve_invocation_precision
from .optimizers import get_optimizer
from .buffers import buffer_slot_bytes, buffer_slot_layouts
from .schedules import make_interleaved_1f1b_schedule
from .step_bindings import StepBindings, bind_step_graph
from .coalescing import apply_batches, batch_manifests, negotiate_batches
from ..runtime.weights import Residency


def suggested_parameter_order(invocations: Sequence[Invocation]) -> tuple[str, ...]:
    """Order parameters by their final contribution in a reverse chain backward.

    For a shared parameter, the earliest forward use is its latest backward
    use. Ordering by the last forward use would reduce it prematurely. Ties
    preserve the model's deterministic parameter enumeration. Distributed
    callers must derive the order from the same global invocation registry,
    never independently reorder based on local runtime readiness.
    """
    first_use: dict[str, int] = {}
    for index, invocation in enumerate(invocations):
        for key in invocation.block.parameter_keys:
            first_use.setdefault(key, index)
    return tuple(sorted(first_use, key=lambda key: -first_use[key]))


@dataclass(frozen=True)
class _Phase:
    invocations: tuple[Invocation, ...]
    config: EngineConfig
    block_plans: Mapping[int, tuple[BlockPlan, ...]] | None
    local_plans: tuple[BlockPlan, ...]
    activation_signature: tuple[Any, ...]
    block_signature: tuple[Any, ...]
    parameter_keys: tuple[tuple[str, ...], ...]


@dataclass
class _CachedStep:
    template: CompiledStep
    signature: tuple[Any, ...]
    # A common certification generation prevents combining rank-local cache
    # entries certified as parts of different distributed plans.
    certified_version: int | None = None
    uncoalesced_template: CompiledStep | None = None
    coalescing_resolved: bool = False


class TrainingEngine:
    """A usable reference engine, with no model-size or architecture defaults.

    ``loss_fn(output, target)`` returns one scalar. ``loss_scale`` is explicit:
    for token-sum loss, pass 1/global_valid_tokens; reductions use SUM. Never
    divide expert gradients by their smaller replication group a second time.

    Distributed runs provide a global ``parameter_order`` (including keys not
    resident on this rank), and a group name for every local parameter. All
    participants must agree on that order and ownership. Pass an explicit
    world-sized Gloo control group to the first distributed ``train_step``;
    the engine certifies the combined rank graphs before issuing training work.
    A parameter is one complete optimizer unit, including batched matrices.

    FunctionalBlock may recompute or retain its autograd graph. Retain blocks
    share fixed-version streamed weight storage independent of prefetch slots.
    The adapter accepts pure single-Tensor blocks, without tracing Python models.
    Communicating adapters supply a complete rank-indexed BlockPlan registry
    and SchedulingPolicy; their whole F/B protocols join the same joint plan.
    """

    def __init__(
        self, store: ParameterStore, invocations: Sequence[Invocation], executor: Executor,
        *, config: EngineConfig = EngineConfig(), communicator: Communicator | None = None,
        parameter_groups: Mapping[str, str] | None = None,
        parameter_order: Sequence[str] | None = None,
        pipeline: PipelineConfig | None = None,
        block_plans: Mapping[int, Sequence[BlockPlan]] | None = None,
        scheduling: SchedulingPolicy | None = None,
        plan_cache_size: int = 8,
    ) -> None:
        if type(plan_cache_size) is not int or plan_cache_size < 1:
            raise ValueError("plan_cache_size must be a positive integer")
        if not invocations or len({call.id for call in invocations}) != len(invocations):
            raise ValueError("Invocations must have unique ids and cannot be empty")
        referenced = {key for call in invocations for key in call.block.parameter_keys}
        if not referenced:
            raise ValueError("TrainingEngine needs at least one registered trainable parameter")
        if referenced != set(store.entries):
            raise ValueError("Store keys must exactly match the invocations' unique parameter keys")
        self.store = store
        self.invocations = resolve_invocation_precision(
            invocations, {key: entry.spec for key, entry in store.entries.items()}, rank=store.rank,
        )
        self._local_block_plans = tuple(call.plan for call in self.invocations)
        self._activation_signature = tuple(
            (call.id, call.activation_policy, call.activation_bytes) for call in self.invocations
        )
        self.executor = executor
        self.config = config
        self.communicator = communicator
        self.pipeline = pipeline
        if (communicator is not None and hasattr(communicator.groups, "rank")
                and communicator.groups.rank != store.rank):
            raise ValueError("Store and communicator global ranks differ")
        self.layout_plan = getattr(store, "layout_plan", None)
        if self.layout_plan is None and (
            (pipeline is not None and any(item.optimizer_owners for item in pipeline.parameters))
            or any(bucket.optimizer_owners for bucket in getattr(store, "buckets", {}).values())
        ):
            raise ValueError("Explicit optimizer ownership requires a BucketLayoutPlan-backed store")
        self._offload_signature = tuple(
            (key, entry.spec.residency.value, entry.spec.gradient_residency,
             getattr(entry.spec, "master_weight_residency", "cpu"),
             getattr(entry.spec, "optimizer_state_residency", "cpu"),
             getattr(entry.spec, "grad_storage_dtype", "float32"))
            for key, entry in sorted(store.entries.items()))
        if communicator is not None and self.layout_plan is None and any(
            getattr(entry.spec, "master_weight_residency", "cpu") != "cpu"
            or getattr(entry.spec, "optimizer_state_residency", "cpu") != "cpu"
            or getattr(entry.spec, "grad_storage_dtype", "float32") != "float32"
            for entry in store.entries.values()
        ):
            raise ValueError("Distributed component placement requires an explicit bucket layout")
        if communicator is not None and any(entry.spec.gradient_residency == "cpu" for entry in store.entries.values()):
            if self.layout_plan is None:
                raise ValueError("Distributed CPU gradients require an explicit bucket layout with CPU memory domains")
        if scheduling is not None and not isinstance(scheduling, SchedulingPolicy):
            raise TypeError("scheduling must be a SchedulingPolicy")
        self.scheduling = scheduling
        mesh = (None if communicator is None else getattr(communicator.groups, "parallel",
                                                         getattr(communicator.groups, "mesh", None)))
        if isinstance(mesh, ParallelLayout):
            mesh = as_parallel_topology(mesh)
        self._mesh = mesh
        if block_plans is not None and mesh is None:
            raise ValueError("Block communication plans require an explicit communicator mesh")
        self._block_plans = None if block_plans is None else normalize_block_plans(mesh, block_plans)
        if self.block_plans is None and any(call.communication is not None for call in self.invocations):
            raise ValueError("Declared block communication requires global block_plans")
        if self.block_plans is not None and not matches_block_plans(
            self._local_block_plans, self.block_plans[store.rank],
        ):
            raise ValueError("Local invocations differ from the global block communication plan")
        self._block_signature = (() if self.block_plans is None else tuple(
            (rank, tuple(plan.signature for plan in plans)) for rank, plans in self.block_plans.items()
        ))
        has_communication = self.block_plans is not None and any(
            plan.communication is not None for plans in self.block_plans.values() for plan in plans
        )
        if has_communication:
            if scheduling is None:
                raise ValueError("Block communication requires an explicit SchedulingPolicy")
            if pipeline is None:
                if mesh.pp_degree != 1 or self.layout_plan is None:
                    raise ValueError("Block communication needs global parameters from a bucket layout or PipelineConfig")
                pipeline = PipelineConfig((), self.layout_plan.placements)
                self.pipeline = pipeline
            # Communication adapters get the enclosing runtime context, so
            # they can retain buffers and register all asynchronous work.
            for call in self.invocations:
                for phase, arity in (("forward", 3), ("backward", 4)):
                    if call.plan.contract(phase) is not None:
                        method = getattr(call.block, phase, None)
                        try:
                            inspect.signature(method).bind(*([None] * arity), context=None)
                        except (TypeError, ValueError) as error:
                            raise TypeError(f"Communicating block {call.id!r} {phase} must accept context=") from error
        if self.scheduling is None and mesh is not None:
            # Ordinary distributed queues use the executor's actual admission
            # limits; these waits must participate in joint certification.
            # Compile-only executors may omit runtime fields and preview the
            # standard limits, which _validate_backend checks before execution.
            self.scheduling = SchedulingPolicy(
                capacities=getattr(executor, "capacities", {}),
                max_in_flight=getattr(executor, "max_in_flight", 64),
            )
        if self.layout_plan is not None:
            if parameter_order is None:
                parameter_order = self.layout_plan.parameter_order
            elif tuple(parameter_order) != self.layout_plan.parameter_order:
                raise ValueError("Parameter order must match the immutable bucket layout plan")
            if parameter_groups is None:
                parameter_groups = {placement.key: placement.group for placement in self.layout_plan.placements
                                    if placement.key in store.entries}
        if pipeline is not None:
            if communicator is None:
                raise ValueError("Pipeline execution requires an explicit communicator")
            if parameter_order is None:
                parameter_order = tuple(spec.key for spec in pipeline.parameters)
            if parameter_groups is None:
                parameter_groups = {spec.key: spec.group for spec in pipeline.parameters if spec.key in store.entries}
        elif communicator is not None and mesh is not None:
            if mesh.pp_degree != 1:
                raise ValueError("A multi-stage mesh requires PipelineConfig for integrated scheduling")
        self._pipeline_layout = (None if mesh is None else
                                 PipelineLayout(mesh) if pipeline is None else pipeline.resolve_layout(mesh))
        self.parameter_groups = MappingProxyType(dict(parameter_groups or {}))
        if communicator is not None and parameter_order is None:
            raise ValueError("Distributed execution requires a globally agreed parameter_order")
        self.parameter_order = (
            tuple(parameter_order) if parameter_order is not None
            else suggested_parameter_order(self.invocations)
        )
        if len(set(self.parameter_order)) != len(self.parameter_order) or referenced - set(self.parameter_order):
            raise ValueError("Global parameter order must contain unique keys and every local parameter")
        self.keys = tuple(key for key in self.parameter_order if key in store.entries)
        retained = {key for call in self.invocations if call.activation_policy == "retain"
                    for key in call.block.parameter_keys}
        self.retained_keys = tuple(key for key in self.keys if key in retained
                                   and store.entries[key].spec.residency is Residency.STREAMED)
        if hasattr(store, "bind_bucket_groups"):
            store.bind_bucket_groups(self.parameter_groups)
        self.buckets = describe_local_buckets(store, self.keys, self.parameter_groups)
        self.bucket_order = (self.layout_plan.bucket_ids if self.layout_plan is not None
                             else self.parameter_order)
        for key in self.keys:
            spec = store.entries[key].spec
            if communicator is None:
                if spec.owner_rank != store.rank:
                    raise ValueError("Remote optimizer owners require a communicator")
            else:
                if key not in self.parameter_groups:
                    raise ValueError(f"Missing reduction/publication group for {key}")
                group, _ = communicator.groups.resolve(self.parameter_groups[key])
                if spec.owner_rank not in group.ranks or store.rank not in group.ranks:
                    raise ValueError("Owner and replica must both belong to the parameter group")
            if spec.owner_rank == store.rank:
                plan = get_optimizer(spec.optimizer).plan(tuple(store.entries[key].backing.shape), spec.optimizer)
                plan.validate_execution(store.device.type, cpu_offload=(spec.gradient_residency == "cpu"
                    and getattr(spec, "master_weight_residency", "cpu") == "cpu"
                    and getattr(spec, "optimizer_state_residency", "cpu") == "cpu"))
        versions = {entry.version for entry in store.entries.values()}
        if len(versions) != 1:
            raise ValueError("All local parameters must start at the same committed version")
        self.version = next(iter(versions))
        self._failed = False
        self._running = False
        self._validated_manifest: tuple[CommunicationCall, ...] | None = None
        self._validated_graph: Any = None
        self._control_group: Any = None
        # Resolve once through the world control exchange, before certifying
        # or executing a graph. Metadata previews expose the default queued
        # plan until the actual backend/communicator capability is known.
        self._communication_concurrency: bool | None = None
        self._communication_offer_snapshot: tuple[bool, str] | None = None
        self._communication_reasons: tuple[str, ...] = ()
        self._coalescing_capability_snapshot: tuple[Any, ...] | None = None
        self._coalescing_report: Mapping[str, Any] = MappingProxyType({
            "requested": config.coalescing_mode,
            "selected": "off" if config.coalescing_mode == "off" else "unresolved",
            "candidates": 0, "batches": 0, "reasons": (),
        })
        self.plan_cache_size = plan_cache_size
        self._plan_cache: OrderedDict[tuple[Any, ...], _CachedStep] = OrderedDict()
        self._phases = {"default": _Phase(
            self.invocations, self.config, self.block_plans, self._local_block_plans,
            self._activation_signature, self._block_signature,
            tuple(tuple(call.block.parameter_keys) for call in self.invocations),
        )}
        self._storage_signature = self._current_storage_signature()
        if pipeline is not None:
            self._validate_pipeline_registry()
            self._validate_precision_boundaries(self.invocations)
        if self.layout_plan is not None:
            local_group_names = {bucket.group for bucket in self.buckets}
            local_group_names.update(group.name for group in self.layout_plan.optimizer_groups
                                     if store.rank in group.ranks)
            try:
                actual_groups = (None if communicator is None else {
                    name: communicator.groups.resolve(name)[0] for name in local_group_names
                })
            except KeyError as error:
                raise ValueError("Bucket layout requires explicitly registered replica and optimizer groups") from error
            validate_bucket_layout(
                plan=self.layout_plan, entries=store.entries, keys=self.keys,
                parameter_groups=self.parameter_groups, local_buckets=self.buckets,
                pipeline_layout=self._pipeline_layout,
                parameters=None if self.pipeline is None else self.pipeline.parameters,
                actual_groups=actual_groups, rank=store.rank,
            )
        self._validate_staging_budget()
        retained_bytes = sum(store.entries[key].backing.numel() * store.entries[key].backing.element_size()
                             for key in self.retained_keys)
        if (self.config.max_retained_bytes is not None
                and retained_bytes > self.config.max_retained_bytes):
            raise ValueError("Retained streamed weights exceed max_retained_bytes before activation storage")
        if hasattr(store, "configure_slots"):
            store.configure_slots(self.config.prefetch_depth, self.config.optimizer_window,
                                  invocation_keys=tuple(call.block.parameter_keys for call in self.invocations),
                                  retained_keys=self.retained_keys, grad_transfer_window=self.config.grad_transfer_window)
        self._reserved_slots = self.slot_layouts()
        self._setup_signature = self._current_setup_signature()

    @property
    def block_plans(self) -> Mapping[int, tuple[BlockPlan, ...]] | None:
        return self._block_plans

    @property
    def pipeline_layout(self) -> PipelineLayout | None:
        """The canonical logical/physical layout used by every local compiler."""
        return self._pipeline_layout

    @property
    def communication_policy(self) -> Mapping[str, Any]:
        """The automatically negotiated mode and reasons, without device probes."""
        mode = self._communication_concurrency
        return MappingProxyType({
            "requested": "auto", "selected": "unresolved" if mode is None else (
                "concurrent" if mode else "serial"), "reasons": self._communication_reasons,
        })

    @property
    def coalescing_policy(self) -> Mapping[str, Any]:
        """Last selected phase's collective batching policy, without probes."""
        return self._coalescing_report

    def _current_storage_signature(self) -> tuple[Any, ...]:
        # Runtime optimizer scalars (notably LR) do not change graph structure.
        # Changing the state schema or placement requires new storage.
        return tuple((key, tuple(entry.backing.shape), entry.spec.dtype,
                      entry.spec.owner_rank, entry.spec.residency.value,
                      entry.spec.gradient_residency, entry.spec.optimizer.kind,
                      getattr(entry.spec, "master_weight_residency", "cpu"),
                      getattr(entry.spec, "optimizer_state_residency", "cpu"),
                      getattr(entry.spec, "grad_storage_dtype", "float32"),
                      get_optimizer(entry.spec.optimizer).plan(tuple(entry.backing.shape), entry.spec.optimizer).signature,
                      tuple(entry.optimizer_state))
                     for key, entry in sorted(self.store.entries.items()))

    def _current_setup_signature(self) -> tuple[Any, ...]:
        groups = None if self.communicator is None else self.communicator.groups
        return (self.invocations, self.config, self.block_plans, self.scheduling,
                self.pipeline, self._pipeline_layout, self.layout_plan, self.parameter_order,
                tuple(self.parameter_groups.items()), self.keys, self.retained_keys,
                tuple(sorted(getattr(self.executor, "capacities", {}).items())),
                getattr(self.executor, "max_in_flight", None),
                id(groups), getattr(groups, "mesh", None), getattr(groups, "parallel", None),
                self._mesh, getattr(groups, "rank", None),
                id(self.store), id(self.communicator), id(self.executor))

    def register_phase(
        self, name: str, invocations: Sequence[Invocation] | None = None, *,
        config: EngineConfig | None = None,
        block_plans: Mapping[int, Sequence[BlockPlan]] | None = None,
    ) -> None:
        """Register a local plan variant at a drained step boundary.

        Every rank registers/selects the same phase name. The first selection
        certifies their combined graphs. Parameter storage and retained weight
        membership stay fixed; transfer requirements must fit reserved slots.
        """
        if self._running or self._failed:
            raise RuntimeError("Register phases only on a healthy, drained engine")
        if (self._current_setup_signature() != self._setup_signature
                or self._current_storage_signature() != self._storage_signature):
            raise ValueError("Engine setup changed; rebuild before registering phases")
        if not isinstance(name, str) or not name or name in self._phases:
            raise ValueError("Phase names must be nonempty and unique")
        calls = self.invocations if invocations is None else tuple(invocations)
        if not calls or len({call.id for call in calls}) != len(calls):
            raise ValueError("Phase invocations must have unique ids and cannot be empty")
        if {key for call in calls for key in call.block.parameter_keys} != set(self.keys):
            raise ValueError("A phase must reference exactly the existing store keys")
        calls = resolve_invocation_precision(
            calls, {key: entry.spec for key, entry in self.store.entries.items()}, rank=self.store.rank,
        )
        selected_config = self.config if config is None else config
        if not isinstance(selected_config, EngineConfig):
            raise TypeError("config must be an EngineConfig")
        retained = {key for call in calls if call.activation_policy == "retain"
                    for key in call.block.parameter_keys
                    if self.store.entries[key].spec.residency is Residency.STREAMED}
        if retained != set(self.retained_keys):
            raise ValueError("Phase changes retained weight storage; rebuild the store and engine")
        mesh = self._mesh
        if block_plans is not None and mesh is None:
            raise ValueError("Block communication plans require an explicit communicator mesh")
        plans = (self.block_plans if block_plans is None
                 else normalize_block_plans(mesh, block_plans))
        local_plans = tuple(call.plan for call in calls)
        if plans is not None and not matches_block_plans(local_plans, plans[self.store.rank]):
            raise ValueError("Phase invocations differ from the global block communication plan")
        if plans is None and any(call.communication is not None for call in calls):
            raise ValueError("Declared phase communication requires global block_plans")
        if plans is not None and any(plan.communication is not None for group in plans.values() for plan in group):
            if self.scheduling is None or self.pipeline is None:
                raise ValueError("Communicating phases require SchedulingPolicy and PipelineConfig at engine setup")
            for call in calls:
                for phase, arity in (("forward", 3), ("backward", 4)):
                    if call.plan.contract(phase) is not None:
                        try:
                            inspect.signature(getattr(call.block, phase, None)).bind(*([None] * arity), context=None)
                        except (TypeError, ValueError) as error:
                            raise TypeError(f"Communicating block {call.id!r} {phase} must accept context=") from error
        self._validate_chunk_invocations(calls, plans)
        self._validate_precision_boundaries(calls)
        self._phases[name] = _Phase(
            tuple(calls), selected_config, plans, local_plans,
            tuple((call.id, call.activation_policy, call.activation_bytes) for call in calls),
            () if plans is None else tuple((rank, tuple(plan.signature for plan in group))
                                          for rank, group in plans.items()),
            tuple(tuple(call.block.parameter_keys) for call in calls),
        )
        try:
            for required, reserved in zip(self.slot_layouts(phase=name), self._reserved_slots):
                for family, (sizes, count) in required.items():
                    available, slots = reserved.get(family, ({}, 0))
                    if any(size > 0 and (count > slots or size > available.get(dtype, 0))
                           for dtype, size in sizes.items()):
                        raise ValueError(f"Phase exceeds reserved {family} slots; rebuild the store and engine")
        except BaseException:
            del self._phases[name]
            raise

    def slot_layouts(self, *, phase: str = "default") -> tuple[dict[str, Any], dict[str, Any]]:
        """The same pure slot-capacity description used by ParameterStore."""
        selected = self._phases[phase]
        parameters = {
            key: (entry.backing.numel(), entry.spec.dtype, entry.spec.residency.value,
                  tuple(entry.optimizer_state)) for key, entry in self.store.entries.items()
        }
        return buffer_slot_layouts(
            parameters, self.buckets, self.store.rank, selected.config.prefetch_depth,
            selected.config.optimizer_window, tuple(call.block.parameter_keys for call in selected.invocations),
            retained_keys=self.retained_keys,
            gradient_residencies={key: entry.spec.gradient_residency for key, entry in self.store.entries.items()},
            grad_transfer_window=selected.config.grad_transfer_window,
            optimizer_plans={key: get_optimizer(entry.spec.optimizer).plan(tuple(entry.backing.shape), entry.spec.optimizer)
                             for key, entry in self.store.entries.items()},
        )

    def retained_memory(self, microbatches: int, *, phase: str = "default") -> dict[str, Any]:
        """Declared saved-forward storage plus exact cached-weight capacity.

        Saved-state bytes are caller-supplied per-invocation bounds. Unknown
        declarations remain unknown; this is not a total device-memory budget.
        """
        if isinstance(microbatches, bool) or not isinstance(microbatches, int) or microbatches < 1:
            raise ValueError("microbatches must be a positive integer")
        selected = self._phases[phase]
        live = 1
        schedule = None
        if self.pipeline is not None:
            mesh = self._mesh
            stage = mesh.stage_of(self.store.rank)
            schedule = make_interleaved_1f1b_schedule(mesh.pp_degree, microbatches,
                                                     self.pipeline.virtual_chunks)
            if self.pipeline.virtual_chunks == 1:
                live = schedule.max_live_microbatches(stage)
            else:
                live = schedule.max_live_on_rank(stage)
        weights = sum(self.store.entries[key].backing.numel() * self.store.entries[key].backing.element_size()
                      for key in self.retained_keys)
        declared = tuple(call.activation_bytes for call in selected.invocations)
        saved = None if any(value is None for value in declared) else live * sum(declared)
        if saved is not None and self.pipeline is not None and self.pipeline.virtual_chunks > 1:
            # The compiler reuses physical slots across chunks after actual CPU
            # retirement. Bound each slot by its largest possible occupant,
            # including delayed releases, using the same canonical assignment.
            chunk_bytes = {logical: sum(call.activation_bytes for call in calls)
                           for logical, calls in self._chunk_invocations(selected.invocations).items()}
            slot_bytes: dict[int, int] = {}
            for (logical, _), slot in schedule.activation_slots(stage).items():
                slot_bytes[slot] = max(slot_bytes.get(slot, 0), chunk_bytes[logical])
            saved = sum(slot_bytes.values())
        return {
            "max_live_microbatches": live,
            "retained_weight_bytes": weights,
            "saved_activation_bytes": saved,
            "required_retained_bytes": None if saved is None else weights + saved,
            "max_retained_bytes": selected.config.max_retained_bytes,
        }

    def required_staging_bytes(self) -> int:
        """Reserved host slot bytes; excludes inputs, activations and workspace."""
        return buffer_slot_bytes(self.slot_layouts()[0])

    def _validate_staging_budget(self) -> None:
        needed = self.required_staging_bytes()
        if self.store.pool.capacity_bytes < needed:
            raise ValueError(f"Pinned staging budget requires at least {needed} bytes for these windows")

    def _validate_pipeline_registry(self) -> None:
        assert self.pipeline is not None and self.communicator is not None
        validate_pipeline_registry(
            layout=self._pipeline_layout, rank=self.store.rank, parameters=self.pipeline.parameters,
            entries=self.store.entries, parameter_groups=self.parameter_groups,
            parameter_order=self.parameter_order,
        )
        self._validate_chunk_invocations(self.invocations, self.block_plans)

    def _chunk_invocations(self, calls: Sequence[Invocation]) -> dict[int, tuple[Invocation, ...]]:
        return chunk_invocations(
            None if self.pipeline is None else self._pipeline_layout, self.store.rank, calls,
        )

    def _validate_chunk_invocations(
        self, calls: Sequence[Invocation], plans: Mapping[int, Sequence[BlockPlan]] | None,
    ) -> None:
        if self.pipeline is not None:
            validate_chunk_invocations(
                layout=self._pipeline_layout, rank=self.store.rank, calls=calls,
                parameters=self.pipeline.parameters, block_plans=plans,
            )

    def _validate_precision_boundaries(self, calls: Sequence[Invocation]) -> None:
        if self.pipeline is not None:
            validate_precision_boundaries(
                chunks=self._chunk_invocations(calls), rank=self.store.rank,
                boundaries=self.pipeline.boundaries, gradient_boundaries=self.pipeline.gradient_boundaries,
            )

    def _validate_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        loss_scale: float, phase: str,
    ) -> _Phase:
        if phase not in self._phases:
            raise ValueError(f"Unknown training phase: {phase!r}")
        selected = self._phases[phase]
        if (not batches or isinstance(loss_scale, bool) or not isinstance(loss_scale, (int, float))
                or not math.isfinite(loss_scale) or loss_scale <= 0):
            raise ValueError("Nonempty microbatches and a positive finite loss_scale are required")
        if self._failed:
            raise RuntimeError("Engine failed; recreate it and restore a drained checkpoint")
        if self._current_setup_signature() != self._setup_signature:
            raise ValueError("Engine setup changed; register a phase or rebuild and certify collectively")
        if tuple((call.id, getattr(call.block, "activation_policy", "recompute"), call.activation_bytes)
                 for call in selected.invocations) != selected.activation_signature:
            raise ValueError("Activation policies changed; rebuild the engine and its storage collectively")
        if tuple(call.plan for call in selected.invocations) != selected.local_plans:
            raise ValueError("Block communication or precision changed; rebuild and certify the engine collectively")
        if tuple(tuple(call.block.parameter_keys) for call in selected.invocations) != selected.parameter_keys:
            raise ValueError("Block parameter keys changed; register a phase or rebuild storage and engine")
        if self._current_storage_signature() != self._storage_signature:
            raise ValueError("Parameter placement or optimizer state schema changed; rebuild storage and engine")
        # Adapter acknowledgments are mutable model attributes. Recheck them
        # even when graph structure comes from an already certified cache entry.
        resolve_invocation_precision(
            selected.invocations, {key: entry.spec for key, entry in self.store.entries.items()},
            rank=self.store.rank,
        )
        memory = self.retained_memory(len(batches), phase=phase)
        if selected.config.max_retained_bytes is not None:
            required = memory["required_retained_bytes"]
            if required is None:
                raise ValueError("max_retained_bytes requires activation_bytes for every invocation")
            if required > selected.config.max_retained_bytes:
                raise ValueError(f"Saved activations and retained weights require {required} bytes; "
                                 "increase max_retained_bytes or change block policies")
        stage = 0
        stages = 1
        if self.pipeline is not None:
            mesh = self._mesh
            stage = mesh.stage_of(self.store.rank)
            stages = mesh.pp_degree
        if stage == stages - 1 and not callable(loss_fn):
            raise ValueError("The last stage requires loss_fn")
        if stage != stages - 1 and loss_fn is not None:
            raise ValueError("Only the last pipeline stage may define loss_fn")
        if stage == 0 and any(batch.input is None for batch in batches):
            raise ValueError("First-stage microbatches require inputs")
        return selected

    def compile_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, capture_external_stream: bool = True,
        phase: str = "default",
    ) -> CompiledStep:
        """Compile an independent graph, without exposing the template cache.

        Metadata preview passes capture_external_stream=False to avoid touching
        a device. train_step separately caches unbound structural templates.
        """
        return self._compile_step(batches, loss_fn, loss_scale=loss_scale,
                                  capture_external_stream=capture_external_stream, phase=phase)

    def _compile_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float, capture_external_stream: bool, phase: str,
        dynamic_step: bool = False,
    ) -> CompiledStep:
        if not isinstance(capture_external_stream, bool):
            raise TypeError("capture_external_stream must be a bool")
        selected = self._validate_step(batches, loss_fn, loss_scale, phase)
        return compile_training_step(StepCompileRequest(
            store=self.store, invocations=selected.invocations, config=selected.config,
            batches=tuple(batches), loss_fn=loss_fn, version=self.version,
            keys=self.keys, parameter_order=self.parameter_order,
            parameter_groups=self.parameter_groups, retained_keys=self.retained_keys,
            communicator=self.communicator, topology=self._mesh, layout_plan=self.layout_plan,
            pipeline=self.pipeline, pipeline_layout=self._pipeline_layout, scheduling=self.scheduling,
            block_plans=selected.block_plans, block_signature=selected.block_signature,
            communication_concurrency=self._communication_concurrency is not False,
            loss_scale=loss_scale, capture_external_stream=capture_external_stream,
            dynamic_step=dynamic_step,
        ))

    def _graph_signature(self, plan: CompiledStep) -> Any:
        """Ignore only the advancing step prefix, never changes to graph edges."""
        description = describe_rank_graph(plan.graph)
        old_prefix = f"step{self.version}/"

        def canonical(value: Any) -> Any:
            if isinstance(value, str):
                return "step/" + value[len(old_prefix):] if value.startswith(old_prefix) else value
            if isinstance(value, dict):
                return {canonical(key): canonical(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return tuple(canonical(item) for item in value)
            return value

        return canonical((dict(description.dependencies), dict(description.communication_tasks),
                          dict(description.communication_domains),
                          dict(description.communication_queues), description.communication_concurrency,
                          dict(description.launch_dependencies), dict(description.fused_tasks),
                          dict(description.coalesced_tasks),
                          description.scheduling, self.slot_layouts(), self._activation_signature,
                          self.retained_keys, self.config.max_retained_bytes, self._block_signature,
                          self._offload_signature))

    def _certify_pipeline(
        self, plan: CompiledStep | None, control_group: Any, *, error: Exception | None = None,
    ) -> None:
        """Exchange setup errors and certify graphs before any rank launches work."""
        import torch.distributed as dist

        mesh = self._mesh
        if str(dist.get_backend(control_group)).lower() != "gloo" or dist.get_world_size(control_group) != mesh.world_size:
            raise ValueError("Distributed graph certification requires a world-sized Gloo control group")
        description = None
        try:
            if error is not None:
                raise error
            if plan is None:
                raise ValueError("Missing compiled training plan")
            description = describe_rank_graph(plan.graph)
            self._validate_backend(plan.graph)
        except Exception as failure:
            error = failure
        packet = (self.store.rank, self.version,
                  None if error is not None else plan.certificate,
                  None if error is not None else plan.manifest,
                  None if error is not None else description,
                  None if error is None else f"{type(error).__name__}: {error}")
        packets: list[Any] = [None] * mesh.world_size
        dist.all_gather_object(packets, packet, group=control_group)
        if {item[0] for item in packets} != set(range(mesh.world_size)):
            raise ValueError("Pipeline certification did not receive every rank")
        errors = [f"rank {item[0]}: {item[5]}" for item in packets if item[5] is not None]
        if errors:
            raise RuntimeError("Distributed training setup failed: " + "; ".join(errors)) from error
        if any(item[1] != self.version or item[2] != plan.certificate for item in packets):
            raise ValueError("Ranks disagree on pipeline metadata, versions or gradient policy")
        validate_joint_graphs(mesh, {item[0]: item[4] for item in packets},
                             {item[0]: item[3] for item in packets})

    def _validate_backend(self, graph: TaskGraph) -> None:
        """Surface local admission errors in the control exchange, including hits."""
        backend = self.executor.backend
        if any(task.fused is not None or task.coalesced or (graph.communication_concurrency and task.communication_queue is not None)
               for task in graph.tasks.values()) and not all(
            callable(getattr(backend, name, None))
            for name in ("validate_graph", "acquire_execution", "release_execution")
        ):
            raise ValueError("Concurrent communication requires a validating backend with execution ownership")
        policy = graph.scheduling
        if policy is not None and (dict(policy.capacities) != dict(self.executor.capacities)
                                  or policy.max_in_flight != self.executor.max_in_flight):
            raise ValueError("Executor limits differ from the scheduling policy")
        for task in graph.tasks.values():
            if any(amount > self.executor.capacities.get(name, 0) for name, amount in task.resources.items()):
                raise ValueError(f"Task {task.id!r} exceeds executor resource capacity")
        validate = getattr(backend, "validate_graph", None)
        if callable(validate):
            validate(graph)

    def _communication_offer(self) -> tuple[bool, str]:
        backend = self.executor.backend
        probe = getattr(backend, "communication_capability", None)
        configure = getattr(backend, "configure_communication", None)
        if not callable(probe) or not callable(configure):
            return False, "Backend does not provide a verified concurrent communication protocol"
        capability = probe(self.communicator.groups)
        if type(capability.supported) is not bool or not isinstance(capability.reason, str):
            raise ValueError("Backend returned invalid communication capability metadata")
        return capability.supported, capability.reason

    def _coalescing_offer(self, settings: tuple[str, int, int]) -> tuple[bool, str, tuple[Any, ...]]:
        if settings[0] == "off":
            return False, "Collective coalescing is disabled", ()
        probe = getattr(self.communicator, "coalescing_capability", None)
        configure = getattr(self.communicator, "configure_coalescing", None)
        if not callable(probe) or not callable(configure):
            return False, "Communicator has no verified collective coalescing protocol", ()
        capability = probe(self.store.device)
        if (type(capability.supported) is not bool or not isinstance(capability.reason, str)
                or not isinstance(capability.signature, tuple) or not isinstance(capability.compatibility, tuple)):
            raise ValueError("Invalid collective coalescing capability metadata")
        snapshot = capability.signature
        if self._coalescing_capability_snapshot is not None and snapshot != self._coalescing_capability_snapshot:
            raise ValueError("Coalescing capability changed after initialization; rebuild collectively")
        self._coalescing_capability_snapshot = snapshot
        if getattr(self.communicator, "_coalescing_configuration", None) is not None:
            self.communicator.validate_coalescing(self.store.device)
        return capability.supported, capability.reason, capability.compatibility

    def _resolve_cached_coalescing(
        self, cached: _CachedStep, packets: Sequence[Any], control_group: Any,
        *, error: Exception | None = None,
    ) -> Exception | None:
        """Resolve whole-world batch boundaries before final certification."""
        settings = cached.template.coalescing_settings
        mode = settings[0]
        if mode == "off":
            self._coalescing_report = MappingProxyType({
                "requested": "off", "selected": "off", "candidates": 0, "batches": 0, "reasons": (),
            })
            cached.coalescing_resolved = True
            return error
        offers = [item[9] for item in packets]
        supported = all(offer[0] for offer in offers)
        reasons = tuple(f"rank {item[0]}: {item[9][1]}" for item in packets if not item[9][0])
        if supported and len({offer[2] for offer in offers}) != 1:
            supported = False
            reasons = ("Ranks have different collective coalescing implementations",)
        generations = {item[4] for item in packets}
        resolve = (not all(item[10] for item in packets) or None in generations or len(generations) != 1)
        if resolve:
            original = cached.uncoalesced_template or cached.template
            cached.uncoalesced_template = original
            cached.certified_version = None
            try:
                if supported:
                    try:
                        self.communicator.configure_coalescing(self.store.device, enabled=True)
                    except Exception as failure:
                        error = failure if error is None else error
                    original, selected, manifests = negotiate_batches(
                        original, self._mesh, self.store.rank, control_group, error=error,
                    )
                    cached.uncoalesced_template = original
                    resolved = apply_batches(original, selected[self.store.rank], self.communicator)
                    if resolved.joint_plan is not None:
                        resolved = replace(resolved, joint_plan=replace(
                            resolved.joint_plan, manifests=batch_manifests(manifests, selected)))
                    cached.template = resolved
                else:
                    cached.template = original
                cached.signature = cached.template.graph.execution_signature()
                cached.coalescing_resolved = True
            except Exception as failure:
                error = failure if error is None else error
        plan = cached.template
        self._coalescing_report = MappingProxyType({
            "requested": mode, "selected": mode if supported else "off",
            "candidates": len(plan.coalescing_candidates), "batches": len(plan.coalescing_batches),
            "reasons": reasons,
        })
        return error

    def _resolve_cached_communication(self, cached: _CachedStep) -> None:
        """Install the agreed mode before certification, never during execution."""
        mode = self._communication_concurrency
        if mode is None or cached.template.graph.communication_concurrency == mode:
            return
        graph = cached.template.graph.copy()
        graph.communication_concurrency = mode
        graph.fused_certificate = None
        pipeline_plan = cached.template.pipeline_plan
        if pipeline_plan is not None:
            pipeline_graph = pipeline_plan.graph.copy()
            pipeline_graph.communication_concurrency = mode
            pipeline_graph.fused_certificate = None
            pipeline_plan = replace(pipeline_plan, graph=pipeline_graph)
        cached.template = replace(cached.template, graph=graph, pipeline_plan=pipeline_plan)
        cached.signature = graph.execution_signature()
        cached.certified_version = None

    def _cached_step(
        self, batches: tuple[Microbatch, ...], loss_fn: Callable[[Any, Any], Any] | None,
        loss_scale: float, phase: str,
    ) -> _CachedStep:
        self._validate_step(batches, loss_fn, loss_scale, phase)

        def descriptor(value: Any) -> tuple[Any, ...]:
            # No data reads, tensor hashes or reference to a payload in the key.
            return (type(value).__module__, type(value).__qualname__,
                    tuple(getattr(value, "shape", ())), str(getattr(value, "dtype", None)),
                    str(getattr(value, "device", None)))

        key = (phase, len(batches), loss_fn is not None,
               tuple((descriptor(batch.input), descriptor(batch.target)) for batch in batches))
        cached = self._plan_cache.get(key)
        if cached is None:
            template = self._compile_step(batches, loss_fn, loss_scale=loss_scale,
                                          capture_external_stream=False, phase=phase, dynamic_step=True)
            cached = _CachedStep(template, template.graph.execution_signature())
            self._plan_cache[key] = cached
            while len(self._plan_cache) > self.plan_cache_size:
                self._plan_cache.popitem(last=False)
        else:
            if cached.template.graph.execution_signature() != cached.signature:
                raise RuntimeError("Cached template structure changed; rebuild the engine")
            self._plan_cache.move_to_end(key)
        self._resolve_cached_communication(cached)
        return cached

    def _select_distributed_plan(
        self, cached: _CachedStep | None, phase: str, microbatches: int,
        control_group: Any, error: Exception | None,
    ) -> None:
        """Small per-step consensus, followed by joint certification if needed.

        Cache hits and misses use the same control exchange. Matching local
        cache entries must also share a joint certification generation: graphs
        previously certified in different combinations cannot be mixed silently.
        """
        import torch.distributed as dist

        mesh = self._mesh
        if str(dist.get_backend(control_group)).lower() != "gloo" or dist.get_world_size(control_group) != mesh.world_size:
            raise ValueError("Plan selection requires a world-sized Gloo control group")
        offer = (False, "Capability could not be established")
        coalescing_offer = (False, "Capability could not be established", ())
        settings = (("off", 8, 1048576) if cached is None else cached.template.coalescing_settings)
        try:
            if error is None:
                offer = self._communication_offer()
                coalescing_offer = self._coalescing_offer(settings)
                if (self._communication_offer_snapshot is not None
                        and offer != self._communication_offer_snapshot):
                    raise ValueError("Communication capability changed after initialization; rebuild collectively")
                if self._communication_concurrency is not None and cached is not None:
                    self._validate_backend(cached.template.graph)
        except Exception as failure:
            error = failure
        packet = (self.store.rank, self.version, phase, microbatches,
                  None if cached is None else cached.certified_version,
                  None if error is None else f"{type(error).__name__}: {error}",
                  offer, self._communication_concurrency, settings, coalescing_offer,
                  False if cached is None else cached.coalescing_resolved)
        packets: list[Any] = [None] * mesh.world_size
        dist.all_gather_object(packets, packet, group=control_group)
        if {item[0] for item in packets} != set(range(mesh.world_size)):
            raise ValueError("Plan selection did not receive every rank")
        errors = [f"rank {item[0]}: {item[5]}" for item in packets if item[5] is not None]
        if errors:
            raise RuntimeError("Distributed plan selection failed: " + "; ".join(errors)) from error
        if any(item[1:4] != packet[1:4] for item in packets):
            raise ValueError("Ranks selected different versions, phases or microbatch counts")
        if any(item[8] != settings for item in packets):
            raise ValueError("Ranks disagree on collective coalescing settings")
        if cached is None:
            raise RuntimeError("Missing training template after plan selection")
        modes = {item[7] for item in packets}
        if len(modes) != 1:
            raise ValueError("Ranks disagree on communication policy initialization")
        configuration_error = None
        initializing = self._communication_concurrency is None
        if initializing:
            self._communication_concurrency = all(item[6][0] for item in packets)
            self._communication_offer_snapshot = offer
            self._communication_reasons = tuple(
                f"rank {item[0]}: {item[6][1]}" for item in sorted(packets, key=lambda item: item[0])
                if not item[6][0]
            )
            configure = getattr(self.executor.backend, "configure_communication", None)
            try:
                if callable(configure):
                    configure(self.communicator.groups, concurrent=self._communication_concurrency)
            except Exception as failure:
                configuration_error = failure
        self._resolve_cached_communication(cached)
        configuration_error = self._resolve_cached_coalescing(
            cached, packets, control_group, error=configuration_error,
        )
        generations = {item[4] for item in packets}
        if (configuration_error is not None or initializing or cached.certified_version is None
                or None in generations or len(generations) != 1):
            self._certify_pipeline(cached.template, control_group, error=configuration_error)
            cached.certified_version = self.version

    def train_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, control_group: Any = None, phase: str = "default",
    ) -> StepResult:
        """Bind fresh inputs/version to a cached plan and execute a drained step.

        Distributed ranks agree on the selection before training work. Full
        graph exchange happens on cache misses or differing certification
        generations; matching cached plans use only the small control exchange.
        The first distributed call supplies a caller-owned Gloo control group.
        """
        if self._running:
            raise RuntimeError("TrainingEngine is not reentrant")
        self._running = True
        try:
            group_error = None
            if control_group is not None:
                if self._control_group is not None and control_group is not self._control_group:
                    group_error = ValueError("The control group must remain fixed for this engine")
                else:
                    self._control_group = control_group
            control_group = self._control_group
            mesh = self._mesh
            cached = None
            error = None
            microbatches = 0
            try:
                if group_error is not None:
                    raise group_error
                batches = tuple(batches)
                microbatches = len(batches)
                cached = self._cached_step(batches, loss_fn, loss_scale, phase)
                event = None
                if self.store.device.type == "cuda":
                    import torch
                    event = torch.cuda.current_stream(self.store.device).record_event()
                bindings = StepBindings(self.version, batches, loss_fn, loss_scale, event)
                if self.communicator is None or mesh is None:
                    # A legacy adapter without a world registry cannot certify
                    # cross-rank queue concurrency, so retain serial behavior.
                    if self.communicator is not None:
                        self._communication_concurrency = False
                        self._resolve_cached_communication(cached)
                    requested = cached.template.coalescing_settings[0]
                    self._coalescing_report = MappingProxyType({
                        "requested": requested, "selected": "off", "candidates": 0, "batches": 0,
                        "reasons": (() if requested == "off" else
                                    ("Collective batching requires a collectively certified communicator topology",)),
                    })
                    self._validate_backend(cached.template.graph)
            except Exception as failure:
                error = failure
            if self.communicator is not None and mesh is not None:
                if control_group is None:
                    raise ValueError("First distributed train_step requires a Gloo control_group for plan selection")
                self._select_distributed_plan(cached, phase, microbatches, control_group, error)
            if error is not None:
                raise error
            # Capability agreement may have replaced the optimistic template
            # with a serial plan. Bind only the certified, resolved structure.
            plan = replace(cached.template, graph=bind_step_graph(cached.template.graph, bindings))
            if self.communicator is not None:
                if mesh is None:
                    # Legacy communicator adapters have no world registry for
                    # joint plan selection. Preserve their fixed-manifest path.
                    if phase != "default":
                        raise ValueError("Distributed phases require an explicit communicator mesh")
                    if self._validated_manifest is None:
                        if control_group is None:
                            raise ValueError("First distributed train_step requires a Gloo control_group for plan preflight")
                        self.communicator.groups.preflight(plan.manifest, control_group=control_group)
                        self._validated_manifest = plan.manifest
                        self._validated_graph = self._graph_signature(plan)
                    elif (plan.manifest != self._validated_manifest
                          or self._graph_signature(plan) != self._validated_graph):
                        raise RuntimeError("Certified graph changed; a communicator mesh is required for plan switching")
                if any(task.fused is not None or task.coalesced or (plan.graph.communication_concurrency and task.communication_queue is not None)
                       for task in plan.graph.tasks.values()):
                    plan.graph.fused_certificate = plan.graph.execution_signature()
            execution = self.executor.run(plan.graph, outputs=(plan.result_id,))
            self.version += 1
            return StepResult(self.version, execution.outputs[plan.result_id], execution)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._running = False

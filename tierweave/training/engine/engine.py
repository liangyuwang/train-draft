"""TrainingEngine construction and one-step execution.

Navigation: __init__ establishes the single store, executor and registry owner;
train_step binds fresh inputs and executes a selected, certified template.
phases.py owns phase/admission rules; plans.py owns compilation/cache records;
communication.py owns collective preflight and policy resolution. Private
method groups share this instance; they do not create additional engines."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
import inspect
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence
from ..adapters.contracts import BlockPlan, Invocation
from ...core.fused import SchedulingPolicy
from ...core.communication import CommunicationCall, GroupSpec, ParallelLayout, as_parallel_topology
from ...core.pipeline_layout import PipelineLayout
from ...core.step_context import Scalar
from ...runtime.distributed import Communicator
from ...runtime.executor import Executor
from ...runtime.backends.device import device_operations_for
from ..state.store import ParameterStore
from ..compilation.updates import RejectedGradientStatistics, describe_local_buckets
from ..compilation.joint import normalize_block_plans
from ..compilation.contracts import Microbatch, StepResult
from ..policy.config import EngineConfig
from ..policy.contracts import cpu_optimizer_inputs
from ..policy.step_behavior import StepBehavior
from ..pipeline.config import PipelineConfig
from ..compilation.validation import matches_block_plans, validate_bucket_layout
from ..policy.precision import resolve_invocation_precision
from ..optimizers import get_optimizer
from ..optimizers.runtime import OptimizerRuntimeAdmission, logical_shape
from ..compilation.bindings import StepBindings, bind_step_graph
from ...runtime.weights import Residency
from .phases import _Phase, _PhaseOperations
from .plans import _CachedStep, _PlanOperations
from .communication import _CommunicationOperations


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


class TrainingEngine(_PhaseOperations, _PlanOperations, _CommunicationOperations):
    """A usable reference engine, with no model-size or architecture defaults.

    ``loss_fn(output, target)`` returns one scalar. ``loss_scale`` is explicit:
    for token-sum loss, pass 1/global_valid_tokens; reductions use SUM. Never
    divide expert gradients by their smaller replication group a second time.

    Distributed runs provide a global ``parameter_order`` (including keys not
    resident on this rank), and a group name for every local parameter. All
    participants must agree on that order and ownership. Pass an explicit
    world-sized Gloo control group to the first distributed ``train_step``;
    the engine certifies the combined rank graphs before issuing training work.
    Whole-bucket stores keep complete optimizer units. Sliced stores declare
    their optimizer regions separately from the replicated compute weights.

    FunctionalBlock may recompute or retain its autograd graph. Retain blocks
    share fixed-version streamed weight storage independent of prefetch slots.
    The adapter accepts pure single-Tensor blocks, without tracing Python models.
    Communicating adapters supply a complete rank-indexed BlockPlan registry
    and SchedulingPolicy; their whole F/B protocols join the same joint plan.
    ``behavior`` declares default runtime controls and fixed phase choices;
    each execution binds a fresh immutable StepContext to the selected graph.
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
        behavior: StepBehavior | None = None,
        _whole_owner_group: str | None = None,
    ) -> None:
        if type(plan_cache_size) is not int or plan_cache_size < 1:
            raise ValueError("plan_cache_size must be a positive integer")
        if behavior is not None and not isinstance(behavior, StepBehavior):
            raise TypeError("behavior must be a StepBehavior or None")
        self.behavior = StepBehavior() if behavior is None else behavior
        if not invocations or len({call.id for call in invocations}) != len(invocations):
            raise ValueError("Invocations must have unique ids and cannot be empty")
        referenced = {key for call in invocations for key in call.block.parameter_keys}
        if not referenced:
            raise ValueError("TrainingEngine needs at least one registered trainable parameter")
        if referenced != set(store.entries):
            raise ValueError("Store keys must exactly match the invocations' unique parameter keys")
        self.store = store
        self._record_external_event = device_operations_for(store).record_external_event
        self.optimizer_plan = getattr(getattr(store, "layout_plan", None), "optimizer_plan", None)
        self._optimizer_runtime = OptimizerRuntimeAdmission()
        self._optimizer_shards = ({} if self.optimizer_plan is None else
                                 self.optimizer_plan.parameter_shards_by_rank.get(store.rank, {}))
        self.invocations = resolve_invocation_precision(
            invocations, {key: entry.spec for key, entry in store.entries.items()}, rank=store.rank,
            optimizer_shards=self._optimizer_shards,
        )
        self._validate_parameter_layouts(self.invocations)
        sharded = getattr(store, "weight_partition", None) == "sharded"
        self._local_block_plans = tuple(call.sharded_plan if sharded else call.plan for call in self.invocations)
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
             getattr(entry.spec, "grad_storage_dtype", "float32"),
             getattr(entry.spec, "effective_gradient_reduction_device", entry.spec.gradient_residency))
            for key, entry in sorted(store.entries.items()))
        if communicator is not None and self.layout_plan is None and any(
            getattr(entry.spec, "master_weight_residency", "cpu") != "cpu"
            or getattr(entry.spec, "optimizer_state_residency", "cpu") != "cpu"
            or getattr(entry.spec, "grad_storage_dtype", "float32") != "float32"
            or getattr(entry.spec, "host_gradient_reduction", False)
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
        self._whole_owner_group = _whole_owner_group
        sliced = getattr(store, "sliced_plan", None)
        if sliced is not None and _whole_owner_group is not None:
            raise ValueError("Whole-owner transfer cannot use sliced optimizer storage")
        if sliced is not None or _whole_owner_group is not None:
            if mesh is None or self.layout_plan is None:
                raise ValueError("Shard transfer requires a communicator and bucket layout")
            if sliced is not None and sliced.weight_partition == "sharded" and mesh.pp_degree != 1:
                raise ValueError("FSDP requires a single logical stage without PP or VPP")
            if _whole_owner_group is not None:
                if not isinstance(_whole_owner_group, str) or not _whole_owner_group:
                    raise ValueError("Whole-owner transfer requires a named group")
                if mesh.pp_degree != 1 or (pipeline is not None and pipeline.virtual_chunks != 1):
                    raise ValueError("Whole-owner transfer requires a single stage without PP or VPP")
            if pipeline is None:
                if mesh.pp_degree != 1:
                    raise ValueError("Sliced pipeline training requires an explicit PipelineConfig")
                # Always certify the transfer, statistics and commit fence in one joint plan.
                pipeline = PipelineConfig((), self.layout_plan.placements)
                self.pipeline = pipeline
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
        if sliced is not None and sliced.weight_partition == "sharded":
            if self._pipeline_layout.logical_stages != 1:
                raise ValueError("FSDP requires a single logical stage without PP or VPP")
        self.parameter_groups = MappingProxyType(dict(parameter_groups or {}))
        self._owned_parameter_groups = self.parameter_groups
        self._parameter_groups_signature = tuple(self.parameter_groups.items())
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
        parameter_replica_specs = {}
        for key in self.keys:
            spec = store.entries[key].spec
            if communicator is None:
                if spec.owner_rank != store.rank:
                    raise ValueError("Remote optimizer owners require a communicator")
                group = GroupSpec(f"local-replica/{store.rank}", "replica", (store.rank,))
            else:
                if key not in self.parameter_groups:
                    raise ValueError(f"Missing reduction/publication group for {key}")
                group, _ = communicator.groups.resolve(self.parameter_groups[key])
                if spec.owner_rank not in group.ranks or store.rank not in group.ranks:
                    raise ValueError("Owner and replica must both belong to the parameter group")
            parameter_replica_specs[key] = group
            managed = self.optimizer_plan is not None and key in self.optimizer_plan.tasks_by_key
            if (sliced is not None or spec.owner_rank == store.rank) and not managed:
                plan = get_optimizer(spec.optimizer).plan(logical_shape(store.entries[key]), spec.optimizer)
                plan.validate_execution(store.device.type, cpu_offload=cpu_optimizer_inputs(spec))
        if self.optimizer_plan is not None:
            if self.optimizer_plan.groups and communicator is None:
                raise ValueError("Distributed optimizer tasks require a communicator")
            for group in self.optimizer_plan.groups:
                if store.rank in group.ranks and communicator.groups.resolve(group.name)[0] != group:
                    raise ValueError("Distributed optimizer communication group differs from its plan")
            for task in self.optimizer_plan.tasks_by_host.get(store.rank, ()):
                task.math_plan.validate_execution(store.device.type)
        self._parameter_replica_specs = MappingProxyType(parameter_replica_specs)
        self._validate_parameter_replication(self.invocations)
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
            self.behavior,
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
        retained_bytes = self._retained_weight_bytes()
        if (self.config.max_retained_bytes is not None
                and retained_bytes > self.config.max_retained_bytes):
            source = "sharded" if sliced is not None and sliced.weight_partition == "sharded" else "streamed"
            raise ValueError(f"Retained {source} weights exceed max_retained_bytes before activation storage")
        if hasattr(store, "_install_buffer_plan"):
            store._install_buffer_plan(self._prepared_buffer_plan(), self.retained_keys)
        elif hasattr(store, "configure_slots"):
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

    def train_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, control_group: Any = None, phase: str = "default",
        controls: Mapping[str, Scalar] | None = None,
    ) -> StepResult:
        """Bind fresh inputs/version to a cached plan and execute a drained step.

        Distributed ranks agree on the selection before training work. Full
        graph exchange happens on cache misses or differing certification
        generations; matching cached plans use only the small control exchange.
        The first distributed call supplies a caller-owned Gloo control group.
        ``controls`` supplies only declared scalar values. All ranks agree on
        their resolved values and schema, including on a template cache hit.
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
            behavior_signature = ()
            try:
                if group_error is not None:
                    raise group_error
                batches = tuple(batches)
                microbatches = len(batches)
                step_context = self._resolve_step_context(phase, controls)
                behavior_signature = (self._phases[phase].behavior.signature, step_context.signature)
                optimizer_configs = self._optimizer_runtime.resolve(
                    self.store.entries, self.optimizer_plan, step_context)
                cached = self._cached_step(batches, loss_fn, loss_scale, phase)
                event = self._record_external_event() if self._record_external_event is not None else None
                bindings = StepBindings(self.version, batches, loss_fn, loss_scale, event, step_context,
                                        optimizer_configs)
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
                self._select_distributed_plan(cached, phase, microbatches, control_group, error,
                                              behavior_signature=behavior_signature)
            if error is not None:
                raise error
            if self.layout_plan is not None and self._phases[phase].behavior.update_parameters:
                self.store.prepare_optimizer_artifacts(step_context)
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
                fused, coalesced, queues, _ = plan.graph.execution_features()
                if fused or coalesced or (plan.graph.communication_concurrency and queues):
                    plan.graph.fused_certificate = plan.graph.execution_signature()
            try:
                execution = self.executor.run(plan.graph, outputs=(plan.result_id,))
            except BaseException as error:
                try:
                    self.store.abort_cpu_optimizer_work(bindings, self.executor.backend,
                        globally_rejected=isinstance(error, RejectedGradientStatistics))
                except BaseException as cleanup_error:
                    if cleanup_error is not error:
                        raise error from cleanup_error
                raise
            self.version += 1
            return StepResult(self.version, execution.outputs[plan.result_id], execution)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._running = False

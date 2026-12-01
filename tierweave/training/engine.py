"""One training graph for resident/streamed parameters, PP, DP and CPU updates."""
from __future__ import annotations

from dataclasses import dataclass, replace
import inspect
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..core.blocks import BlockPlan, Invocation
from ..core.fused import SchedulingPolicy
from ..core.communication import CommunicationCall
from ..runtime.distributed import Communicator
from ..core.graph import Lane, Task, TaskContext, TaskGraph
from ..runtime.executor import Executor, ExecutionResult
from .state import ParameterStore
from .lowering import FunctionalStageLowerer
from .updates import UpdateGraphBuilder, describe_local_buckets
from ..core.tensors import TensorSpec
from .pipeline import PipelineGraphBuilder, PipelineGraphPlan
from ..core.parameters import ParameterPlacement
from ..compiler.validation import describe_rank_graph, validate_joint_graphs
from .joint_schedule import JointCommunicationPlan, normalize_block_plans, plan_joint_communication
from .options import engine_option_default, validate_engine_options
from .buffers import buffer_slot_bytes, buffer_slot_layouts
from .schedules import make_1f1b_schedule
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
class Microbatch:
    input: Any
    target: Any = None


@dataclass(frozen=True)
class EngineConfig:
    prefetch_depth: int = engine_option_default("prefetch_depth")
    optimizer_window: int = engine_option_default("optimizer_window")
    check_finite: bool = engine_option_default("check_finite")
    max_grad_norm: float | None = engine_option_default("max_grad_norm")
    max_retained_bytes: int | None = engine_option_default("max_retained_bytes")
    grad_transfer_window: int = engine_option_default("grad_transfer_window")

    def __post_init__(self) -> None:
        values = validate_engine_options({
            "prefetch_depth": self.prefetch_depth,
            "optimizer_window": self.optimizer_window,
            "check_finite": self.check_finite,
            "max_grad_norm": self.max_grad_norm,
            "max_retained_bytes": self.max_retained_bytes,
            "grad_transfer_window": self.grad_transfer_window,
        })
        for name, value in values.items():
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class PipelineConfig:
    """Global metadata shared by every rank; model modules remain stage-local.

    The registry contains every unique parameter, its one pipeline stage,
    actual replica group and complete-unit owner. Boundary shapes describe one
    local microbatch. Cross-stage shared parameter replication is rejected.
    """

    boundaries: tuple[TensorSpec, ...]
    parameters: tuple[ParameterPlacement, ...]
    gradient_boundaries: tuple[TensorSpec, ...] | None = None

    def __post_init__(self) -> None:
        boundaries = tuple(self.boundaries)
        parameters = tuple(self.parameters)
        gradients = tuple(self.gradient_boundaries) if self.gradient_boundaries is not None else boundaries
        if any(not isinstance(spec, TensorSpec) for spec in (*boundaries, *gradients)):
            raise TypeError("Pipeline boundaries must be TensorSpec values")
        if not parameters or any(not isinstance(spec, ParameterPlacement) for spec in parameters):
            raise ValueError("Pipeline parameters require a nonempty ParameterPlacement registry")
        if len({spec.key for spec in parameters}) != len(parameters):
            raise ValueError("Parameter registry keys must be unique across pipeline stages")
        if len(gradients) != len(boundaries) or any(a.shape != g.shape for a, g in zip(boundaries, gradients)):
            raise ValueError("Activation and gradient boundary shapes must match")
        if any(a.dtype != g.dtype for a, g in zip(boundaries, gradients)):
            raise ValueError(
                "Functional stages produce input gradients in the activation dtype; "
                "different wire dtypes require a custom StageGraphLowerer with explicit casts"
            )
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "gradient_boundaries", gradients)


@dataclass(frozen=True)
class CompiledStep:
    graph: TaskGraph
    result_id: str
    manifest: tuple[CommunicationCall, ...]
    pipeline_plan: PipelineGraphPlan | None = None
    joint_plan: JointCommunicationPlan | None = None
    certificate: tuple[Any, ...] = ()


@dataclass(frozen=True)
class StepResult:
    version: int
    # Sum of this rank's loss_fn outputs multiplied by the supplied loss_scale.
    local_loss: float
    execution: ExecutionResult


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
    ) -> None:
        if not invocations or len({call.id for call in invocations}) != len(invocations):
            raise ValueError("Invocations must have unique ids and cannot be empty")
        referenced = {key for call in invocations for key in call.block.parameter_keys}
        if not referenced:
            raise ValueError("TrainingEngine needs at least one registered trainable parameter")
        if referenced != set(store.entries):
            raise ValueError("Store keys must exactly match the invocations' unique parameter keys")
        self.store = store
        self.invocations = tuple(invocations)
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
        self._offload_signature = tuple(
            (key, entry.spec.residency.value, entry.spec.gradient_residency)
            for key, entry in sorted(store.entries.items()))
        if communicator is not None and any(entry.spec.gradient_residency == "cpu" for entry in store.entries.values()):
            if self.layout_plan is None:
                raise ValueError("Distributed CPU gradients require an explicit bucket layout with rank_hosts")
        if scheduling is not None and not isinstance(scheduling, SchedulingPolicy):
            raise TypeError("scheduling must be a SchedulingPolicy")
        self.scheduling = scheduling
        mesh = None if communicator is None else getattr(communicator.groups, "mesh", None)
        if block_plans is not None and mesh is None:
            raise ValueError("Block communication plans require an explicit communicator mesh")
        self._block_plans = None if block_plans is None else normalize_block_plans(mesh, block_plans)
        if self.block_plans is None and any(call.communication is not None for call in self.invocations):
            raise ValueError("Declared block communication requires global block_plans")
        if self.block_plans is not None and tuple(call.plan for call in self.invocations) != self.block_plans[store.rank]:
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
        elif communicator is not None and getattr(communicator.groups, "mesh", None) is not None:
            if communicator.groups.mesh.pp_degree != 1:
                raise ValueError("A multi-stage mesh requires PipelineConfig for integrated scheduling")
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
        versions = {entry.version for entry in store.entries.values()}
        if len(versions) != 1:
            raise ValueError("All local parameters must start at the same committed version")
        self.version = next(iter(versions))
        self._failed = False
        self._running = False
        self._validated_manifest: tuple[CommunicationCall, ...] | None = None
        self._validated_graph: Any = None
        self._validated_certificate: tuple[Any, ...] | None = None
        if pipeline is not None:
            self._validate_pipeline_registry()
        if self.layout_plan is not None:
            layout_groups = {group.name: group for group in self.layout_plan.groups}
            mesh = None if communicator is None else getattr(communicator.groups, "mesh", None)
            if mesh is not None:
                for bucket in self.layout_plan.buckets:
                    if (bucket.stage >= mesh.pp_degree or any(
                            mesh.coordinates(rank)[1] != bucket.stage
                            for rank in layout_groups[bucket.group].ranks)):
                        raise ValueError("Bucket layout stage differs from the communicator mesh")
            for bucket in self.buckets:
                declared = layout_groups[bucket.group]
                if communicator is None and len(declared.ranks) != 1:
                    raise ValueError("Multi-rank bucket replicas require a communicator")
                if communicator is not None:
                    actual, _ = communicator.groups.resolve(bucket.group)
                    if actual.ranks != declared.ranks:
                        raise ValueError("Bucket layout replica membership differs from the communicator")
            expected = {placement.key: placement for placement in self.layout_plan.placements}
            for key in self.keys:
                placement = expected[key]
                entry = store.entries[key]
                if (placement.owner_rank != entry.spec.owner_rank or placement.dtype != entry.spec.dtype
                        or placement.shape != tuple(entry.backing.shape)
                        or self.parameter_groups.get(key, placement.group) != placement.group
                        or self.layout_plan.bucket_for_parameter(key).gradient_residency != entry.spec.gradient_residency):
                    raise ValueError(f"Local parameter metadata differs from its bucket layout: {key}")
        self._validate_staging_budget()
        if (self.config.max_retained_bytes is not None
                and self.retained_memory(1)["retained_weight_bytes"] > self.config.max_retained_bytes):
            raise ValueError("Retained streamed weights exceed max_retained_bytes before activation storage")
        if hasattr(store, "configure_slots"):
            store.configure_slots(self.config.prefetch_depth, self.config.optimizer_window,
                                  invocation_keys=tuple(call.block.parameter_keys for call in self.invocations),
                                  retained_keys=self.retained_keys, grad_transfer_window=self.config.grad_transfer_window)

    @property
    def block_plans(self) -> Mapping[int, tuple[BlockPlan, ...]] | None:
        return self._block_plans

    def slot_layouts(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """The same pure slot-capacity description used by ParameterStore."""
        parameters = {
            key: (entry.backing.numel(), entry.spec.dtype, entry.spec.residency.value,
                  tuple(entry.optimizer_state)) for key, entry in self.store.entries.items()
        }
        return buffer_slot_layouts(
            parameters, self.buckets, self.store.rank, self.config.prefetch_depth,
            self.config.optimizer_window, tuple(call.block.parameter_keys for call in self.invocations),
            retained_keys=self.retained_keys,
            gradient_residencies={key: entry.spec.gradient_residency for key, entry in self.store.entries.items()},
            grad_transfer_window=self.config.grad_transfer_window,
        )

    def retained_memory(self, microbatches: int) -> dict[str, Any]:
        """Declared saved-forward storage plus exact cached-weight capacity.

        Saved-state bytes are caller-supplied per-invocation bounds. Unknown
        declarations remain unknown; this is not a total device-memory budget.
        """
        if isinstance(microbatches, bool) or not isinstance(microbatches, int) or microbatches < 1:
            raise ValueError("microbatches must be a positive integer")
        live = 1
        if self.pipeline is not None:
            mesh = self.communicator.groups.mesh
            stage = mesh.coordinates(self.store.rank)[1]
            live = make_1f1b_schedule(mesh.pp_degree, microbatches).max_live_microbatches(stage)
        weights = sum(self.store.entries[key].backing.numel() * self.store.entries[key].backing.element_size()
                      for key in self.retained_keys)
        declared = tuple(call.activation_bytes for call in self.invocations)
        saved = None if any(value is None for value in declared) else live * sum(declared)
        return {
            "max_live_microbatches": live,
            "retained_weight_bytes": weights,
            "saved_activation_bytes": saved,
            "required_retained_bytes": None if saved is None else weights + saved,
            "max_retained_bytes": self.config.max_retained_bytes,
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
        mesh = self.communicator.groups.mesh
        _, stage, _ = mesh.coordinates(self.store.rank)
        if len(self.pipeline.boundaries) != mesh.pp_degree - 1:
            raise ValueError("Boundary count must equal PP degree minus one")
        groups = {spec.name: spec for spec in mesh.groups()}
        expected = set()
        for placement in self.pipeline.parameters:
            group = groups.get(placement.group)
            if group is None or placement.owner_rank not in group.ranks:
                raise ValueError(f"Invalid replica group or owner for {placement.key}")
            if placement.stage >= mesh.pp_degree or any(mesh.coordinates(rank)[1] != placement.stage for rank in group.ranks):
                raise ValueError(f"Parameter {placement.key} spans pipeline stages")
            if self.store.rank not in group.ranks:
                continue
            expected.add(placement.key)
            if placement.stage != stage or placement.key not in self.store.entries:
                raise ValueError(f"Missing local parameter {placement.key} for its assigned stage")
            entry = self.store.entries[placement.key]
            if (tuple(entry.backing.shape) != placement.shape or entry.spec.dtype != placement.dtype
                    or entry.spec.owner_rank != placement.owner_rank
                    or self.parameter_groups[placement.key] != placement.group):
                raise ValueError(f"Local parameter metadata differs from the registry: {placement.key}")
        if expected != set(self.store.entries):
            raise ValueError("Local store must contain exactly this rank's registered parameter replicas")
        if set(self.parameter_order) != {spec.key for spec in self.pipeline.parameters}:
            raise ValueError("Parameter order must cover the global pipeline registry exactly")

    def compile_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, capture_external_stream: bool = True,
    ) -> CompiledStep:
        """Compile one integrated DAG; no tensor kernels or communication run.

        CUDA execution captures the caller's current stream by default. Metadata
        preview passes ``capture_external_stream=False`` to avoid touching any
        device. Such preview graphs are descriptions, not executable artifacts.
        """
        if not isinstance(capture_external_stream, bool):
            raise TypeError("capture_external_stream must be a bool")
        if (not batches or isinstance(loss_scale, bool) or not isinstance(loss_scale, (int, float))
                or not math.isfinite(loss_scale) or loss_scale <= 0):
            raise ValueError("Nonempty microbatches and a positive finite loss_scale are required")
        if self._failed:
            raise RuntimeError("Engine failed; recreate it and restore a drained checkpoint")
        if tuple((call.id, getattr(call.block, "activation_policy", "recompute"), call.activation_bytes)
                 for call in self.invocations) != self._activation_signature:
            raise ValueError("Activation policies changed; rebuild the engine and its storage collectively")
        if tuple(call.plan for call in self.invocations) != self._local_block_plans:
            raise ValueError("Block communication changed; rebuild and certify the engine collectively")
        if tuple((key, entry.spec.residency.value, entry.spec.gradient_residency)
                 for key, entry in sorted(self.store.entries.items())) != self._offload_signature:
            raise ValueError("Offload placement changed; rebuild the layout, storage and engine collectively")
        memory = self.retained_memory(len(batches))
        if self.config.max_retained_bytes is not None:
            required = memory["required_retained_bytes"]
            if required is None:
                raise ValueError("max_retained_bytes requires activation_bytes for every invocation")
            if required > self.config.max_retained_bytes:
                raise ValueError(f"Saved activations and retained weights require {required} bytes; "
                                 "increase max_retained_bytes or change block policies")
        stage = 0
        stages = 1
        if self.pipeline is not None:
            mesh = self.communicator.groups.mesh
            _, stage, _ = mesh.coordinates(self.store.rank)
            stages = mesh.pp_degree
        if stage == stages - 1 and not callable(loss_fn):
            raise ValueError("The last stage requires loss_fn")
        if stage != stages - 1 and loss_fn is not None:
            raise ValueError("Only the last pipeline stage may define loss_fn")
        version = self.version
        prefix = f"step{version}"
        lowerer = FunctionalStageLowerer(
            self.store, self.invocations, batches, version=version,
            prefetch_depth=self.config.prefetch_depth, loss_fn=loss_fn, loss_scale=loss_scale,
            capture_external_stream=capture_external_stream,
            retained_keys=self.retained_keys,
            grad_transfer_window=self.config.grad_transfer_window,
        )
        pipeline_plan = None
        joint_plan = None
        distributed_mesh = (None if self.communicator is None
                            else getattr(self.communicator.groups, "mesh", None))
        certificate: tuple[Any, ...] = (() if self.layout_plan is None and distributed_mesh is None else (
            None if self.layout_plan is None else self.layout_plan.signature, self.parameter_order, len(batches),
            self.config.check_finite, self.config.max_grad_norm, self._block_signature,
        ))
        if self.pipeline is None:
            graph = TaskGraph(scheduling=self.scheduling)
            lowerer.setup(graph)
            previous = lowerer.begin_id
            input_ready = lowerer.begin_id
            for microbatch in range(len(batches)):
                input_id = f"{prefix}/mb{microbatch}/input"
                forward_id = f"{prefix}/mb{microbatch}/forward"
                gradient_id = f"{prefix}/mb{microbatch}/output_gradient"
                backward_id = f"{prefix}/mb{microbatch}/backward"
                lowerer.input(graph, input_id, microbatch, (input_ready,))
                lowerer.forward(graph, forward_id, microbatch, input_id, (input_id, previous))
                lowerer.loss_gradient(graph, gradient_id, microbatch, forward_id)
                previous = lowerer.backward(graph, backward_id, microbatch, gradient_id, (forward_id, gradient_id))
                input_ready = lowerer.first_forward_ids[microbatch]
            communication_orders = None
        else:
            builder = PipelineGraphBuilder(
                mesh, self.store.rank, self.pipeline.boundaries, self.communicator,
                gradient_boundaries=self.pipeline.gradient_boundaries,
            )
            pipeline_plan = builder.build(len(batches), lowerer=lowerer, synchronize_step=False)
            joint_plan = plan_joint_communication(
                mesh, pipeline_plan, self.pipeline.parameters, microbatches=len(batches),
                parameter_order=self.parameter_order,
                statistics=self.config.check_finite or self.config.max_grad_norm is not None,
                buckets=self.layout_plan.buckets if self.layout_plan is not None else None,
                block_plans=self.block_plans,
            )
            graph = TaskGraph(scheduling=self.scheduling)
            for task in pipeline_plan.graph.tasks.values():
                if task.communication_order is not None:
                    task = replace(task, communication_order=joint_plan.pp_orders[task.communication_order])
                graph.add(task)
            communication_orders = joint_plan.update_orders
            certificate = (
                mesh, self.pipeline, self.parameter_order, len(batches),
                self.config.check_finite, self.config.max_grad_norm,
                None if self.layout_plan is None else self.layout_plan.signature,
                self._block_signature,
            )
        block_calls = (lowerer.bind_communication(graph, joint_plan.block_orders)
                       if self.block_plans is not None and joint_plan is not None else ())
        publication_readers = tuple(lowerer.retained_reader_releases)
        if self.store.device.type == "cpu" and any(
                entry.spec.residency is Residency.RESIDENT for entry in self.store.entries.values()):
            # CPU backend workers can interleave publication with another
            # block's recompute/autograd action on the same resident arena.
            publication_readers = tuple(task for readers in lowerer.reader_releases.values() for task in readers)
        updates = UpdateGraphBuilder(
            self.store, self.keys, self.parameter_order, self.config, self.communicator,
            self.parameter_groups, version, prefix=prefix, communication_orders=communication_orders,
        ).build(graph, begin_id=lowerer.begin_id, last_backward=lowerer.last_backward,
                reader_releases=lowerer.reader_releases,
                # Disjoint parameter views may share one PyTorch version
                # counter through a resident arena. Finish all retained graphs
                # before any publication mutates such storage.
                commit_dependencies=publication_readers)
        final_dependencies = (*updates.commits, *updates.cleanup, *lowerer.cleanup)
        manifest = updates.manifest
        if pipeline_plan is not None and joint_plan is not None:
            final_dependencies += (pipeline_plan.completion_id,)
            fence_id = f"{prefix}/commit_fence"

            def commit_fence(ctx: TaskContext) -> Any:
                torch = ctx.backend.torch
                ready = torch.ones((1,), dtype=torch.float32, device=self.store.device)
                return self.communicator.all_reduce(ctx, ready, group="world")

            graph.add(Task(fence_id, Lane.COMM, commit_fence,
                           tuple(dict.fromkeys(final_dependencies)), communication_order=joint_plan.commit_order))
            final_dependencies = (fence_id,)
            pp_calls = tuple(replace(call, order=joint_plan.pp_orders[call.order])
                             for call in pipeline_plan.manifests[self.store.rank])
            manifest = tuple(sorted((*pp_calls, *block_calls, *updates.manifest,
                CommunicationCall(joint_plan.commit_order, "world", "all_reduce_sum", (1,), "float32")),
                key=lambda call: call.order))
            if manifest != joint_plan.manifests[self.store.rank]:
                raise ValueError("Lowered communication differs from the global joint plan")

        def summarize(ctx: TaskContext) -> float:
            device_pool = getattr(getattr(self.store, "weights", None), "device_pool", None)
            if (self.store.pool.used_bytes or getattr(self.store.pool, "active_leases", 0)
                    or (device_pool is not None and (device_pool.used_bytes or device_pool.active_leases))
                    or any(entry.active_leases for entry in self.store.entries.values())):
                raise RuntimeError("Step ended with outstanding parameter or staging leases")
            if any(entry.version != version + 1 for entry in self.store.entries.values()):
                raise RuntimeError("Step ended before every local parameter publication committed")
            return sum(float(ctx.get(source).item()) for source in lowerer.loss_copies)

        result_id = f"{prefix}/result"
        graph.add(Task(result_id, Lane.CPU, summarize,
                       tuple(dict.fromkeys((*final_dependencies, *lowerer.loss_copies)))))
        graph.validate()
        return CompiledStep(graph, result_id, tuple(sorted(manifest, key=lambda call: call.order)),
                            pipeline_plan, joint_plan, certificate)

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
                          dict(description.launch_dependencies), dict(description.fused_tasks),
                          description.scheduling, self.slot_layouts(), self._activation_signature,
                          self.retained_keys, self.config.max_retained_bytes, self._block_signature,
                          self._offload_signature))

    def _certify_pipeline(
        self, plan: CompiledStep | None, control_group: Any, *, error: Exception | None = None,
    ) -> None:
        """Exchange setup errors and certify graphs before any rank launches work."""
        import torch.distributed as dist

        mesh = self.communicator.groups.mesh
        if str(dist.get_backend(control_group)).lower() != "gloo" or dist.get_world_size(control_group) != mesh.world_size:
            raise ValueError("Distributed graph certification requires a world-sized Gloo control group")
        description = None
        try:
            if error is not None:
                raise error
            if plan is None:
                raise ValueError("Missing compiled training plan")
            description = describe_rank_graph(plan.graph)
            if any(task.fused is not None for task in plan.graph.tasks.values()):
                backend = self.executor.backend
                if not all(callable(getattr(backend, name, None)) for name in (
                        "validate_graph", "acquire_execution", "release_execution")):
                    raise ValueError("Block communication requires a validating backend with execution ownership")
                backend.validate_graph(plan.graph)
                policy = plan.graph.scheduling
                if (dict(policy.capacities) != dict(self.executor.capacities)
                        or policy.max_in_flight != self.executor.max_in_flight):
                    raise ValueError("Executor limits differ from the block communication scheduling policy")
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

    def train_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, control_group: Any = None,
    ) -> StepResult:
        """Execute one step; the first distributed call needs a control group.

        The immutable communication manifest is certified once, outside the
        steady-state path. Later plans must match it exactly. Changing topology,
        ownership, or signatures requires rebuilding/revalidating the engine
        collectively, rather than one rank silently entering a new preflight.
        """
        if self._running:
            raise RuntimeError("TrainingEngine is not reentrant")
        self._running = True
        try:
            try:
                plan = self.compile_step(batches, loss_fn, loss_scale=loss_scale)
            except Exception as error:
                # Match peers' initial certification exchange even if this
                # rank could not compile its local graph. Constructor/setup
                # failures before train_step remain the caller's responsibility.
                if (self.communicator is not None and self._validated_manifest is None
                        and getattr(self.communicator.groups, "mesh", None) is not None
                        and control_group is not None):
                    self._certify_pipeline(None, control_group, error=error)
                raise
            if self.communicator is not None:
                certify_graph = (plan.joint_plan is not None
                                 or getattr(self.communicator.groups, "mesh", None) is not None)
                if self._validated_manifest is None:
                    if control_group is None:
                        raise ValueError("First distributed train_step requires a Gloo control_group for plan preflight")
                    if certify_graph:
                        self._certify_pipeline(plan, control_group)
                        self._validated_graph = self._graph_signature(plan)
                        self._validated_certificate = plan.certificate
                    else:
                        self.communicator.groups.preflight(plan.manifest, control_group=control_group)
                    self._validated_manifest = plan.manifest
                elif plan.manifest != self._validated_manifest:
                    raise RuntimeError(
                        "Communication manifest changed after preflight; rebuild and validate "
                        "the engine collectively before issuing more distributed work"
                    )
                if certify_graph and (
                    plan.certificate != self._validated_certificate or self._graph_signature(plan) != self._validated_graph
                ):
                    raise RuntimeError("Certified pipeline graph changed; rebuild and certify collectively")
                if any(task.fused is not None for task in plan.graph.tasks.values()):
                    # First execution was jointly validated above. Subsequent
                    # steps must match its complete structure, ignoring only
                    # the advancing step prefix, before renewing this marker.
                    plan.graph.fused_certificate = plan.graph.execution_signature()
            execution = self.executor.run(plan.graph, outputs=(plan.result_id,))
            self.version += 1
            return StepResult(self.version, execution.outputs[plan.result_id], execution)
        except BaseException:
            self._failed = True
            raise
        finally:
            self._running = False

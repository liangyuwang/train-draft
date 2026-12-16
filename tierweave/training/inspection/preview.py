"""Describe the existing training compiler's graphs without tensor allocation.

This is an explicit metadata adapter for sequential functional blocks. It does
not trace a model or execute a block, optimizer, process group, or task graph.
The public result contains inspection data only, never executable task actions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections.abc import Sequence
import math
from types import MappingProxyType
from typing import Any, Mapping

from ...compiler.preview import ExecutionPlanPreview, describe_execution_plan
from ..adapters.contracts import BlockCommunication, BlockPlan, Invocation
from ...core.communication import ParallelLayout, ParallelMesh, ParallelTopology
from ...core.parameter_sharding import ParameterShard
from ...core.pipeline_layout import PipelineLayout
from ...core.graph import Lane
from ...core.fused import SchedulingPolicy
from ..state.ownership import ParameterPlacement
from ..state.layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketLayout, BucketLayoutPlan, ParameterRegion
from ..state.optimizer_buckets import cpu_adamw_split
from .field_map import TrainingFieldMap, resolve_field_shards
from ..optimizers.runtime import plain_optimizer_settings
from ..policy.contracts import AdapterPrecisionProfile, DEFAULT_GRAD_STORAGE_DTYPE, GRADIENT_ADD_DTYPE, GLOBAL_NORM_DTYPE, MASTER_WEIGHT_DTYPE, OPTIMIZER_ELEMENTWISE_DTYPE, OPTIMIZER_STATE_DTYPE, ParameterPrecision, ResolvedBlockPrecision, _GradientReductionPlacement, cpu_optimizer_inputs
from ...core.tensors import TensorSpec
from ...runtime.distributed import Communicator, ProcessGroups
from ...runtime.weights import DEFAULT_MAX_PINNED_BYTES, Residency
from ...runtime.backends.device import get_device_capabilities
from ...communication.backends.torch_distributed import default_group_backend
from ..policy.config import EngineConfig
from ..policy.optimizer import ResolvedOptimizerPolicy
from ..policy.step_behavior import StepBehavior
from ..compilation.contracts import Microbatch
from ..pipeline.config import PipelineConfig
from ..engine.engine import TrainingEngine
from ..optimizers import OptimizerConfig, OptimizerUnitLayout, get_optimizer
from ..state.sliced import HybridShardGroups, SlicedPlan, plan_optimizer_partition
from ..state.store import ParameterSpec
from ..state.buffers import TEMPORARY_DEVICE_SLOT_GROUPS, buffer_slot_bytes, sharded_weight_bytes
from ..policy.precision import resolve_invocation_precision
from ..pipeline.schedules import make_interleaved_1f1b_schedule
from ..compilation.validation import validate_optimizer_ownership



def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


def _tuple(values: Any, name: str) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    return tuple(values)


@dataclass(frozen=True)
class ParameterDescription(_GradientReductionPlacement):
    placement: ParameterPlacement
    residency: Residency = Residency.RESIDENT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    gradient_residency: str = "device"
    master_weight_residency: str = "cpu"
    optimizer_state_residency: str = "cpu"
    grad_storage_dtype: str = DEFAULT_GRAD_STORAGE_DTYPE
    gradient_reduction_device: str | None = None
    logical_shard: ParameterShard | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.placement, ParameterPlacement):
            raise TypeError("placement must be a ParameterPlacement")
        if self.logical_shard is not None:
            if not isinstance(self.logical_shard, ParameterShard):
                raise TypeError("logical_shard must be a ParameterShard")
            if self.logical_shard.local_shape != self.placement.shape:
                raise ValueError(f"Logical shard must match the local placement for {self.placement.key!r}")
        if not isinstance(self.residency, Residency):
            raise TypeError("residency must be a Residency value")
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")
        if self.gradient_residency not in {"device", "cpu"}:
            raise ValueError("gradient_residency must be device or cpu")
        get_optimizer(self.optimizer).plan(self.placement.shape, self.optimizer)
        ParameterSpec(self.placement.key, self.placement.owner_rank, self.residency,
                      self.optimizer, self.placement.dtype,
                      gradient_residency=self.gradient_residency,
                      master_weight_residency=self.master_weight_residency,
                      optimizer_state_residency=self.optimizer_state_residency,
                      grad_storage_dtype=self.grad_storage_dtype, gradient_reduction_device=self.gradient_reduction_device)


@dataclass(frozen=True)
class InvocationDescription:
    """One local invocation; repeated invocations may share parameter keys.

    Aliases inside one block use one unique key. Duration fields are optional
    supplied estimates, not timings inferred from parameter shapes.
    """

    id: str
    parameter_keys: tuple[str, ...]
    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    activation_policy: str = "recompute"
    activation_bytes: int | None = None
    communication: BlockCommunication | None = None
    precision: ResolvedBlockPrecision | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Invocation id must be a nonempty string")
        if self.activation_policy not in ("recompute", "retain"):
            raise ValueError("activation_policy must be 'recompute' or 'retain'")
        if self.activation_bytes is not None:
            _integer(self.activation_bytes, "activation_bytes")
        BlockPlan(self.id, self.activation_policy, self.communication, self.precision)
        keys = _tuple(self.parameter_keys, "parameter_keys")
        if any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("Parameter keys must be nonempty strings")
        if len(set(keys)) != len(keys):
            raise ValueError("Aliases inside an invocation must use one unique parameter key")
        for name in ("forward_seconds", "backward_seconds"):
            duration = getattr(self, name)
            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ValueError("Invocation duration estimates must be finite and nonnegative")
            try:
                seconds = float(duration)
            except OverflowError as error:
                raise ValueError("Invocation duration estimates must be finite and nonnegative") from error
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError("Invocation duration estimates must be finite and nonnegative")
            object.__setattr__(self, name, seconds)
        object.__setattr__(self, "parameter_keys", keys)


@dataclass(frozen=True)
class RankDescription:
    rank: int
    invocations: tuple[InvocationDescription, ...]

    def __post_init__(self) -> None:
        _integer(self.rank, "rank")
        invocations = _tuple(self.invocations, "invocations")
        if not invocations or any(not isinstance(call, InvocationDescription) for call in invocations):
            raise ValueError("Each rank requires nonempty InvocationDescription entries")
        if len({call.id for call in invocations}) != len(invocations):
            raise ValueError("Invocation ids must be unique within a rank")
        object.__setattr__(self, "invocations", invocations)


@dataclass(frozen=True)
class TrainingDescription:
    """A complete, explicit model-placement description for the current adapter.

    Boundary shapes describe one microbatch. Every rank has a nonempty local
    functional stage; every registered replica is used there. Cross-stage ties,
    tensor structures beyond one boundary tensor, and expert routing require
    other explicit graph lowerers and are not inferred by this description.
    Nondefault master/state placement or gradient dtype requires an explicit
    layout_plan, except for the single-rank local CPU-gradient path.
    """

    mesh: ParallelLayout
    parameters: tuple[ParameterDescription, ...]
    ranks: tuple[RankDescription, ...]
    boundaries: tuple[TensorSpec, ...]
    microbatches: int = 1
    gradient_boundaries: tuple[TensorSpec, ...] | None = None
    parameter_order: tuple[str, ...] | None = None
    device_type: str = "cuda"
    layout_plan: BucketLayoutPlan | None = None
    scheduling: SchedulingPolicy | None = None
    virtual_chunks: int | None = None
    chunks: tuple[tuple[tuple[str, ...], ...], ...] = ()
    pipeline_layout: PipelineLayout | None = None
    stage_costs: tuple[tuple[float, float], ...] = ()
    optimizer_policy: ResolvedOptimizerPolicy | None = None
    behavior: StepBehavior | None = None
    include_field_map: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, (ParallelMesh, ParallelTopology)):
            raise TypeError("mesh must be a ParallelTopology or ParallelMesh")
        if self.behavior is not None and not isinstance(self.behavior, StepBehavior):
            raise TypeError("behavior must be a StepBehavior or None")
        if self.scheduling is not None and not isinstance(self.scheduling, SchedulingPolicy):
            raise TypeError("scheduling must be a SchedulingPolicy or None")
        _integer(self.microbatches, "microbatches", positive=True)
        get_device_capabilities(self.device_type)
        parameters = _tuple(self.parameters, "parameters")
        ranks = _tuple(self.ranks, "ranks")
        boundaries = _tuple(self.boundaries, "boundaries")
        gradients = (_tuple(self.gradient_boundaries, "gradient_boundaries")
                     if self.gradient_boundaries is not None else boundaries)
        if not parameters or any(not isinstance(item, ParameterDescription) for item in parameters):
            raise ValueError("parameters must contain nonempty ParameterDescription entries")
        if type(self.include_field_map) is not bool:
            raise TypeError("include_field_map must be a bool")
        if self.include_field_map and self.layout_plan is None:
            raise ValueError("Field inspection requires layout_plan (BucketLayoutPlan)")
        placements = tuple(item.placement for item in parameters)
        if self.layout_plan is None and any(placement.optimizer_owners for placement in placements):
            raise ValueError("Explicit optimizer ownership requires layout_plan (BucketLayoutPlan)")
        pipeline = PipelineConfig(boundaries, placements, gradients, self.virtual_chunks, self.chunks,
                                  layout=self.pipeline_layout, stage_costs=self.stage_costs)
        layout = pipeline.resolve_layout(self.mesh)
        object.__setattr__(self, "virtual_chunks", pipeline.virtual_chunks)
        object.__setattr__(self, "chunks", pipeline.chunks)
        object.__setattr__(self, "stage_costs", pipeline.stage_costs)
        if any(not isinstance(item, RankDescription) for item in ranks):
            raise TypeError("ranks must contain RankDescription values")
        if len(ranks) != self.mesh.world_size or {item.rank for item in ranks} != set(range(self.mesh.world_size)):
            raise ValueError("Describe every global rank exactly once")
        if any(call.communication is not None for rank in ranks for call in rank.invocations) and self.scheduling is None:
            raise ValueError("Block communication requires an explicit SchedulingPolicy")
        local_cpu = (self.mesh.world_size == 1 and self.virtual_chunks == 1
                     and any(parameter.effective_gradient_reduction_device == "cpu" for parameter in parameters)
                     and not any(call.communication is not None for rank in ranks for call in rank.invocations))
        if self.layout_plan is None and not local_cpu and any(
            parameter.master_weight_residency != "cpu" or parameter.optimizer_state_residency != "cpu"
            or parameter.grad_storage_dtype != "float32" or parameter.host_gradient_reduction for parameter in parameters
        ):
            raise ValueError("Nondefault component placement or gradient storage requires an explicit "
                             "layout_plan (BucketLayoutPlan) for pipeline previews")
        if self.layout_plan is not None:
            if not isinstance(self.layout_plan, BucketLayoutPlan):
                raise TypeError("layout_plan must be a BucketLayoutPlan")
            if any(rank in self.mesh.rank_hosts and self.mesh.rank_hosts[rank] != host
                   for rank, host in self.layout_plan.rank_hosts.items()):
                raise ValueError("Bucket layout and mesh disagree on physical host placement")
            planned = {placement.key: placement for placement in self.layout_plan.placements}
            if {placement.key: placement for placement in placements} != planned:
                raise ValueError("Parameter descriptions must match the bucket layout placements")
            plan_groups = {group.name: group for group in (
                *self.layout_plan.groups, *self.layout_plan.optimizer_groups,
            )}
            mesh_groups = {group.name: group for group in self.mesh.groups()}
            if any(mesh_groups.get(name) != group for name, group in plan_groups.items()):
                raise ValueError("Bucket layout groups differ from the training mesh")
            specifications = {spec.key: spec for spec in self.layout_plan.parameters}
            tasks_by_key = self.layout_plan.optimizer_plan.tasks_by_key if self.layout_plan.optimizer_plan else {}
            for parameter in parameters:
                spec = specifications[parameter.placement.key]
                tasks = tasks_by_key.get(spec.key, ())
                if any(task.optimizer != parameter.optimizer for task in tasks):
                    raise ValueError("Parameter description differs from the declared distributed optimizer")
                state_names = () if tasks else get_optimizer(parameter.optimizer).plan(
                    parameter.placement.shape, parameter.optimizer).state_names
                if (spec.residency != parameter.residency.value or set(spec.state_names) != set(state_names)
                        or spec.gradient_residency != parameter.gradient_residency
                        or spec.effective_gradient_reduction_device != parameter.effective_gradient_reduction_device
                        or spec.master_weight_residency != parameter.master_weight_residency
                        or spec.optimizer_state_residency != parameter.optimizer_state_residency
                        or spec.grad_storage_dtype != parameter.grad_storage_dtype):
                    raise ValueError("Bucket layout residency/state names or gradient storage differ from optimizer descriptions")
        make_interleaved_1f1b_schedule(self.mesh.pp_degree, self.microbatches, pipeline.virtual_chunks)
        if self.layout_plan is not None:
            layout.validate_hosted_stages(self.layout_plan.rank_stages)
        registry = {item.key: item for item in placements}
        groups = {group.name: group for group in self.mesh.groups()}
        expected = {rank: set() for rank in range(self.mesh.world_size)}
        for placement in placements:
            group = groups.get(placement.group)
            if group is None or placement.owner_rank not in group.ranks:
                raise ValueError(f"Invalid replica group or owner for {placement.key!r}")
            validate_optimizer_ownership(placement, groups)
            if any(not layout.hosts(rank, placement.stage) for rank in group.ranks):
                raise ValueError(f"Parameter {placement.key!r} cannot span pipeline stages")
            for rank in group.ranks:
                expected[rank].add(placement.key)
        for rank in ranks:
            used = {key for call in rank.invocations for key in call.parameter_keys}
            if not expected[rank.rank]:
                raise ValueError(f"Rank {rank.rank} has no parameters; empty training stages are unsupported")
            if used != expected[rank.rank]:
                missing, unexpected = expected[rank.rank] - used, used - expected[rank.rank]
                raise ValueError(f"Rank {rank.rank} parameter uses differ from its replicas: "
                                 f"missing={sorted(missing)}, unexpected={sorted(unexpected)}")
            layout.validate_invocations(rank.rank, tuple(call.id for call in rank.invocations))
            if layout.chunks:
                hosted = layout.invocation_stages(rank.rank)
                if any(registry[key].stage != hosted[call.id]
                       for call in rank.invocations for key in call.parameter_keys):
                    raise ValueError("Cross-chunk shared parameters are not supported")
        order = (_tuple(self.parameter_order, "parameter_order") if self.parameter_order is not None
                 else self.layout_plan.parameter_order if self.layout_plan is not None
                 else tuple(placement.key for placement in placements))
        if any(not isinstance(key, str) or not key for key in order):
            raise ValueError("Parameter order must contain nonempty string keys")
        if len(set(order)) != len(order) or set(order) != set(registry):
            raise ValueError("Parameter order must contain every global parameter key exactly once")
        if self.layout_plan is not None and order != self.layout_plan.parameter_order:
            raise ValueError("Parameter order must match the bucket layout order")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "ranks", tuple(sorted(ranks, key=lambda item: item.rank)))
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "gradient_boundaries", gradients)
        object.__setattr__(self, "parameter_order", order)


def _field_metadata(
    description: TrainingDescription, sliced: SlicedPlan | None,
) -> tuple[dict | None, TrainingFieldMap | None]:
    """Resolve coordinates once for policy checks and optional field inspection."""
    policy = description.optimizer_policy
    declared = {p.placement.key: p.logical_shard for p in description.parameters if p.logical_shard is not None}
    tasks = description.layout_plan.optimizer_plan if description.layout_plan is not None else None
    if policy is None and not declared and tasks is None and not description.include_field_map:
        return None, None
    if policy is not None and not isinstance(policy, ResolvedOptimizerPolicy):
        raise TypeError("optimizer_policy must be the result of resolve_optimizer_policy")
    fields = None
    if description.layout_plan is not None:
        mapping = TrainingFieldMap(description.layout_plan, declared)
        shards = mapping.logical_shards
        if description.include_field_map:
            fields = mapping
    else:
        definitions = {}
        for parameter in description.parameters:
            placement = parameter.placement
            states = get_optimizer(parameter.optimizer).plan(placement.shape, parameter.optimizer).state_names
            definitions[placement.key] = placement.shape, placement.dtype, states
        shards = resolve_field_shards(definitions, declared, None)
    names, direct_optimizers = {}, {}
    for parameter in description.parameters:
        key = parameter.placement.key
        shard = shards[key]
        name, shape = shard.key, shard.global_shape
        managed = tasks.tasks_by_key.get(key, ()) if tasks else ()
        layout = managed[0].unit_layout if managed else None
        if sliced is not None:
            layout = sliced.unit_layouts.get(key)
        if not managed and shard.is_sharded:
            previous = direct_optimizers.setdefault(name, parameter.optimizer)
            if previous != parameter.optimizer:
                raise ValueError(f"Conflicting optimizers for direct shards of {name!r} at storage key {key!r}")
            # Local matrix math or reductions would silently redefine the global unit.
            plan = get_optimizer(parameter.optimizer).plan(shape, parameter.optimizer)
            if any(phase.kind != "elementwise" for phase in plan.phases):
                raise ValueError(f"Split parameter {name!r} needs an optimizer task for storage key {key!r}")
        if policy is not None:
            choice = policy.assignments.get(name)
            if (choice is None or choice.parameter.shape != shape or choice.optimizer != parameter.optimizer
                    or choice.unit_layout != layout):
                raise ValueError(f"Optimizer policy for {name!r} disagrees with storage key {key!r}")
        names[key] = name
    if policy is None:
        return None, fields
    if set(names.values()) != policy.assignments.keys():
        raise ValueError("Optimizer policy contains logical parameters missing from this training description")
    return {**policy.to_dict(), "logical_names": names}, fields


@dataclass(frozen=True)
class _TensorMetadata:
    shape: tuple[int, ...]
    dtype: str

    def numel(self) -> int:
        return math.prod(self.shape)

    def element_size(self) -> int:
        return {"float16": 2, "bfloat16": 2, "float32": 4}[self.dtype]

    @property
    def nbytes(self) -> int:
        return self.numel() * self.element_size()


@dataclass(frozen=True)
class _DeviceMetadata:
    type: str


@dataclass(frozen=True)
class _PoolMetadata:
    capacity_bytes: int


@dataclass(frozen=True)
class _ParameterMetadata:
    spec: ParameterSpec
    logical_shape: tuple[int, ...]
    backing: _TensorMetadata | None
    gradient: _TensorMetadata
    optimizer_state: Mapping[str, _TensorMetadata]
    master: _TensorMetadata | None
    version: int = 0

    @property
    def gpu_weight(self) -> _TensorMetadata | None:
        return self.backing if self.spec.residency is Residency.RESIDENT else None


@dataclass(frozen=True)
class _StoreMetadata:
    rank: int
    device: _DeviceMetadata
    pool: _PoolMetadata
    entries: Mapping[str, _ParameterMetadata]
    buckets: Mapping[str, BucketLayout]
    bucket_order: tuple[str, ...]
    layout_plan: BucketLayoutPlan | None = None
    sliced_plan: SlicedPlan | None = None

    @property
    def weight_partition(self) -> str:
        return self.sliced_plan.weight_partition if self.sliced_plan is not None else "replicated"

    def optimizer_branches_disjoint(self, bucket: BucketLayout) -> bool:
        """The planned allocator assigns separate regions to distinct keys."""
        return all(plain_optimizer_settings(self.entries[key].spec.optimizer) for key in bucket.keys)

    def acquire_weights(self, keys: Sequence[str], version: int) -> Any:
        """Expose the same direct-reader capability as the runtime parameter store."""
        raise RuntimeError("Training previews must never acquire weights")


@dataclass(frozen=True)
class _BlockMetadata:
    parameter_keys: tuple[str, ...]
    activation_policy: str = "recompute"
    precision_profile: AdapterPrecisionProfile | None = None

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Metadata-only preview blocks cannot execute")

    def backward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Metadata-only preview blocks cannot execute")


class _NoExecution:
    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Training previews must never execute a graph")


def _loss_metadata(*args: Any) -> Any:
    raise RuntimeError("Training previews must never evaluate a loss")


def _parameter_precision_report(parameter: ParameterPrecision, device: str,
                                cpu_optimizer_keys: set[str], sharded: bool) -> dict[str, Any]:
    """Describe the implemented tensor paths without claiming kernel arithmetic."""
    location = lambda residency: "cpu" if residency == "cpu" else device
    cpu_optimizer = parameter.key in cpu_optimizer_keys
    candidate_device = "cpu" if cpu_optimizer else device
    roles = {
        "weight": {
            "storage": {"dtype": parameter.weight_dtype, "device": device,
                        "residency": parameter.weight_residency},
            "backing": {"dtype": parameter.weight_dtype, "device": "cpu"},
            "math": {"tensor_dtype": "adapter_defined", "device": device},
            "communication": {"publication_wire_dtype": parameter.weight_dtype},
            "control": "configurable_storage_adapter_owned_math",
        },
        "gradient": {
            "storage": {"dtype": parameter.grad_storage_dtype,
                        "device": location(parameter.gradient_residency)},
            "math": {"add_dtype": GRADIENT_ADD_DTYPE,
                     "rounding_dtype": parameter.grad_storage_dtype,
                     "device": location(parameter.gradient_residency),
                     "produced_dtype": "adapter_defined"},
            "communication": {"wire_dtype": parameter.grad_storage_dtype,
                              "device": location(parameter.effective_gradient_reduction_device),
                              "reduction_dtype": "backend_defined"},
            "control": "configurable_device_storage_fixed_cpu_float32",
        },
        "master_weight": {
            "storage": {"dtype": MASTER_WEIGHT_DTYPE, "device": location(parameter.master_weight_residency)},
            "math": {"tensor_dtype": OPTIMIZER_ELEMENTWISE_DTYPE,
                     "device": location(parameter.master_weight_residency)},
            "owner_only": True, "control": "fixed_dtype",
        },
        "optimizer_state": {
            "storage": {"dtype": OPTIMIZER_STATE_DTYPE,
                        "device": location(parameter.optimizer_state_residency)},
            "math": {"tensor_dtype": OPTIMIZER_ELEMENTWISE_DTYPE, "device": candidate_device},
            "owner_only": True, "control": "fixed_dtype",
        },
        "update_direction": {
            "math": {"tensor_dtype": OPTIMIZER_ELEMENTWISE_DTYPE, "device": candidate_device},
            "owner_only": True, "control": "fixed_dtype",
        },
    }
    if sharded:
        roles["weight"]["backing"] = None
        roles["weight"]["storage"].update(partition="sharded", source="master_weight")
        roles["weight"]["communication"] = {"gather_wire_dtype": parameter.weight_dtype}
        roles["gradient"]["storage"]["partition"] = "sharded"
    boundary = parameter.optimizer_cpu_offload_boundary
    phases = []
    for index, phase in enumerate(parameter.optimizer_phases):
        phase_device = (device if not cpu_optimizer or boundary is not None and index >= boundary else "cpu")
        phases.append({"name": phase.name, "kind": phase.kind,
            "input_dtype": phase.input_dtype, "output_dtype": phase.output_dtype,
            "device": phase_device, "supported_devices": list(phase.supported_devices),
            "reads_state": phase.reads_state, "writes_state": phase.writes_state,
            "accumulation_dtype": "backend_defined"})
    if phases:
        roles["update_direction"]["math"]["device"] = phases[-1]["device"]
    if parameter.muon_orthogonal_dtype is not None:
        # Preserve the established report key as a legacy alias. New callers
        # inspect the algorithm's phase sequence instead of inferring a path
        # from its name or an optimizer-state field.
        roles["muon_orthogonalization"] = {
            "math": {"tensor_dtype": parameter.muon_orthogonal_dtype, "device": device,
                     "accumulation_dtype": "backend_defined"},
            "owner_only": True, "control": "configurable_tensor_dtype",
        }
    return {**parameter.to_dict(), "roles": roles, "optimizer_execution": {
        "recipe": parameter.optimizer_recipe, "phases": phases,
        "cpu_offload_boundary": boundary, "owner_only": True,
    }}


def _describe_invocation(call: InvocationDescription, resolved: Invocation, device: str,
                         cpu_optimizer_keys: set[str], sharded: bool) -> dict[str, Any]:
    # Communication resource maps are immutable views, not deepcopy targets.
    communication = call.communication
    return {
        "id": call.id, "parameter_keys": call.parameter_keys,
        "forward_seconds": call.forward_seconds, "backward_seconds": call.backward_seconds,
        "activation_policy": call.activation_policy, "activation_bytes": call.activation_bytes,
        "precision": {**resolved.precision.to_dict(),
                      "parameters": [_parameter_precision_report(parameter, device, cpu_optimizer_keys, sharded)
                                     for parameter in resolved.precision.parameters],
                      "math_scope": "tensor dtypes; kernel accumulation and backend math modes are adapter/backend contracts"},
        "communication": None if communication is None else {
            "forward": None if communication.forward is None else asdict(communication.forward),
            "backward": None if communication.backward is None else asdict(communication.backward),
            "forward_resources": dict(communication.forward_resources),
            "backward_resources": dict(communication.backward_resources),
        },
    }


def _describe_store(description: TrainingDescription, rank: int, budget: int,
                    sliced_plan: SlicedPlan | None = None) -> _StoreMetadata:
    groups = {group.name: group for group in description.mesh.groups()}
    entries = {}
    plan = description.layout_plan
    managed = plan.optimizer_plan.tasks_by_key if plan is not None and plan.optimizer_plan is not None else ()
    slices = {} if sliced_plan is None else {region.key: region for region in sliced_plan.slices(rank)}
    sharded = sliced_plan is not None and sliced_plan.weight_partition == "sharded"
    for parameter in description.parameters:
        placement = parameter.placement
        if rank not in groups[placement.group].ranks:
            continue
        owner = placement.owner_for(rank)
        spec = ParameterSpec(placement.key, owner, parameter.residency,
                             parameter.optimizer, placement.dtype,
                             gradient_residency=parameter.gradient_residency,
                             master_weight_residency=parameter.master_weight_residency,
                             optimizer_state_residency=parameter.optimizer_state_residency,
                             grad_storage_dtype=parameter.grad_storage_dtype,
                             gradient_reduction_device=parameter.gradient_reduction_device)
        backing = None if sharded else _TensorMetadata(placement.shape, placement.dtype)
        if sliced_plan is not None:
            sliced_plan.validate_config(placement.key, parameter.optimizer)
        owns = rank == owner if sliced_plan is None else placement.key in slices
        shape = placement.shape
        if sliced_plan is not None:
            shape = (slices[placement.key].numel,) if owns else (0,)
        master = _TensorMetadata(shape, "float32") if owns else None
        gradient = _TensorMetadata(shape if sharded else placement.shape, parameter.grad_storage_dtype)
        state = {}
        if owns and placement.key not in managed:
            # A flat owner view is storage. Validate the declared matrix or
            # batch of heads independently of the interval owned by this rank.
            units = sliced_plan.unit_layouts.get(placement.key) if sliced_plan is not None else None
            math_shape = units.batch_shape(placement.shape) if units else placement.shape
            math_plan = get_optimizer(parameter.optimizer).plan(math_shape, parameter.optimizer)
            math_plan.validate_execution(description.device_type, cpu_offload=cpu_optimizer_inputs(spec))
            state = {item.name: _TensorMetadata(shape if sliced_plan else item.shape, item.dtype)
                     for item in math_plan.states}
        entries[placement.key] = _ParameterMetadata(
            spec, placement.shape, backing, gradient, MappingProxyType(state), master,
        )
    if description.layout_plan is not None:
        buckets = tuple(bucket for bucket in description.layout_plan.buckets
                        if rank in groups[bucket.group].ranks)
    else:
        placements = {parameter.placement.key: parameter.placement for parameter in description.parameters}
        buckets = tuple(BucketLayout(
            key, (key,), placements[key].group, placements[key].stage, placements[key].owner_rank,
            placements[key].dtype, entries[key].spec.residency.value, entries[key].backing.numel(),
            (ParameterRegion(key, 0, entries[key].backing.numel(), placements[key].shape),),
            gradient_residency=entries[key].spec.gradient_residency,
            master_weight_residency=entries[key].spec.master_weight_residency,
            optimizer_state_residency=entries[key].spec.optimizer_state_residency,
            grad_storage_dtype=entries[key].spec.grad_storage_dtype,
            gradient_reduction_device=entries[key].spec.gradient_reduction_device,
            optimizer_owners=placements[key].optimizer_owners,
        ) for key in description.parameter_order if key in entries)
    return _StoreMetadata(rank, _DeviceMetadata(description.device_type), _PoolMetadata(budget),
                          MappingProxyType(entries), MappingProxyType({bucket.id: bucket for bucket in buckets}),
                          tuple(bucket.id for bucket in buckets), description.layout_plan, sliced_plan)


def _resource_metadata(
    store: _StoreMetadata, required_staging_bytes: int,
    slot_layouts: tuple[dict[str, Any], dict[str, Any]],
    retained_memory: Mapping[str, Any],
) -> dict[str, Any]:
    backing = sum(entry.backing.nbytes for entry in store.entries.values() if entry.backing is not None)
    cpu_masters, device_masters = (
        sum(entry.master.nbytes for entry in store.entries.values()
            if entry.master is not None and entry.spec.master_weight_residency == location)
        for location in ("cpu", "device")
    )
    cpu_states, device_states = (
        sum(value.nbytes for entry in store.entries.values() for value in entry.optimizer_state.values()
            if entry.spec.optimizer_state_residency == location)
        for location in ("cpu", "device")
    )
    resident = sum(entry.gpu_weight.nbytes for entry in store.entries.values() if entry.gpu_weight is not None)
    gradients = sum(entry.gradient.nbytes for entry in store.entries.values()
                    if entry.spec.gradient_residency == "device")
    cpu_gradients = sum(entry.gradient.nbytes for entry in store.entries.values()
                       if entry.spec.gradient_residency == "cpu")
    reduced_gradients = sum(entry.gradient.nbytes for entry in store.entries.values()
                            if entry.spec.host_gradient_reduction and entry.master is not None)
    buffers = () if store.layout_plan is None else store.layout_plan.buffers_for_rank(store.rank)
    if store.weight_partition == "sharded":
        buffers = store.sliced_plan.persistent_buffers(store.rank)
    elif store.sliced_plan is not None:
        buffers = tuple(b for b in buffers if b.kind not in {"master", "state"}) + store.sliced_plan.buffers(store.rank)
    if store.layout_plan is not None:
        # Count allocated arena capacities, including any explicitly reserved
        # gaps/tail, rather than only the bytes visible through parameter views.
        backing, resident = (
            sum(buffer.nbytes for buffer in buffers if buffer.kind == kind)
            for kind in ("backing", "resident")
        )
        cpu_masters, device_masters = (
            sum(buffer.nbytes for buffer in buffers if buffer.kind == "master" and buffer.location == location)
            for location in ("cpu", "device")
        )
        cpu_states, device_states = (
            sum(buffer.nbytes for buffer in buffers if buffer.kind == "state" and buffer.location == location)
            for location in ("cpu", "device")
        )
        if store.layout_plan.optimizer_plan is not None:
            hosted = store.layout_plan.optimizer_plan.tasks_by_host.get(store.rank, ())
            cpu_states += sum(task.state_bytes for task in hosted if task.state_residency == "cpu")
            device_states += sum(task.state_bytes for task in hosted if task.state_residency == "device")
        gradients = sum(buffer.nbytes for buffer in buffers
                        if buffer.kind == "gradient" and buffer.location == "device")
        cpu_gradients = sum(buffer.nbytes for buffer in buffers
                            if buffer.kind == "gradient" and buffer.location == "cpu")
        reduced_gradients = sum(buffer.nbytes for buffer in buffers if buffer.kind == "reduced_gradient")
    shared = tuple(bucket for bucket in store.buckets.values() if bucket.gradient_residency == "cpu")
    attributed = tuple(bucket for bucket in shared if store.layout_plan is None or
                       store.layout_plan.hierarchy(bucket.id).representative(store.rank) == store.rank)
    widths = {"float32": 4, "float16": 2, "bfloat16": 2}
    report = {
        "rank": store.rank,
        "compute_device_type": store.device.type,
        "local_parameter_keys": tuple(store.entries),
        "local_bucket_ids": store.bucket_order,
        "buckets": [asdict(bucket) for bucket in store.buckets.values()],
        "persistent_buffers": [asdict(buffer) for buffer in buffers],
        "cpu_backing_bytes": backing,
        "cpu_owner_master_bytes": cpu_masters,
        "cpu_owner_optimizer_state_bytes": cpu_states,
        "device_owner_master_bytes": device_masters,
        "device_owner_optimizer_state_bytes": device_states,
        "resident_compute_weight_bytes": resident,
        "compute_gradient_bytes": gradients,
        "cpu_gradient_visible_bytes": cpu_gradients,
        "cpu_owner_reduced_gradient_bytes": reduced_gradients,
        "cpu_shared_bucket_bytes_attributed": sum(bucket.numel * (4 + widths[bucket.dtype])
                                                  for bucket in attributed),
        "cpu_shared_gradient_bytes_attributed": sum(bucket.numel * 4 for bucket in attributed),
        "cpu_shared_storage_accounting": "counted once per accumulation intersection at its bucket representative; allocation targets are recorded separately",
        "known_persistent_compute_bytes": resident + gradients + device_masters + device_states,
        "retained_memory": dict(retained_memory),
        "pinned_staging_budget_bytes": store.pool.capacity_bytes,
        "compiler_required_staging_bytes": required_staging_bytes,
        # Reserved bytes describe admission capacity. Only persistent groups
        # hold tensors before execution; update groups allocate on each lease.
        "reserved_device_transfer_slot_bytes": buffer_slot_bytes(slot_layouts[1]),
        "preallocated_device_transfer_slot_bytes": buffer_slot_bytes({
            name: layout for name, layout in slot_layouts[1].items()
            if name not in TEMPORARY_DEVICE_SLOT_GROUPS
        }),
        "temporary_device_transfer_slot_capacity_bytes": buffer_slot_bytes({
            name: layout for name, layout in slot_layouts[1].items()
            if name in TEMPORARY_DEVICE_SLOT_GROUPS
        }),
        "transfer_slots": {
            location: {name: {
                "count": count, "element_capacity_by_dtype": capacities,
                "allocation": ("lease_scoped" if location == "device"
                               and name in TEMPORARY_DEVICE_SLOT_GROUPS else "preallocated"),
            }
                       for name, (capacities, count) in layouts.items()}
            for location, layouts in zip(("host", "device"), slot_layouts)
        },
        "staging_requirement_scope": "bounded transfer slot capacity; temporary device update slots are lease-scoped, not preallocated; not total peak memory",
        "copy_policy": {
            "gradient_bucket_pack": "none at reduction; device gradients are bucket views, CPU gradients accumulate into shared bucket views",
            "cpu_gradient_d2h": "produced compute dtype or FP32; bounded receives retire after CPU FP32 accumulation",
            "optimizer_units": "original shapes and per-parameter optimizer settings",
            "offloaded_optimizer_state_h2d": "after local backward completion; bounded owner-only bucket pipeline",
            "optimizer_device_scratch": "allocate on lease; release after completed device consumers and transfers",
            "device_master_backing_d2h": "device-master owners refresh CPU backing before publication",
            "owner_publication_d2h": "omitted; owner CPU backing is authoritative",
            "replica_publication_d2h": "device-gradient path only; CPU-gradient buckets publish CPU backing directly",
            "resident_publication_h2d": "required to refresh resident compute weights",
            "streamed_weight_h2d": "retain-block keys load once per step into a shared cache; other keys load per bounded invocation working set",
        },
        "unknown_bytes": {
            **({"saved_activations": None} if retained_memory["saved_activation_bytes"] is None else {}),
            "input_target_staging": None,
            "parameter_transfer_temporaries": None,
            "recomputation_workspace": None,
            "optimizer_workspace": None,
            "collective_workspace": None,
            "allocator_overhead": None,
            "peak_total_compute_memory": None,
        },
    }
    if store.sliced_plan is not None:
        plan = store.sliced_plan
        local = plan.for_rank(store.rank)
        report["optimizer_slices"] = [asdict(part) for part in plan.slices(store.rank)]
        report["wire_padding_bytes"] = sum(t.width - t.valid_numel(store.rank) for t in local) * 4
        if store.weight_partition == "sharded":
            report["copy_policy"] = {
                "weight": "gather each key from the committed master shards and release after its reader",
                "gradient": "sum each contribution by reduce-scatter and accumulate only valid owner intervals",
                "optimizer_units": ("valid flat intervals with complete Muon matrices"
                                    if plan.muon_keys else "valid flat intervals with per-key AdamW settings"),
                "commit": "advance local shards without gathering a full replica",
            }
            return report
        # One pinned slot carries valid data in both directions. With both
        # fields on CPU, only the gradient and updated master cross devices.
        if cpu_masters:
            size, upload = cpu_masters, "updated master"
            download = "reduced gradient" if cpu_states else "update direction"
        elif cpu_states:
            size, upload, download = cpu_states, "moments", "updated moments"
        else:
            size, upload, download = 0, "none", "none"
        report["sliced_optimizer_h2d_bytes"] = size
        report["sliced_optimizer_d2h_bytes"] = size
        if len(plan.transfers) > 1:
            report["optimizer_segments"] = [
                {"stage": t.stage, "group": t.group, "offset": t.offset(store.rank),
                 "numel": t.valid_numel(store.rank), "wire_width": t.width} for t in local
            ]
        report["copy_policy"] = {
            "gradient_bucket_pack": "pack full local gradients and pad the wire payload",
            "optimizer_units": ("flat owner state and complete Muon matrices" if plan.muon_keys
                                else "valid flat intervals with per-key AdamW settings"),
            "resident_publication": "gather padded owner segments and copy valid weights to resident views",
            "device_master_backing_d2h": "refresh host mirrors only at an explicit snapshot boundary",
            "sliced_optimizer_h2d": upload,
            "sliced_optimizer_d2h": download,
        }
    return report


def compile_training_preview(
    description: TrainingDescription, *, config: EngineConfig = EngineConfig(),
    max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES,
    _whole_owner_group: str | None = None,
    optimizer_partition: str = "bucket",
    weight_partition: str = "replicated",
    hybrid_groups: Mapping[str, HybridShardGroups] | None = None,
    sliced_unit_layouts: Mapping[str, OptimizerUnitLayout] | None = None,
) -> ExecutionPlanPreview:
    """Compile all ranks through TrainingEngine and return inert inspection data.

    No tensors, CUDA events or distributed process groups are allocated. The
    complete graphs and communication manifests are validated together before
    their actions are discarded. Resource data reports known storage and the
    compiler's admission bound; unknown activation/workspace costs stay unknown.
    Numerical correctness and physical overlap are not certified by a preview.
    Sliced Muon uses a complete storage matrix unless sliced_unit_layouts
    declares independent row or column blocks for that key.
    Sharded weights materialize each key for its readers. hybrid_groups maps
    the parent replica group to shard rows and matching replica columns.
    """
    if not isinstance(description, TrainingDescription):
        raise TypeError("description must be a TrainingDescription")
    if not isinstance(config, EngineConfig):
        raise TypeError("config must be an EngineConfig")
    _integer(max_pinned_bytes, "max_pinned_bytes", positive=True)
    backend = default_group_backend(description.device_type)
    sliced_plan = plan_optimizer_partition(optimizer_partition, description.layout_plan,
                                            weight_partition=weight_partition, hybrid_groups=hybrid_groups,
                                            sliced_unit_layouts=sliced_unit_layouts)
    sharded = weight_partition == "sharded"
    policy, fields = _field_metadata(description, sliced_plan)
    if sliced_plan is not None and _whole_owner_group is not None:
        raise ValueError("Select only one of whole-owner and sliced transfers")
    group_names = (() if _whole_owner_group is None else (_whole_owner_group,))
    if sliced_plan is not None:
        group_names = tuple(dict.fromkeys(
            name for t in sliced_plan.transfers if len(t.ranks) > 1 for name in
            ((t.group,) if t.hybrid is None else tuple(g.name for g in t.hybrid.shards if g.size > 1))))
    selections = {}
    for group_name in group_names:
        # Preview the explicit reference or native pair without probing a device.
        selections[group_name] = {
            "reduce_scatter": "torch_all_reduce_slice" if backend == "gloo" else "torch_reduce_scatter",
            "all_gather_into_tensor": "torch_all_gather_concat" if backend == "gloo" else "torch_all_gather_into_tensor",
        }
    mesh = description.mesh
    pipeline = PipelineConfig(description.boundaries,
        tuple(parameter.placement for parameter in description.parameters), description.gradient_boundaries,
        description.virtual_chunks, description.chunks,
        layout=description.pipeline_layout, stage_costs=description.stage_costs)
    stores = {rank.rank: _describe_store(description, rank.rank, max_pinned_bytes, sliced_plan)
              for rank in description.ranks}
    cpu_optimizer_keys = set()
    for store in stores.values():
        if sliced_plan is not None:
            if sliced_plan.cpu_master(store.rank) and sliced_plan.cpu_moments(store.rank):
                cpu_optimizer_keys.update(store.entries)
            continue
        for bucket in store.buckets.values():
            if bucket.optimizer_unit is None and cpu_optimizer_inputs(bucket):
                cpu_optimizer_keys.update(bucket.keys)
                continue
            adamw, _ = cpu_adamw_split(bucket, lambda key: store.entries[key].spec.optimizer)
            if adamw is not None:
                cpu_optimizer_keys.update(adamw.keys)
    resolved_invocations = {}
    for rank in description.ranks:
        calls = tuple(Invocation(
            call.id, _BlockMetadata(call.parameter_keys, call.activation_policy,
                                    None if call.precision is None else call.precision.adapter),
            call.forward_seconds, call.backward_seconds, activation_bytes=call.activation_bytes,
            communication=call.communication, precision=call.precision,
        ) for call in rank.invocations)
        resolved_invocations[rank.rank] = resolve_invocation_precision(
            calls, {key: entry.spec for key, entry in stores[rank.rank].entries.items()}, rank=rank.rank,
        )
    block_plans = None
    multiple_groups = sharded and len({transfer.group for transfer in sliced_plan.transfers}) > 1
    if multiple_groups or any(call.communication is not None for rank in description.ranks for call in rank.invocations):
        block_plans = {rank: tuple(call.sharded_plan if sharded else call.plan for call in calls)
                       for rank, calls in resolved_invocations.items()}
    graphs, manifests, resources, coalescing_candidates = {}, {}, [], {}
    update_orders = None
    certificate = None
    transfers = ()
    sliced_optimizer = None
    local_cpu = (mesh.world_size == 1 and description.virtual_chunks == 1
                 and description.layout_plan is None and block_plans is None
                 and any(parameter.effective_gradient_reduction_device == "cpu" for parameter in description.parameters))
    for rank in description.ranks:
        store = stores[rank.rank]
        # ProcessGroups.__init__ stores metadata only. No create/preflight call,
        # process-group handle, communicator warmup or distributed I/O occurs.
        groups = ProcessGroups(mesh, rank.rank, {group.name: None for group in mesh.groups()}, backend)
        if description.layout_plan is not None and (description.layout_plan.hierarchies
                or any(bucket.host_gradient_reduction for bucket in description.layout_plan.buckets)):
            groups.configure_cpu(description.layout_plan.cpu_communication_plan(), create=False)
        invocations = resolved_invocations[rank.rank]
        engine = TrainingEngine(store, invocations, _NoExecution(), config=config,
            communicator=None if local_cpu else Communicator(groups, implementations=selections),
            pipeline=None if local_cpu else pipeline, parameter_order=description.parameter_order,
            block_plans=block_plans, scheduling=description.scheduling, behavior=description.behavior,
            _whole_owner_group=_whole_owner_group)
        stage = mesh.stage_of(rank.rank)
        # These objects carry no tensors or model values and cannot leave this
        # compiler adapter. Only the endpoint that consumes a value gets one.
        batches = tuple(Microbatch(object() if stage == 0 else None,
                                   object() if stage == mesh.pp_degree - 1 else None)
                        for _ in range(description.microbatches))
        compiled = engine.compile_step(batches, _loss_metadata if stage == mesh.pp_degree - 1 else None,
                                       capture_external_stream=False)
        if sharded:
            # Equal-shaped keys can swap places without changing any wire
            # shapes. Compare the same use-site certificate as live admission.
            if certificate is not None and compiled.certificate != certificate:
                raise ValueError("Ranks disagree on sharded weight uses")
            certificate = compiled.certificate
        if (fields is not None or selections) and update_orders is None and compiled.joint_plan is not None:
            update_orders = dict(compiled.joint_plan.update_orders)
            transfers = compiled.joint_plan.owner_transfers
            sliced_optimizer = compiled.joint_plan.sliced_optimizer_plan
        graphs[rank.rank], manifests[rank.rank] = compiled.graph, compiled.manifest
        coalescing_candidates[str(rank.rank)] = compiled.coalescing_candidates
        slots = engine.slot_layouts()
        resource = _resource_metadata(store, engine.required_staging_bytes(), slots,
                                      engine.retained_memory(description.microbatches))
        if config.max_sharded_weight_bytes is not None:
            resource["required_sharded_weight_bytes"] = sharded_weight_bytes(slots[1])
        resources.append(resource)
    configuration = {
        "engine.prefetch_depth": config.prefetch_depth,
        "engine.optimizer_window": config.optimizer_window,
        "engine.grad_transfer_window": config.grad_transfer_window,
        "engine.check_finite": config.check_finite,
        "engine.max_grad_norm": config.max_grad_norm,
        "engine.max_retained_bytes": config.max_retained_bytes,
        "runtime.max_pinned_bytes": max_pinned_bytes,
    }
    if config.max_sharded_weight_bytes is not None:
        configuration["engine.max_sharded_weight_bytes"] = config.max_sharded_weight_bytes
    if config.coalescing_mode != "off":
        configuration.update({
            "engine.coalescing_mode": config.coalescing_mode,
            "engine.coalescing_max_ops": config.coalescing_max_ops,
            "engine.coalescing_max_bytes": config.coalescing_max_bytes,
        })
    metadata = {
        "adapter": "sequential-functional-training",
        "communication_scope": "local-no-collectives" if local_cpu else "distributed",
        "microbatches": description.microbatches,
        "parameter_order": description.parameter_order,
        "bucket_layout": None if description.layout_plan is None else description.layout_plan.to_dict(),
        "bucket_layout_signature": None if description.layout_plan is None else description.layout_plan.signature,
        "optimizer_window_unit": "buckets",
        "optimizer_execution_mode": "eager",
        "optimizer_group_bytes": getattr(description.layout_plan, "optimizer_group_bytes", DEFAULT_OPTIMIZER_GROUP_BYTES),
        "parameters": [{**asdict(parameter.placement), "residency": parameter.residency.value,
                        **({"logical_shard": asdict(fields.logical_shards[parameter.placement.key]
                                                    if fields else parameter.logical_shard)}
                           if parameter.logical_shard else {}),
                        "gradient_residency": parameter.gradient_residency,
                        "gradient_reduction_device": parameter.effective_gradient_reduction_device,
                        "master_weight_residency": parameter.master_weight_residency,
                        "optimizer_state_residency": parameter.optimizer_state_residency,
                        "grad_storage_dtype": parameter.grad_storage_dtype,
                        "optimizer": asdict(parameter.optimizer)} for parameter in description.parameters],
        "invocations": [{"rank": rank.rank, "calls": [
            _describe_invocation(call, resolved, description.device_type, cpu_optimizer_keys, sharded)
            for call, resolved in zip(rank.invocations, resolved_invocations[rank.rank])
        ]} for rank in description.ranks],
        "gradient_statistics": {
            "scope": "world", "parameter_counting": "owner_only",
            "norm_parameter_counting": "canonical_owner_only",
            "finite_parameter_counting": "all_optimizer_owners",
            "enabled": config.check_finite or config.max_grad_norm is not None,
            "accumulation_dtype": GLOBAL_NORM_DTYPE, "wire_dtype": GLOBAL_NORM_DTYPE,
            "check_finite": config.check_finite,
            "norm": "l2" if config.max_grad_norm is not None else None,
            "algorithm": "fp32_sum_of_squares" if config.max_grad_norm is not None else "finite_only",
            "local_statistics": "on_reduced_gradient_device",
            "local_granularity": "bucket_and_final_contribution",
            "device_statistics_lane": Lane.AUX_COMPUTE.value,
            "partials_by_rank": [{
                "rank": rank,
                "cpu": sum(task.lane.value == "cpu" for name, task in graph.tasks.items()
                           if name.startswith("step0/gradient_statistics/part")),
                "device": sum(task.lane is Lane.AUX_COMPUTE for name, task in graph.tasks.items()
                              if name.startswith("step0/gradient_statistics/part")),
                "task_ids": tuple(name for name in graph.tasks
                                  if name.startswith("step0/gradient_statistics/part")),
            } for rank, graph in sorted(graphs.items())],
            "communication_domain": ("cpu" if any(parameter.effective_gradient_reduction_device == "cpu"
                                                     for parameter in description.parameters) else "device"),
            "summary_fields": (["sum_of_squares", "nonfinite_flag"]
                               if config.max_grad_norm is not None else ["nonfinite_flag"]),
            "clipping_epsilon": 1e-6 if config.max_grad_norm is not None else None,
            "coefficient_application": "optimizer_fp32_math",
            "max_grad_norm": config.max_grad_norm,
            "control": "fixed_dtype",
        },
        "scheduling": None if description.scheduling is None else {
            "capacities": dict(description.scheduling.capacities),
            "max_in_flight": description.scheduling.max_in_flight,
        },
        "boundaries": [asdict(boundary) for boundary in description.boundaries],
        "gradient_boundaries": [asdict(boundary) for boundary in description.gradient_boundaries],
        "resources": resources,
        "runtime_verified": False,
        "limitations": (
            "Explicit functional-block metadata only; no automatic model tracing or architecture validation.",
            "One contiguous tensor per boundary; no implicit expert routing or cross-stage parameter ties.",
            "Known storage is a lower bound; activation/workspace/total peak memory remain unknown.",
            "Duration annotations are supplied estimates; physical communication overlap is unmeasured.",
        ),
    }
    if sharded:
        metadata["weight_partition"] = weight_partition
        retained = tuple(call.id for call in description.ranks[0].invocations if call.activation_policy == "retain")
        metadata["fsdp"] = {
            "weight_source": "master", "release": "after_use", "prefetch": False,
            "retained_through_backward": retained,
            "keys": {t.keys[0]: {
                "group": t.group, "rank_order": t.ranks, "elements_per_owner": t.width,
                "valid_elements_per_owner": tuple(t.sliced.valid_numel(rank) for rank in t.ranks),
                "padding_elements": t.sliced.padded_numel - t.sliced.numel,
                "gather_temporary_bytes": t.staging_bytes,
                "reduce_temporary_bytes": t.staging_bytes + t.clone_bytes,
                **({"implementations": selections.get(t.group, {})} if t.sliced.hybrid is None else {
                    "shard_degree": t.sliced.shard_degree, "copies": t.sliced.hybrid.copies,
                    "shard_groups": tuple(g.ranks for g in t.sliced.hybrid.shards),
                    "replica_groups": tuple(g.ranks for g in t.sliced.hybrid.replicas),
                    "implementations": {g.name: selections[g.name] for g in t.sliced.hybrid.shards if g.size > 1},
                }),
            } for t in transfers},
        }
    elif transfers:
        reports = [{**t.describe(update_orders), "implementations": selections[t.group]} for t in transfers]
        if len(reports) == 1:
            metadata["sliced_transfer" if sliced_plan is not None else "whole_owner_transfer"] = reports[0]
        else:
            metadata["sliced_transfers"] = reports
        # Keep per-bucket lookup available to inspection without assigning
        # multiple graph tasks to one communication ordinal.
        for transfer in transfers:
            for phase in ("reduce", "publish"):
                for bucket in transfer.buckets:
                    update_orders[f"{phase}/{bucket.id}"] = update_orders[f"{phase}/{transfer.id}"]
    if sliced_plan is not None:
        metadata["optimizer_window_unit"] = "rank_local_update"
        metadata["bucket_layout_scope"] = ("base layout before sharding weights, gradients and optimizer fields"
                                           if sharded else "base replica layout before slicing optimizer fields")
        layout = description.layout_plan
        metadata["sliced_cpu_bytes_by_location"] = {
            str(location): size for location, size in sliced_plan.cpu_bytes_by_location(layout).items()}
        metadata["sliced_cpu_bytes_by_domain"] = (
            sliced_plan.cpu_bytes_by_domain(layout) if layout.topology is not None else None)
        hybrid = sliced_plan.transfers[0].hybrid
        replicated = hybrid is not None and hybrid.copies > 1
        metadata["gradient_statistics"].update(
            parameter_counting="valid_owner_slices",
            norm_parameter_counting="canonical_valid_owner_slices" if replicated else "valid_owner_slices",
            finite_parameter_counting="valid_owner_slices",
            local_granularity="valid_transfer_interval" if len(transfers) > 1 else "valid_rank_interval",
        )
        owners = {key: [] for key in description.parameter_order}
        for rank in sliced_plan.ranks:
            for part in sliced_plan.slices(rank):
                owners[part.key].append(rank)
        for parameter in metadata["parameters"]:
            ranks = owners[parameter["key"]]
            parameter.update(owner_rank=ranks[0] if len(ranks) == 1 else None, owner_ranks=ranks)
    if fields is not None:
        metadata["field_map"] = {**fields.to_dict(_sliced_plan=sliced_plan), "update_orders": update_orders}
    if sliced_optimizer is not None:
        metadata["optimizer_window_unit"] = "sliced_optimizer_microgroups"
        metadata["sliced_optimizer_plan"] = sliced_optimizer.to_dict()
        if fields is not None:
            entries = metadata["field_map"]["parameters"]
            for task in sliced_optimizer.tasks:
                entries[task.key].setdefault("sliced_optimizer_tasks", []).append(task.id)
    if policy is not None:
        metadata["optimizer_policy"] = policy
    if description.behavior is not None:
        behavior = description.behavior
        metadata["step_behavior"] = {
            "runtime": {key: {"dtype": spec.dtype, "default": spec.default, "choices": spec.choices}
                        for key, spec in behavior.runtime.items()},
            "structural": dict(behavior.structural),
            "update_parameters": behavior.update_parameters,
        }
    if config.coalescing_mode != "off":
        metadata["coalescing"] = {
            "requested": config.coalescing_mode,
            "selected": "unresolved",
            "candidates_by_rank": coalescing_candidates,
            "runtime_verified": False,
            "selection": "Requires runtime capability and participant agreement before graph rewrite",
        }
    if description.virtual_chunks > 1:
        metadata["virtual_pipeline"] = {
            "chunks_per_rank": description.virtual_chunks,
            "logical_stages": mesh.pp_degree * description.virtual_chunks,
            "chunks": description.chunks,
            "schedule": "interleaved_1f1b",
        }
        if description.stage_costs:
            metadata["virtual_pipeline"]["stage_costs"] = description.stage_costs
    return describe_execution_plan(graphs, manifests=None if local_cpu else manifests, mesh=mesh,
                                   configuration=configuration, metadata=metadata)

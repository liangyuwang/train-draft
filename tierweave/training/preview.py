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

from ..compiler.preview import ExecutionPlanPreview, describe_execution_plan
from ..core.blocks import Invocation
from ..core.communication import ParallelMesh
from ..core.parameters import ParameterPlacement
from ..core.tensors import TensorSpec
from ..runtime.distributed import Communicator, ProcessGroups
from ..runtime.weights import DEFAULT_MAX_PINNED_BYTES, Residency
from .engine import EngineConfig, Microbatch, PipelineConfig, TrainingEngine
from .optim import OptimizerConfig
from .state import ParameterSpec


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


def _tuple(values: Any, name: str) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    return tuple(values)


@dataclass(frozen=True)
class ParameterDescription:
    placement: ParameterPlacement
    residency: Residency = Residency.RESIDENT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.placement, ParameterPlacement):
            raise TypeError("placement must be a ParameterPlacement")
        if not isinstance(self.residency, Residency):
            raise TypeError("residency must be a Residency value")
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")
        if self.optimizer.kind == "muon" and len(self.placement.shape) < 2:
            raise ValueError("Muon descriptions require complete matrices, as does ParameterStore")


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

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Invocation id must be a nonempty string")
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
    """

    mesh: ParallelMesh
    parameters: tuple[ParameterDescription, ...]
    ranks: tuple[RankDescription, ...]
    boundaries: tuple[TensorSpec, ...]
    microbatches: int = 1
    gradient_boundaries: tuple[TensorSpec, ...] | None = None
    parameter_order: tuple[str, ...] | None = None
    device_type: str = "cuda"

    def __post_init__(self) -> None:
        if not isinstance(self.mesh, ParallelMesh):
            raise TypeError("mesh must be a ParallelMesh")
        _integer(self.microbatches, "microbatches", positive=True)
        if self.device_type not in {"cpu", "cuda"}:
            raise ValueError("device_type must be 'cpu' or 'cuda'")
        parameters = _tuple(self.parameters, "parameters")
        ranks = _tuple(self.ranks, "ranks")
        boundaries = _tuple(self.boundaries, "boundaries")
        gradients = (_tuple(self.gradient_boundaries, "gradient_boundaries")
                     if self.gradient_boundaries is not None else boundaries)
        if not parameters or any(not isinstance(item, ParameterDescription) for item in parameters):
            raise ValueError("parameters must contain nonempty ParameterDescription entries")
        if any(not isinstance(item, RankDescription) for item in ranks):
            raise TypeError("ranks must contain RankDescription values")
        if len(ranks) != self.mesh.world_size or {item.rank for item in ranks} != set(range(self.mesh.world_size)):
            raise ValueError("Describe every global rank exactly once")
        placements = tuple(item.placement for item in parameters)
        # Reuse the real adapter's boundary dtype/shape and registry constraints.
        PipelineConfig(boundaries, placements, gradients)
        if len(boundaries) != self.mesh.pp_degree - 1:
            raise ValueError("Provide exactly PP degree minus one boundary specifications")
        registry = {item.key: item for item in placements}
        groups = {group.name: group for group in self.mesh.groups()}
        expected = {rank: set() for rank in range(self.mesh.world_size)}
        for placement in placements:
            group = groups.get(placement.group)
            if group is None or placement.owner_rank not in group.ranks:
                raise ValueError(f"Invalid replica group or owner for {placement.key!r}")
            if placement.stage >= self.mesh.pp_degree or any(
                self.mesh.coordinates(rank)[1] != placement.stage for rank in group.ranks
            ):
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
        order = (_tuple(self.parameter_order, "parameter_order") if self.parameter_order is not None
                 else tuple(placement.key for placement in placements))
        if any(not isinstance(key, str) or not key for key in order):
            raise ValueError("Parameter order must contain nonempty string keys")
        if len(set(order)) != len(order) or set(order) != set(registry):
            raise ValueError("Parameter order must contain every global parameter key exactly once")
        object.__setattr__(self, "parameters", parameters)
        object.__setattr__(self, "ranks", tuple(sorted(ranks, key=lambda item: item.rank)))
        object.__setattr__(self, "boundaries", boundaries)
        object.__setattr__(self, "gradient_boundaries", gradients)
        object.__setattr__(self, "parameter_order", order)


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
    backing: _TensorMetadata
    gradient: _TensorMetadata
    optimizer_state: Mapping[str, _TensorMetadata]
    master: _TensorMetadata | None
    version: int = 0


@dataclass(frozen=True)
class _StoreMetadata:
    rank: int
    device: _DeviceMetadata
    pool: _PoolMetadata
    entries: Mapping[str, _ParameterMetadata]


@dataclass(frozen=True)
class _BlockMetadata:
    parameter_keys: tuple[str, ...]

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Metadata-only preview blocks cannot execute")

    def backward(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Metadata-only preview blocks cannot execute")


class _NoExecution:
    def run(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("Training previews must never execute a graph")


def _loss_metadata(*args: Any) -> Any:
    raise RuntimeError("Training previews must never evaluate a loss")


def _describe_store(description: TrainingDescription, rank: int, budget: int) -> _StoreMetadata:
    groups = {group.name: group for group in description.mesh.groups()}
    entries = {}
    for parameter in description.parameters:
        placement = parameter.placement
        if rank not in groups[placement.group].ranks:
            continue
        spec = ParameterSpec(placement.key, placement.owner_rank, parameter.residency,
                             parameter.optimizer, placement.dtype)
        backing = _TensorMetadata(placement.shape, placement.dtype)
        fp32 = _TensorMetadata(placement.shape, "float32")
        state_names = ("momentum",) if parameter.optimizer.kind == "muon" else ("first_moment", "second_moment")
        state = {name: fp32 for name in state_names} if rank == placement.owner_rank else {}
        entries[placement.key] = _ParameterMetadata(
            spec, backing, fp32, MappingProxyType(state), fp32 if rank == placement.owner_rank else None,
        )
    return _StoreMetadata(rank, _DeviceMetadata(description.device_type), _PoolMetadata(budget),
                          MappingProxyType(entries))


def _resource_metadata(store: _StoreMetadata, required_staging_bytes: int) -> dict[str, Any]:
    backing = sum(entry.backing.nbytes for entry in store.entries.values())
    masters = sum(entry.master.nbytes for entry in store.entries.values() if entry.master is not None)
    states = sum(value.nbytes for entry in store.entries.values() for value in entry.optimizer_state.values())
    resident = sum(entry.backing.nbytes for entry in store.entries.values()
                   if entry.spec.residency is Residency.RESIDENT)
    gradients = sum(entry.gradient.nbytes for entry in store.entries.values())
    return {
        "rank": store.rank,
        "compute_device_type": store.device.type,
        "local_parameter_keys": tuple(store.entries),
        "cpu_backing_bytes": backing,
        "cpu_owner_master_bytes": masters,
        "cpu_owner_optimizer_state_bytes": states,
        "resident_compute_weight_bytes": resident,
        "compute_gradient_bytes": gradients,
        "known_persistent_compute_bytes": resident + gradients,
        "pinned_staging_budget_bytes": store.pool.capacity_bytes,
        "compiler_required_staging_bytes": required_staging_bytes,
        "staging_requirement_scope": "conservative weight/optimizer/publication admission bound; not measured peak memory",
        "unknown_bytes": {
            "saved_activations": None,
            "input_target_staging": None,
            "parameter_transfer_temporaries": None,
            "recomputation_workspace": None,
            "collective_workspace": None,
            "allocator_overhead": None,
            "peak_total_compute_memory": None,
        },
    }


def compile_training_preview(
    description: TrainingDescription, *, config: EngineConfig = EngineConfig(),
    max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES,
) -> ExecutionPlanPreview:
    """Compile all ranks through TrainingEngine and return inert inspection data.

    No tensors, CUDA events or distributed process groups are allocated. The
    complete graphs and communication manifests are validated together before
    their actions are discarded. Resource data reports known storage and the
    compiler's admission bound; unknown activation/workspace costs stay unknown.
    Numerical correctness and physical overlap are not certified by a preview.
    """
    if not isinstance(description, TrainingDescription):
        raise TypeError("description must be a TrainingDescription")
    if not isinstance(config, EngineConfig):
        raise TypeError("config must be an EngineConfig")
    _integer(max_pinned_bytes, "max_pinned_bytes", positive=True)
    mesh = description.mesh
    pipeline = PipelineConfig(description.boundaries,
        tuple(parameter.placement for parameter in description.parameters), description.gradient_boundaries)
    graphs, manifests, resources = {}, {}, []
    for rank in description.ranks:
        store = _describe_store(description, rank.rank, max_pinned_bytes)
        # ProcessGroups.__init__ stores metadata only. No create/preflight call,
        # process-group handle, communicator warmup or distributed I/O occurs.
        groups = ProcessGroups(mesh, rank.rank, {group.name: None for group in mesh.groups()},
                               "nccl" if description.device_type == "cuda" else "gloo")
        invocations = tuple(Invocation(call.id, _BlockMetadata(call.parameter_keys),
                                       call.forward_seconds, call.backward_seconds) for call in rank.invocations)
        engine = TrainingEngine(store, invocations, _NoExecution(), config=config,
            communicator=Communicator(groups), pipeline=pipeline, parameter_order=description.parameter_order)
        stage = mesh.coordinates(rank.rank)[1]
        # These objects carry no tensors or model values and cannot leave this
        # compiler adapter. Only the endpoint that consumes a value gets one.
        batches = tuple(Microbatch(object() if stage == 0 else None,
                                   object() if stage == mesh.pp_degree - 1 else None)
                        for _ in range(description.microbatches))
        compiled = engine.compile_step(batches, _loss_metadata if stage == mesh.pp_degree - 1 else None,
                                       capture_external_stream=False)
        graphs[rank.rank], manifests[rank.rank] = compiled.graph, compiled.manifest
        resources.append(_resource_metadata(store, engine.required_staging_bytes()))
    configuration = {
        "engine.prefetch_depth": config.prefetch_depth,
        "engine.optimizer_window": config.optimizer_window,
        "engine.check_finite": config.check_finite,
        "engine.max_grad_norm": config.max_grad_norm,
        "runtime.max_pinned_bytes": max_pinned_bytes,
    }
    metadata = {
        "adapter": "sequential-functional-training",
        "microbatches": description.microbatches,
        "parameter_order": description.parameter_order,
        "parameters": [{**asdict(parameter.placement), "residency": parameter.residency.value,
                        "optimizer": asdict(parameter.optimizer)} for parameter in description.parameters],
        "invocations": [{"rank": rank.rank, "calls": [asdict(call) for call in rank.invocations]}
                        for rank in description.ranks],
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
    return describe_execution_plan(graphs, manifests=manifests, mesh=mesh,
                                   configuration=configuration, metadata=metadata)

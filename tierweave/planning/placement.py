"""Profile-driven placement and ownership planning, without torch.

Profiles describe local tensors and local work *after* any expert/tensor
partitioning. Byte counts are explicit: this planner does not guess a model's
dtype, sparsity, activation checkpointing policy, or batch size. A parameter is
counted once for storage and every invocation is counted for work.

Placement minimizes the largest estimated per-microbatch stage service time
among contiguous partitions. This is an exact solution to that cost model, not
a claim of optimal measured throughput. Link contention, routing variability,
allocator overhead, and overlap must be calibrated by the caller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from ..core.schedules import PipelineScheduleView


class InfeasiblePlacementError(ValueError):
    """A valid candidate cannot satisfy this planner's placement constraints."""


def _nonnegative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _nonnegative_seconds(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True)
class ParameterProfile:
    """Storage for one unique local parameter, not one use of that parameter.

    ``optimizer_workspace_bytes`` includes the temporary GPU state, update and
    kernel workspaces for this complete optimization unit. It is separate from
    persistent CPU ``optimizer_state_bytes`` (including any FP32 master).
    For packed buckets, include a per-parameter upper bound on state-schema
    padding as well; native algorithm state bytes alone are insufficient when
    different optimizers share a bucket. ``weight_dtype`` identifies separate
    compute-weight transfer slot families; byte counts are still explicit.
    """

    id: str
    weight_bytes: int
    gradient_bytes: int
    optimizer_state_bytes: int = 0
    optimizer_seconds: float = 0.0
    optimizer_workspace_bytes: int = 0
    weight_dtype: str = "float32"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Parameter id cannot be empty")
        for name in ("weight_bytes", "gradient_bytes", "optimizer_state_bytes",
                     "optimizer_workspace_bytes"):
            _nonnegative_integer(name, getattr(self, name))
        _nonnegative_seconds("optimizer_seconds", self.optimizer_seconds)
        if self.weight_dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError("weight_dtype must describe a supported compute-weight storage dtype")


@dataclass(frozen=True)
class InvocationProfile:
    """One execution site; repeated sites may reference the same parameters.

    ``activation_bytes`` is the retained storage per outstanding microbatch
    under the selected activation policy. ``workspace_bytes`` excludes retained
    activations. Times include the block's measured computation and any local
    communication that cannot overlap with it. ``output_bytes`` sizes a PP
    boundary; its backward gradient is assumed the same size in this model.
    Backward duration includes replay only when activation_policy="recompute".
    """

    id: str
    parameters: tuple[str, ...]
    forward_seconds: float
    backward_seconds: float
    activation_bytes: int = 0
    workspace_bytes: int = 0
    output_bytes: int = 0
    activation_policy: str = "recompute"

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Invocation id cannot be empty")
        if self.activation_policy not in ("recompute", "retain"):
            raise ValueError("activation_policy must be 'recompute' or 'retain'")
        if len(set(self.parameters)) != len(self.parameters):
            raise ValueError(f"Invocation {self.id!r} repeats a parameter id")
        for name in ("forward_seconds", "backward_seconds"):
            _nonnegative_seconds(name, getattr(self, name))
        for name in ("activation_bytes", "workspace_bytes", "output_bytes"):
            _nonnegative_integer(name, getattr(self, name))


@dataclass(frozen=True)
class BandwidthProfile:
    """Sustained bandwidth measured under the intended concurrent workload."""

    h2d_bytes_per_second: float | None = None
    pipeline_bytes_per_second: float | None = None

    def __post_init__(self) -> None:
        for name in ("h2d_bytes_per_second", "pipeline_bytes_per_second"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive when supplied")


@dataclass(frozen=True)
class PlacementConfig:
    """Memory limits and conservative scheduling assumptions for one candidate.

    All gradients stay on GPU; optimizer state lives on CPU. ``streaming_slots``
    includes the currently used weight window and prefetched windows. The
    runtime must enforce that bound. CPU optimizer state is reported unsharded;
    use ``assign_optimizer_owners`` to account for its DP sharding separately.

    Overlap fractions refer only to the explicitly modeled H2D/PP traffic.
    Defaults charge its full cost. Unknown required bandwidth is rejected rather
    than silently treated as a free transfer.
    """

    stage_memory_bytes: tuple[int, ...]
    microbatches: int
    residency: Mapping[str, str] = field(default_factory=dict)
    streaming_slots: int = 2
    optimizer_slots: int = 1
    fixed_workspace_bytes: int = 0
    bandwidth: BandwidthProfile = field(default_factory=BandwidthProfile)
    h2d_overlap_fraction: float = 0.0
    pipeline_overlap_fraction: float = 0.0
    data_parallel_degree: int = 1

    def __post_init__(self) -> None:
        if not self.stage_memory_bytes:
            raise ValueError("At least one pipeline stage is required")
        for size in self.stage_memory_bytes:
            _nonnegative_integer("stage memory", size)
        for name in ("microbatches", "streaming_slots", "optimizer_slots",
                     "data_parallel_degree"):
            value = getattr(self, name)
            _nonnegative_integer(name, value)
            if value == 0:
                raise ValueError(f"{name} must be positive")
        _nonnegative_integer("fixed_workspace_bytes", self.fixed_workspace_bytes)
        for name in ("h2d_overlap_fraction", "pipeline_overlap_fraction"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if any(value not in ("resident", "streamed") for value in self.residency.values()):
            raise ValueError("Residency must be 'resident' or 'streamed'")


@dataclass(frozen=True)
class StagePlacement:
    """Modeled stage capacity and recurring traffic.

    retained_weight_bytes is also the one-time cache H2D size per step;
    h2d_bytes_per_microbatch counts only uncached recurring transfers.
    """

    stage: int
    start: int
    stop: int
    invocations: tuple[str, ...]
    parameters: tuple[str, ...]
    resident_weight_bytes: int
    gradient_bytes: int
    streaming_buffer_bytes: int
    activation_bytes: int
    workspace_bytes: int
    cpu_weight_backing_bytes: int
    cpu_optimizer_bytes_unsharded: int
    max_live_microbatches: int
    forward_seconds: float
    backward_seconds: float
    h2d_bytes_per_microbatch: int
    pipeline_bytes_per_microbatch: int
    retained_weight_bytes: int = 0

    @property
    def peak_gpu_bytes(self) -> int:
        return (self.resident_weight_bytes + self.gradient_bytes +
                self.streaming_buffer_bytes + self.retained_weight_bytes +
                self.activation_bytes + self.workspace_bytes)

    @property
    def service_seconds(self) -> float:
        return self.forward_seconds + self.backward_seconds


@dataclass(frozen=True)
class PlacementPlan:
    stages: tuple[StagePlacement, ...]
    schedule: PipelineScheduleView
    data_parallel_degree: int

    @property
    def bottleneck_seconds(self) -> float:
        return max(stage.service_seconds for stage in self.stages)

    @property
    def estimated_step_seconds(self) -> float:
        """Critical path of profiled operations; excludes optimizer and DP sync.

        H2D/PP cost is charged to operations using the configured overlap
        fractions. Shared link contention across stages is not simulated here.
        Boundary cost is charged to both endpoints, making this a conservative
        estimate rather than an exact communication schedule.
        """
        deps = self.schedule.dependencies()
        finishes: dict[str, float] = {}
        for op in self.schedule.topological_order():
            stage = self.stages[op.stage]
            if op.phase not in {"forward", "backward"}:
                raise ValueError("This placement cost model accepts forward/backward phases only")
            duration = (stage.forward_seconds if op.phase == "forward" else stage.backward_seconds)
            finishes[op.id] = max((finishes[key] for key in deps[op.id]), default=0.0) + duration
        return max(finishes.values(), default=0.0)


def partition_pipeline(
    parameters: Sequence[ParameterProfile],
    invocations: Sequence[InvocationProfile],
    config: PlacementConfig,
    *, schedule_factory: Callable[[int, int], PipelineScheduleView],
) -> PlacementPlan:
    """Minimax contiguous partition with shared-parameter affinity constraints.

    Every use of a shared parameter stays in a single stage. This explicitly
    avoids silently replicating shared weights and inventing missing gradient
    synchronization. A model that needs cross-stage sharing must supply a
    separate explicit replication/communication plan instead.

    The caller supplies ``schedule_factory(stages, microbatches)``. Placement
    consumes its dependency/liveness view and never selects a training policy
    or imports the training package. This cost model describes forward and
    backward work; supplying a policy does not change its numerical model.
    """
    parameter_map = {parameter.id: parameter for parameter in parameters}
    if len(parameter_map) != len(parameters):
        raise ValueError("Parameter ids must be unique")
    if not invocations or len({op.id for op in invocations}) != len(invocations):
        raise ValueError("Invocation ids must be unique and nonempty")
    if set(config.residency) - parameter_map.keys():
        raise ValueError("Residency references unknown parameters")
    first: dict[str, int] = {}
    last: dict[str, int] = {}
    for index, operation in enumerate(invocations):
        for key in operation.parameters:
            if key not in parameter_map:
                raise ValueError(f"Invocation {operation.id} references unknown parameter {key}")
            first.setdefault(key, index)
            last[key] = index
    if parameter_map.keys() != first.keys():
        raise ValueError("Every parameter profile must be used by an invocation")
    count, num_stages = len(invocations), len(config.stage_memory_bytes)
    if num_stages > count:
        raise InfeasiblePlacementError("Cannot create more nonempty stages than invocations")
    legal_cuts = {cut for cut in range(count + 1)
                  if not any(first[key] < cut <= last[key] for key in first)}
    schedule = schedule_factory(num_stages, config.microbatches)
    if schedule.stages != num_stages or schedule.microbatches != config.microbatches:
        raise ValueError("Schedule dimensions must match the placement candidate")
    schedule.validate()

    def segment(stage: int, start: int, stop: int) -> StagePlacement:
        operations = invocations[start:stop]
        keys = tuple(sorted({key for operation in operations for key in operation.parameters}))
        streamed = {key for key in keys if config.residency.get(key, "resident") == "streamed"}
        cached = {key for operation in operations if operation.activation_policy == "retain"
                  for key in operation.parameters if key in streamed}
        retained_weights = sum(parameter_map[key].weight_bytes for key in cached)
        resident_bytes = sum(parameter_map[key].weight_bytes for key in keys if key not in streamed)
        streamed_working_sets = [sum(parameter_map[key].weight_bytes for key in operation.parameters
                                    if key in streamed - cached) for operation in operations]
        stream_buffer = max(streamed_working_sets, default=0) * config.streaming_slots
        # Recurring transfers reload uncached streamed weights for F and B.
        # The shared retained cache loads once per step, not per microbatch.
        h2d_bytes = 2 * sum(streamed_working_sets)
        peak_live = schedule.max_live_microbatches(stage)
        activation = peak_live * sum(operation.activation_bytes for operation in operations)
        workspace = (config.fixed_workspace_bytes +
                     max((operation.workspace_bytes for operation in operations), default=0) +
                     config.optimizer_slots *
                     max((parameter_map[key].optimizer_workspace_bytes for key in keys), default=0))
        # Charge both directions at both boundaries. This intentionally models
        # serial boundary traffic, before the caller's measured overlap factor.
        boundary_bytes = ((invocations[start - 1].output_bytes if start else 0) +
                          (operations[-1].output_bytes if stop < count else 0))
        pipeline_bytes = 2 * boundary_bytes
        h2d_seconds = cache_seconds = pipeline_seconds = 0.0
        if h2d_bytes or retained_weights:
            bandwidth = config.bandwidth.h2d_bytes_per_second
            if bandwidth is None:
                raise ValueError("Streamed parameters require a measured H2D bandwidth")
            h2d_seconds = h2d_bytes / bandwidth * (1 - config.h2d_overlap_fraction)
            cache_seconds = retained_weights / config.microbatches / bandwidth * (1 - config.h2d_overlap_fraction)
        if pipeline_bytes:
            bandwidth = config.bandwidth.pipeline_bytes_per_second
            if bandwidth is None:
                raise ValueError("PP boundary tensors require a measured pipeline bandwidth")
            pipeline_seconds = pipeline_bytes / bandwidth * (1 - config.pipeline_overlap_fraction)
        transfer_half = (h2d_seconds + pipeline_seconds) / 2
        return StagePlacement(
            stage, start, stop, tuple(operation.id for operation in operations), keys,
            resident_bytes, sum(parameter_map[key].gradient_bytes for key in keys),
            stream_buffer, activation, workspace,
            sum(parameter_map[key].weight_bytes for key in streamed),
            sum(parameter_map[key].optimizer_state_bytes for key in keys), peak_live,
            sum(operation.forward_seconds for operation in operations) + transfer_half + cache_seconds,
            sum(operation.backward_seconds for operation in operations) + transfer_half,
            h2d_bytes, pipeline_bytes, retained_weight_bytes=retained_weights,
        )

    # State: (number of placed stages, consumed invocation prefix). The tuple of
    # cut points gives deterministic tie-breaking without relying on dict order.
    best: dict[tuple[int, int], tuple[float, tuple[int, ...], tuple[StagePlacement, ...]]] = {
        (0, 0): (0.0, (), ())
    }
    for stage in range(num_stages):
        # The last stage must consume the remaining invocations. Evaluating
        # shorter prefixes invents outgoing PP boundaries that no complete
        # placement can use, including when there is only one stage.
        stops = ((count,) if stage == num_stages - 1 else
                 range(stage + 1, count - (num_stages - stage - 1) + 1))
        for stop in stops:
            if stop not in legal_cuts:
                continue
            for start in range(stage, stop):
                previous = best.get((stage, start))
                if previous is None:
                    continue
                placement = segment(stage, start, stop)
                if placement.peak_gpu_bytes > config.stage_memory_bytes[stage]:
                    continue
                candidate = (max(previous[0], placement.service_seconds),
                             previous[1] + (stop,), previous[2] + (placement,))
                current = best.get((stage + 1, stop))
                if current is None or candidate[:2] < current[:2]:
                    best[(stage + 1, stop)] = candidate
    result = best.get((num_stages, count))
    if result is None:
        raise InfeasiblePlacementError(
            "No feasible contiguous placement satisfies memory and shared-parameter affinity")
    return PlacementPlan(result[2], schedule, config.data_parallel_degree)


def search_pipeline_plans(
    parameters: Sequence[ParameterProfile],
    invocations: Sequence[InvocationProfile],
    candidates: Sequence[PlacementConfig],
    *, schedule_factory: Callable[[int, int], PipelineScheduleView],
) -> tuple[PlacementPlan, ...]:
    """Rank feasible candidates for equal global work and equal worker counts.

    ``microbatches * DP`` and ``PP * DP`` must match across candidates. For fixed
    microbatch shape, this prevents comparing different batch sizes or hardware
    allocations when changing PP. All candidates must describe that same shape.
    Infeasible memory/affinity placements are skipped; malformed inputs fail.
    The same explicit ``schedule_factory`` is evaluated for each candidate.
    """
    if not candidates:
        raise ValueError("At least one candidate is required")
    workloads = {(item.microbatches * item.data_parallel_degree,
                  len(item.stage_memory_bytes) * item.data_parallel_degree)
                 for item in candidates}
    if len(workloads) != 1:
        raise ValueError("Candidates must preserve global microbatch count and worker count")
    plans: list[PlacementPlan] = []
    for config in candidates:
        try:
            plans.append(partition_pipeline(parameters, invocations, config, schedule_factory=schedule_factory))
        except InfeasiblePlacementError:
            continue
    if not plans:
        raise InfeasiblePlacementError("No candidate has a feasible placement")
    return tuple(sorted(plans, key=lambda plan: (
        plan.estimated_step_seconds, len(plan.stages), tuple(stage.stop for stage in plan.stages))))


@dataclass(frozen=True)
class OwnerAssignment:
    owners: Mapping[str, int]
    state_bytes_by_rank: Mapping[int, int]
    seconds_by_rank: Mapping[int, float]


def assign_optimizer_owners(
    parameters: Sequence[ParameterProfile],
    ranks: Sequence[int],
    *,
    balance_by: str = "state_bytes",
    state_memory_limits: Mapping[int, int] | None = None,
) -> OwnerAssignment:
    """Deterministic largest-first assignment of complete optimization units.

    No matrix is flattened or split. Ranks are global ranks supplied from the
    parameter's actual replica group. State limits are owner CPU limits, not GPU
    limits. This greedy algorithm is a heuristic and may reject a packing that
    a more expensive search could satisfy.
    """
    if not ranks or len(set(ranks)) != len(ranks) or any(
        isinstance(rank, bool) or not isinstance(rank, int) or rank < 0 for rank in ranks
    ):
        raise ValueError("Ranks must be unique nonnegative integers")
    if len({parameter.id for parameter in parameters}) != len(parameters):
        raise ValueError("Parameter ids must be unique")
    if balance_by not in ("state_bytes", "compute_seconds"):
        raise ValueError("balance_by must be 'state_bytes' or 'compute_seconds'")
    if state_memory_limits is not None:
        if set(state_memory_limits) != set(ranks):
            raise ValueError("State memory limits must cover exactly the owner ranks")
        for size in state_memory_limits.values():
            _nonnegative_integer("state memory limit", size)
    ordered_ranks = sorted(ranks)
    sizes = {rank: 0 for rank in ordered_ranks}
    seconds = {rank: 0.0 for rank in ordered_ranks}
    owners: dict[str, int] = {}

    def cost(parameter: ParameterProfile) -> float:
        return (parameter.optimizer_state_bytes if balance_by == "state_bytes"
                else parameter.optimizer_seconds)

    for parameter in sorted(parameters, key=lambda item: (-cost(item), item.id)):
        feasible = [rank for rank in ordered_ranks if state_memory_limits is None or
                    sizes[rank] + parameter.optimizer_state_bytes <= state_memory_limits[rank]]
        if not feasible:
            raise ValueError(f"No owner can accommodate optimizer state for {parameter.id}")
        rank = min(feasible, key=lambda candidate: (
            sizes[candidate] if balance_by == "state_bytes" else seconds[candidate],
            sizes[candidate], candidate))
        owners[parameter.id] = rank
        sizes[rank] += parameter.optimizer_state_bytes
        seconds[rank] += parameter.optimizer_seconds
    return OwnerAssignment(owners, sizes, seconds)

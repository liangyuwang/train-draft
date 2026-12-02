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

from ..schedule_contracts import PipelineScheduleView


# Re-export the established module-level profile imports for compatibility.
from .profiles import (
    BandwidthProfile, InfeasiblePlacementError, InvocationProfile, ParameterProfile,
    _nonnegative_integer,
)
from .cost_model import ProfileModel, segment_cost, streaming_buffer_bytes, workspace_bytes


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
    model = ProfileModel(parameters, invocations, config.residency)
    count, num_stages = len(model.invocations), len(config.stage_memory_bytes)
    if num_stages > count:
        raise InfeasiblePlacementError("Cannot create more nonempty stages than invocations")
    legal_cuts = frozenset(model.legal_cuts)
    schedule = schedule_factory(num_stages, config.microbatches)
    if schedule.stages != num_stages or schedule.microbatches != config.microbatches:
        raise ValueError("Schedule dimensions must match the placement candidate")
    schedule.validate()

    def segment(stage: int, start: int, stop: int) -> StagePlacement:
        profile = model.segment(start, stop)
        cost = segment_cost(profile, config.bandwidth, config.microbatches,
                            h2d_overlap_fraction=config.h2d_overlap_fraction,
                            pipeline_overlap_fraction=config.pipeline_overlap_fraction)
        peak_live = schedule.max_live_microbatches(stage)
        return StagePlacement(
            stage=stage, start=start, stop=stop, invocations=profile.invocations,
            parameters=profile.parameters, resident_weight_bytes=profile.resident_weight_bytes,
            gradient_bytes=profile.gradient_bytes,
            streaming_buffer_bytes=streaming_buffer_bytes((profile,), config.streaming_slots),
            activation_bytes=peak_live * profile.activation_bytes,
            workspace_bytes=workspace_bytes((profile,), config.optimizer_slots, config.fixed_workspace_bytes),
            cpu_weight_backing_bytes=profile.cpu_weight_backing_bytes,
            cpu_optimizer_bytes_unsharded=profile.cpu_optimizer_bytes_unsharded,
            max_live_microbatches=peak_live, forward_seconds=cost.forward_seconds,
            backward_seconds=cost.backward_seconds, h2d_bytes_per_microbatch=cost.h2d_bytes_per_microbatch,
            pipeline_bytes_per_microbatch=cost.pipeline_bytes_per_microbatch,
            retained_weight_bytes=profile.retained_weight_bytes,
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

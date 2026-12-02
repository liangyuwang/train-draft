"""Profile-driven contiguous chunks with shared physical-rank budgets.

No training policy or tensor runtime is imported. The caller supplies a schedule
factory and profiles after module-level partitioning. A representative model
path is repeated across physical paths; use conservative profiles when their
costs differ. This extends the existing placement profile model: gradients are
device resident, authoritative optimizer state/master weights are on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import combinations
import math
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from ..core.communication import ParallelLayout, as_parallel_topology
from ..core.pipeline_layout import PipelineLayout
from ..core.schedules import VirtualPipelineScheduleView
from .placement import (
    BandwidthProfile, InfeasiblePlacementError, InvocationProfile, ParameterProfile,
    _nonnegative_integer,
)


class PipelineSearchLimitError(ValueError):
    """A bounded search found no feasible candidate; infeasibility is unproven."""


@dataclass(frozen=True)
class VirtualPipelineConfig:
    """One explicit VPP candidate and its physical device memory limits.

    Limits cover the modeled payload, not allocator overhead. Reserve targets,
    input conversion, communication workspaces and unmodeled allocations in
    fixed_workspace_bytes or subtract them from the supplied limits. Input
    payload size is explicit; internal boundary sizes come from output_bytes.
    max_candidates bounds complete partitions evaluated, not model size.
    """

    rank_memory_bytes: Mapping[int, int]
    microbatches: int
    virtual_chunks: int = 2
    residency: Mapping[str, str] = field(default_factory=dict)
    streaming_slots: int = 2
    optimizer_slots: int = 1
    fixed_workspace_bytes: int = 0
    input_bytes: int = 0
    bandwidth: BandwidthProfile = field(default_factory=BandwidthProfile)
    h2d_overlap_fraction: float = 0.0
    pipeline_overlap_fraction: float = 0.0
    max_candidates: int = 4096

    def __post_init__(self) -> None:
        if not isinstance(self.rank_memory_bytes, Mapping) or not self.rank_memory_bytes:
            raise ValueError("rank_memory_bytes must describe physical rank capacities")
        for rank, capacity in self.rank_memory_bytes.items():
            _nonnegative_integer("rank", rank)
            _nonnegative_integer("rank memory", capacity)
        for name in ("microbatches", "virtual_chunks", "streaming_slots", "optimizer_slots", "max_candidates"):
            value = getattr(self, name)
            _nonnegative_integer(name, value)
            if not value:
                raise ValueError(f"{name} must be positive")
        for name in ("fixed_workspace_bytes", "input_bytes"):
            _nonnegative_integer(name, getattr(self, name))
        if not isinstance(self.bandwidth, BandwidthProfile):
            raise TypeError("bandwidth must be a BandwidthProfile")
        for name in ("h2d_overlap_fraction", "pipeline_overlap_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Overlap fractions must be finite and in [0, 1]")
        if not isinstance(self.residency, Mapping) or any(value not in {"resident", "streamed"} for value in self.residency.values()):
            raise ValueError("residency must map parameter IDs to resident or streamed")
        object.__setattr__(self, "rank_memory_bytes", MappingProxyType(dict(sorted(self.rank_memory_bytes.items()))))
        object.__setattr__(self, "residency", MappingProxyType(dict(self.residency)))


@dataclass(frozen=True)
class PipelineRankMemory:
    rank: int
    logical_stages: tuple[int, ...]
    limit_bytes: int
    resident_weight_bytes: int
    gradient_bytes: int
    retained_weight_bytes: int
    streaming_buffer_bytes: int
    activation_bytes: int
    boundary_buffer_bytes: int
    workspace_bytes: int
    cpu_weight_backing_bytes: int
    cpu_optimizer_bytes_unsharded: int

    @property
    def modeled_device_bytes(self) -> int:
        return (self.resident_weight_bytes + self.gradient_bytes + self.retained_weight_bytes
                + self.streaming_buffer_bytes + self.activation_bytes
                + self.boundary_buffer_bytes + self.workspace_bytes)


@dataclass(frozen=True)
class VirtualPipelinePlan:
    layout: PipelineLayout
    # Stop offsets of all logical chunks, including the model's final offset.
    cuts: tuple[int, ...]
    # F/B operation costs include explicitly charged H2D and PP traffic.
    stage_costs: tuple[tuple[float, float], ...]
    rank_memory: tuple[PipelineRankMemory, ...]
    estimated_step_seconds: float
    evaluated_candidates: int
    feasible_candidates: int
    total_partitions: int
    search_complete: bool
    selection: str

    @property
    def assumptions(self) -> tuple[str, ...]:
        return (
            "Representative post-module-partition profiles are repeated on every PP path.",
            "Gradient payloads reside on device; authoritative optimizer/master payloads reside on CPU.",
            "Time estimates cover the complete forward/backward schedule, excluding optimizer and DP synchronization.",
            "H2D and PP costs use declared overlap fractions, not inferred hardware overlap.",
            "Retained-weight cache H2D is amortized across microbatches in the operation cost model.",
            "Boundary memory conservatively retains all possible outbound payloads for the step.",
            "Optimizer scratch sums declared per-parameter bounds per slot; profiles must include packed state-schema padding.",
            "Targets, publication buffers, allocator overhead and unprofiled workspace require an explicit memory reserve.",
        )


_ScheduleFactory = Callable[[int, int, int], VirtualPipelineScheduleView]


class _Problem:
    def __init__(self, parameters: Sequence[ParameterProfile], invocations: Sequence[InvocationProfile],
                 topology: ParallelLayout, config: VirtualPipelineConfig, factory: _ScheduleFactory) -> None:
        if not isinstance(config, VirtualPipelineConfig):
            raise TypeError("config must be a VirtualPipelineConfig")
        if any(not isinstance(item, ParameterProfile) for item in parameters):
            raise TypeError("parameters must contain ParameterProfile values")
        if any(not isinstance(item, InvocationProfile) for item in invocations):
            raise TypeError("invocations must contain InvocationProfile values")
        self.topology = as_parallel_topology(topology)
        self.config = config
        self.parameters = {item.id: item for item in parameters}
        self.calls = tuple(invocations)
        if not self.parameters or len(self.parameters) != len(parameters):
            raise ValueError("Parameter profiles must be nonempty and unique")
        if not self.calls or len({call.id for call in self.calls}) != len(self.calls):
            raise ValueError("Invocation profiles must be nonempty and unique")
        if set(config.residency) - self.parameters.keys():
            raise ValueError("Residency references unknown parameters")
        if set(config.rank_memory_bytes) != set(range(self.topology.world_size)):
            raise ValueError("rank_memory_bytes must cover every physical global rank exactly once")
        first, last = {}, {}
        for index, call in enumerate(self.calls):
            for key in call.parameters:
                if key not in self.parameters:
                    raise ValueError(f"Unknown profile parameter {key!r}")
                first.setdefault(key, index)
                last[key] = index
        if set(first) != set(self.parameters):
            raise ValueError("Every parameter profile must be used")
        self.logical_stages = self.topology.pp_degree * config.virtual_chunks
        self.legal_cuts = tuple(cut for cut in range(1, len(self.calls))
                                if not any(first[key] < cut <= last[key] for key in first))
        if len(self.legal_cuts) < self.logical_stages - 1:
            raise InfeasiblePlacementError("Not enough nonempty chunks satisfying shared-parameter affinity")
        self.total_partitions = math.comb(len(self.legal_cuts), self.logical_stages - 1)
        self.schedule = factory(self.topology.pp_degree, config.microbatches, config.virtual_chunks)
        if (self.schedule.physical_stages != self.topology.pp_degree
                or self.schedule.stages != self.logical_stages
                or self.schedule.microbatches != config.microbatches):
            raise ValueError("Schedule dimensions must match the VPP candidate")
        self.schedule.validate()
        self.operations = tuple(self.schedule.topological_order())
        self.dependencies = self.schedule.dependencies()
        self.slots = tuple(self.schedule.activation_slots(stage) for stage in range(self.topology.pp_degree))
        self._segment_cache = {}

    def _segment(self, start: int, stop: int) -> dict:
        key = start, stop
        if key in self._segment_cache:
            return self._segment_cache[key]
        calls = self.calls[start:stop]
        keys = {key for call in calls for key in call.parameters}
        streamed = {key for key in keys if self.config.residency.get(key, "resident") == "streamed"}
        cached = {key for call in calls if call.activation_policy == "retain" for key in call.parameters if key in streamed}
        working = tuple(sum(self.parameters[key].weight_bytes for key in call.parameters if key in streamed - cached)
                        for call in calls)
        working_by_dtype = {dtype: max((sum(self.parameters[key].weight_bytes for key in call.parameters
            if key in streamed - cached and self.parameters[key].weight_dtype == dtype) for call in calls), default=0)
            for dtype in {self.parameters[key].weight_dtype for key in streamed - cached}}
        retained = sum(self.parameters[key].weight_bytes for key in cached)
        incoming = self.calls[start - 1].output_bytes if start else self.config.input_bytes
        outgoing = calls[-1].output_bytes if stop < len(self.calls) else 0
        wire = (incoming if start else 0) + outgoing
        # P=1 has local virtual boundaries and no physical PP wire traffic.
        if self.topology.pp_degree == 1:
            wire = 0
        h2d = sum(working)
        if (h2d or retained) and self.config.bandwidth.h2d_bytes_per_second is None:
            raise ValueError("Streamed parameters require a measured H2D bandwidth")
        if wire and self.config.bandwidth.pipeline_bytes_per_second is None:
            raise ValueError("PP boundaries require a measured pipeline bandwidth")
        transfer = ((h2d / self.config.bandwidth.h2d_bytes_per_second * (1 - self.config.h2d_overlap_fraction)) if h2d else 0)
        transfer += ((wire / self.config.bandwidth.pipeline_bytes_per_second * (1 - self.config.pipeline_overlap_fraction)) if wire else 0)
        cache = (retained / self.config.microbatches / self.config.bandwidth.h2d_bytes_per_second
                 * (1 - self.config.h2d_overlap_fraction)) if retained else 0
        result = dict(
            keys=keys, resident=sum(self.parameters[key].weight_bytes for key in keys - streamed),
            gradient=sum(self.parameters[key].gradient_bytes for key in keys), retained=retained,
            working_by_dtype=working_by_dtype, activation=sum(call.activation_bytes for call in calls),
            workspace=max((call.workspace_bytes for call in calls), default=0),
            optim_workspace=sum(self.parameters[key].optimizer_workspace_bytes for key in keys),
            cpu_backing=sum(self.parameters[key].weight_bytes for key in keys),
            cpu_state=sum(self.parameters[key].optimizer_state_bytes for key in keys),
            incoming=incoming, outgoing=outgoing,
            forward=sum(call.forward_seconds for call in calls) + transfer + cache,
            backward=sum(call.backward_seconds for call in calls) + transfer,
        )
        self._segment_cache[key] = result
        return result

    def evaluate(self, cuts: Sequence[int]) -> VirtualPipelinePlan:
        cuts = tuple(cuts)
        if (len(cuts) != self.logical_stages or any(type(cut) is not int for cut in cuts)
                or cuts[-1] != len(self.calls) or tuple(sorted(set(cuts))) != cuts
                or not set(cuts[:-1]) <= set(self.legal_cuts)):
            raise ValueError("cuts must be increasing legal chunk stops ending at the model length")
        starts = (0, *cuts[:-1])
        segments = tuple(self._segment(start, stop) for start, stop in zip(starts, cuts))
        chunk_ids = tuple(tuple(call.id for call in self.calls[start:stop]) for start, stop in zip(starts, cuts))
        physical = self.topology.pp_degree
        layout = PipelineLayout(self.topology, self.config.virtual_chunks,
            tuple(tuple(chunk_ids[stage] for stage in range(self.topology.stage_of(rank), self.logical_stages, physical))
                  for rank in range(self.topology.world_size)))
        memory = []
        for rank in range(self.topology.world_size):
            hosted = layout.stages_for_rank(rank)
            local = [segments[stage] for stage in hosted]
            slot_activation, slot_inputs = {}, {}
            for (stage, _), slot in self.slots[self.topology.stage_of(rank)].items():
                slot_activation[slot] = max(slot_activation.get(slot, 0), segments[stage]["activation"])
                slot_inputs[slot] = max(slot_inputs.get(slot, 0), segments[stage]["incoming"])
            # Incoming activations follow shared physical slots; output-gradient
            # receives use the compiler's two-operation window. Counting all
            # outbound sources is deliberately conservative and avoids assuming
            # that communication completion coincides with compute retirement.
            outbound = self.config.microbatches * sum(item["outgoing"] + item["incoming"] for item in local)
            boundary = sum(slot_inputs.values()) + 2 * max((item["outgoing"] for item in local), default=0) + outbound
            report = PipelineRankMemory(rank, hosted, self.config.rank_memory_bytes[rank],
                sum(item["resident"] for item in local), sum(item["gradient"] for item in local),
                sum(item["retained"] for item in local),
                self.config.streaming_slots * sum(max(item["working_by_dtype"].get(dtype, 0) for item in local)
                    for dtype in {dtype for item in local for dtype in item["working_by_dtype"]}),
                sum(slot_activation.values()), boundary,
                self.config.fixed_workspace_bytes + max((item["workspace"] for item in local), default=0)
                + self.config.optimizer_slots * sum(item["optim_workspace"] for item in local),
                sum(item["cpu_backing"] for item in local), sum(item["cpu_state"] for item in local))
            if report.modeled_device_bytes > report.limit_bytes:
                raise InfeasiblePlacementError(f"Physical rank {rank} needs {report.modeled_device_bytes} modeled bytes, "
                                               f"exceeding {report.limit_bytes}; all chunks share this budget")
            memory.append(report)
        costs = tuple((item["forward"], item["backward"]) for item in segments)
        finishes = {}
        for op in self.operations:
            if op.phase not in {"forward", "backward"}:
                raise ValueError("VPP profile model requires forward/backward operations")
            duration = costs[op.stage][int(op.phase == "backward")]
            finishes[op.id] = max((finishes[key] for key in self.dependencies[op.id]), default=0) + duration
        seconds = max(finishes.values(), default=0)
        if not math.isfinite(seconds):
            raise ValueError("Profile durations overflow the estimated schedule time")
        return VirtualPipelinePlan(layout, cuts, costs, tuple(memory), seconds, 1, 1,
                                   self.total_partitions, self.total_partitions == 1, "explicit")


def _combination_at(values: tuple[int, ...], count: int, index: int) -> tuple[int, ...]:
    """Unrank one lexicographic combination without enumerating its predecessors."""
    selected, start = [], 0
    for remaining in range(count, 0, -1):
        for position in range(start, len(values) - remaining + 1):
            size = math.comb(len(values) - position - 1, remaining - 1)
            if index < size:
                selected.append(values[position])
                start = position + 1
                break
            index -= size
    return tuple(selected)


def _candidates(problem: _Problem):
    count, cap = problem.logical_stages - 1, problem.config.max_candidates
    if problem.total_partitions <= cap:
        yield from combinations(problem.legal_cuts, count)
        return
    # Seed with cumulative work balance, then cover the full combinatorial
    # space at deterministic quantiles. A bounded search is explicitly reported
    # as incomplete; it cannot prove optimality or infeasibility.
    weights = [call.forward_seconds + call.backward_seconds for call in problem.calls]
    cumulative, running = [0.0], 0.0
    for weight in weights:
        running += weight
        cumulative.append(running)
    chosen, begin = [], 0
    for index in range(count):
        target = running * (index + 1) / problem.logical_stages
        possible = range(begin, len(problem.legal_cuts) - (count - index) + 1)
        position = min(possible, key=lambda position: (abs(cumulative[problem.legal_cuts[position]] - target), position))
        chosen.append(problem.legal_cuts[position])
        begin = position + 1
    seen = {tuple(chosen)}
    yield tuple(chosen)
    for index in range(cap - 1):
        rank = index * (problem.total_partitions - 1) // max(1, cap - 2)
        candidate = _combination_at(problem.legal_cuts, count, rank)
        if candidate not in seen:
            seen.add(candidate)
            yield candidate


def evaluate_virtual_pipeline(
    parameters: Sequence[ParameterProfile], invocations: Sequence[InvocationProfile],
    topology: ParallelLayout, config: VirtualPipelineConfig, *, cuts: Sequence[int],
    schedule_factory: _ScheduleFactory,
) -> VirtualPipelinePlan:
    """Validate manual chunk boundaries with the same physical-rank cost model."""
    return _Problem(parameters, invocations, topology, config, schedule_factory).evaluate(cuts)


def partition_virtual_pipeline(
    parameters: Sequence[ParameterProfile], invocations: Sequence[InvocationProfile],
    topology: ParallelLayout, config: VirtualPipelineConfig, *, schedule_factory: _ScheduleFactory,
) -> VirtualPipelinePlan:
    """Choose whole-block boundaries by the full profiled schedule critical path.

    Small candidate spaces are exhaustive. Larger spaces use a work-balanced
    seed and deterministic combinatorial sampling, bounded by max_candidates.
    Result.search_complete distinguishes a cost-model optimum from a sampled
    choice. A failed incomplete search raises PipelineSearchLimitError.
    """
    problem = _Problem(parameters, invocations, topology, config, schedule_factory)
    best = None
    evaluated = feasible = 0
    for boundaries in _candidates(problem):
        evaluated += 1
        try:
            candidate = problem.evaluate((*boundaries, len(problem.calls)))
        except InfeasiblePlacementError:
            continue
        feasible += 1
        score = (candidate.estimated_step_seconds, max(item.modeled_device_bytes for item in candidate.rank_memory), candidate.cuts)
        if best is None or score < best[0]:
            best = score, candidate
    complete = evaluated == problem.total_partitions
    if best is None:
        if not complete:
            raise PipelineSearchLimitError(f"No feasible partition among {evaluated} of {problem.total_partitions} candidates; "
                                           "increase max_candidates or provide explicit cuts; infeasibility is unproven")
        raise InfeasiblePlacementError("No feasible VPP partition satisfies shared physical-rank memory budgets")
    return replace(best[1], evaluated_candidates=evaluated, feasible_candidates=feasible,
                   search_complete=complete, selection="exhaustive" if complete else "bounded")


def search_virtual_pipeline_plans(
    parameters: Sequence[ParameterProfile], invocations: Sequence[InvocationProfile],
    topology: ParallelLayout, candidates: Sequence[VirtualPipelineConfig], *, schedule_factory: _ScheduleFactory,
) -> tuple[VirtualPipelinePlan, ...]:
    """Rank explicit V/config candidates for the same physical ranks and workload.

    Inconclusive bounded failures are propagated instead of silently dropping a
    potentially better candidate. Exhaustively proven infeasible cases may skip.
    """
    if not candidates or len({candidate.microbatches for candidate in candidates}) != 1:
        raise ValueError("Candidates must be nonempty and preserve the microbatch workload")
    plans = []
    for config in candidates:
        try:
            plans.append(partition_virtual_pipeline(parameters, invocations, topology, config,
                                                    schedule_factory=schedule_factory))
        except InfeasiblePlacementError:
            continue
    if not plans:
        raise InfeasiblePlacementError("No VPP candidate has a feasible placement")
    return tuple(sorted(plans, key=lambda plan: (plan.estimated_step_seconds, plan.layout.virtual_chunks, plan.cuts)))

"""Pure synchronous training schedules; no runtime or model imports."""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache


def _nonnegative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


class Phase(str, Enum):
    FORWARD = "forward"
    BACKWARD = "backward"


@dataclass(frozen=True)
class PipelineOperation:
    stage: int
    microbatch: int
    phase: Phase

    @property
    def id(self) -> str:
        return f"stage{self.stage}.mb{self.microbatch}.{self.phase.value}"


@dataclass(frozen=True)
class PipelineSchedule:
    """Local 1F1B orders plus explicit data and gradient dependencies.

    A caller lowers a cross-stage dependency into matched send/recv operations.
    These operations are logical block calls, not CUDA or NCCL launches. All
    microbatches use the same parameter version; updating between operations
    would change this synchronous training contract.
    """

    stages: int
    microbatches: int
    per_stage: tuple[tuple[PipelineOperation, ...], ...]
    # Logical stages can share one device. This order, rather than each
    # chunk's projection alone, defines the physical compute dependencies.
    per_rank: tuple[tuple[PipelineOperation, ...], ...] = ()

    @property
    def physical_stages(self) -> int:
        return len(self.per_rank) if self.per_rank else self.stages

    def dependencies(self) -> dict[str, tuple[str, ...]]:
        result: dict[str, tuple[str, ...]] = {}
        for operations in (self.per_rank or self.per_stage):
            previous: str | None = None
            for operation in operations:
                stage = operation.stage
                deps: list[str] = []
                if previous is not None:
                    deps.append(previous)
                if operation.phase is Phase.FORWARD and stage > 0:
                    deps.append(PipelineOperation(stage - 1, operation.microbatch,
                                                  Phase.FORWARD).id)
                if operation.phase is Phase.BACKWARD:
                    deps.append(PipelineOperation(stage, operation.microbatch,
                                                  Phase.FORWARD).id)
                    if stage + 1 < self.stages:
                        deps.append(PipelineOperation(stage + 1, operation.microbatch,
                                                      Phase.BACKWARD).id)
                result[operation.id] = tuple(dict.fromkeys(deps))
                previous = operation.id
        return result

    def topological_order(self) -> tuple[PipelineOperation, ...]:
        operations = {op.id: op for sequence in self.per_stage for op in sequence}
        dependencies = self.dependencies()
        successors: dict[str, list[str]] = {key: [] for key in operations}
        indegrees: dict[str, int] = {}
        for key, deps in dependencies.items():
            indegrees[key] = len(deps)
            for dep in deps:
                if dep not in operations:
                    raise ValueError(f"Pipeline operation {key} has missing dependency {dep}")
                successors[dep].append(key)
        ready = [key for key, count in indegrees.items() if count == 0]
        heapq.heapify(ready)
        result: list[PipelineOperation] = []
        while ready:
            key = heapq.heappop(ready)
            result.append(operations[key])
            for successor in successors[key]:
                indegrees[successor] -= 1
                if indegrees[successor] == 0:
                    heapq.heappush(ready, successor)
        if len(result) != len(operations):
            raise ValueError("Pipeline schedule contains a dependency cycle")
        return tuple(result)

    def max_live_microbatches(self, stage: int) -> int:
        if not 0 <= stage < self.stages:
            raise ValueError("Invalid stage index")
        active: set[int] = set()
        peak = 0
        for op in self.per_stage[stage]:
            if op.phase is Phase.FORWARD:
                if op.microbatch in active:
                    raise ValueError("Duplicate forward operation")
                active.add(op.microbatch)
                peak = max(peak, len(active))
            else:
                if op.microbatch not in active:
                    raise ValueError("Backward must follow the corresponding forward")
                active.remove(op.microbatch)
        if active:
            raise ValueError("Pipeline leaves unfinished microbatches")
        return peak

    def max_live_on_rank(self, rank: int) -> int:
        """Peak saved chunk/microbatch records sharing one physical device."""
        sequences = self.per_rank or self.per_stage
        if not 0 <= rank < len(sequences):
            raise ValueError("Invalid physical rank index")
        active: set[tuple[int, int]] = set()
        peak = 0
        for operation in sequences[rank]:
            key = operation.stage, operation.microbatch
            if operation.phase is Phase.FORWARD:
                active.add(key)
                peak = max(peak, len(active))
            else:
                active.remove(key)
        return peak

    def activation_slots(self, rank: int) -> dict[tuple[int, int], int]:
        """Canonical physical saved-record slots for every chunk/microbatch.

        Slot reuse follows actual backward order, not forward FIFO order.
        Runtime admission must wait for the former occupant's CPU retirement.
        A byte budget sums the largest occupant size of each slot: summing
        instantaneous per-chunk peaks alone would ignore asynchronous cleanup.
        """
        sequences = self.per_rank or self.per_stage
        if not 0 <= rank < len(sequences):
            raise ValueError("Invalid physical rank index")
        free: list[int] = []
        assignments: dict[tuple[int, int], int] = {}
        count = 0
        for operation in sequences[rank]:
            key = operation.stage, operation.microbatch
            if operation.phase is Phase.FORWARD:
                if free:
                    slot = heapq.heappop(free)
                else:
                    slot, count = count, count + 1
                assignments[key] = slot
            else:
                heapq.heappush(free, assignments[key])
        return assignments

    def validate(self) -> None:
        if self.stages <= 0 or self.microbatches <= 0 or len(self.per_stage) != self.stages:
            raise ValueError("Invalid pipeline dimensions")
        for stage, operations in enumerate(self.per_stage):
            expected = {(stage, mb, phase) for mb in range(self.microbatches) for phase in Phase}
            actual = {(op.stage, op.microbatch, op.phase) for op in operations}
            if actual != expected or len(operations) != len(expected):
                raise ValueError(f"Stage {stage} does not execute every forward/backward exactly once")
            self.max_live_microbatches(stage)
        if self.per_rank:
            if self.stages % len(self.per_rank):
                raise ValueError("Every physical rank must host the same number of chunks")
            for rank, operations in enumerate(self.per_rank):
                expected = {op for stage in range(rank, self.stages, len(self.per_rank))
                            for op in self.per_stage[stage]}
                if set(operations) != expected or len(operations) != len(expected):
                    raise ValueError("Physical execution order must cover its chunks exactly once")
                for stage in range(rank, self.stages, len(self.per_rank)):
                    if tuple(op for op in operations if op.stage == stage) != self.per_stage[stage]:
                        raise ValueError("Physical and logical stage orders differ")
                self.max_live_on_rank(rank)
        self.topological_order()


def make_1f1b_schedule(stages: int, microbatches: int) -> PipelineSchedule:
    """Generate warmup, 1F1B steady state, and cooldown for any positive sizes."""
    for name, value in (("stages", stages), ("microbatches", microbatches)):
        _nonnegative_integer(name, value)
        if value == 0:
            raise ValueError(f"{name} must be positive")
    return _make_1f1b_schedule(stages, microbatches)


@lru_cache(maxsize=32)
def _make_1f1b_schedule(stages: int, microbatches: int) -> PipelineSchedule:
    """Bounded cache of validated, immutable schedules; no execution state."""
    per_stage: list[tuple[PipelineOperation, ...]] = []
    for stage in range(stages):
        warmup = min(stages - stage - 1, microbatches)
        operations = [PipelineOperation(stage, mb, Phase.FORWARD) for mb in range(warmup)]
        remaining = microbatches - warmup
        for mb in range(remaining):
            operations.append(PipelineOperation(stage, mb + warmup, Phase.FORWARD))
            operations.append(PipelineOperation(stage, mb, Phase.BACKWARD))
        operations.extend(PipelineOperation(stage, mb, Phase.BACKWARD)
                          for mb in range(remaining, microbatches))
        per_stage.append(tuple(operations))
    schedule = PipelineSchedule(stages, microbatches, tuple(per_stage))
    schedule.validate()
    return schedule


def make_interleaved_1f1b_schedule(
    physical_stages: int, microbatches: int, virtual_chunks: int,
) -> PipelineSchedule:
    """Static synchronous interleaved 1F1B with equal chunk counts per rank.

    Logical stage ``chunk * physical_stages + rank`` holds complete blocks.
    The first implementation groups microbatches in batches of the physical
    pipeline size, so V>1 requires ``microbatches % physical_stages == 0``.
    V=1 returns the existing ordinary schedule without changing its semantics.
    """
    for name, value in (("physical_stages", physical_stages),
                        ("microbatches", microbatches), ("virtual_chunks", virtual_chunks)):
        _nonnegative_integer(name, value)
        if value == 0:
            raise ValueError(f"{name} must be positive")
    if virtual_chunks == 1:
        return make_1f1b_schedule(physical_stages, microbatches)
    if microbatches % physical_stages:
        raise ValueError("Interleaved VPP requires microbatches divisible by the physical PP degree")
    return _make_interleaved_1f1b_schedule(physical_stages, microbatches, virtual_chunks)


@lru_cache(maxsize=32)
def _make_interleaved_1f1b_schedule(
    physical_stages: int, microbatches: int, virtual_chunks: int,
) -> PipelineSchedule:
    total = microbatches * virtual_chunks

    def operation(rank: int, index: int, phase: Phase) -> PipelineOperation:
        group, offset = divmod(index, physical_stages * virtual_chunks)
        chunk, within = divmod(offset, physical_stages)
        if phase is Phase.BACKWARD:
            chunk = virtual_chunks - chunk - 1
        return PipelineOperation(chunk * physical_stages + rank,
                                 group * physical_stages + within, phase)

    per_rank = []
    for rank in range(physical_stages):
        warmup = (physical_stages - rank - 1) * 2 + (virtual_chunks - 1) * physical_stages
        # A single microbatch group has no steady state on early ranks.
        warmup = total if microbatches == physical_stages else min(total, warmup)
        sequence = [operation(rank, index, Phase.FORWARD) for index in range(warmup)]
        remaining = total - warmup
        for index in range(remaining):
            sequence.extend((operation(rank, warmup + index, Phase.FORWARD),
                             operation(rank, index, Phase.BACKWARD)))
        sequence.extend(operation(rank, index, Phase.BACKWARD) for index in range(remaining, total))
        per_rank.append(tuple(sequence))
    stages = physical_stages * virtual_chunks
    per_stage = tuple(tuple(op for op in per_rank[stage % physical_stages] if op.stage == stage)
                      for stage in range(stages))
    schedule = PipelineSchedule(stages, microbatches, per_stage, tuple(per_rank))
    schedule.validate()
    return schedule

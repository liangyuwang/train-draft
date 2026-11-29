"""Pure synchronous training schedules; no runtime or model imports."""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from enum import Enum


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

    def dependencies(self) -> dict[str, tuple[str, ...]]:
        result: dict[str, tuple[str, ...]] = {}
        for stage, operations in enumerate(self.per_stage):
            previous: str | None = None
            for operation in operations:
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

    def validate(self) -> None:
        if self.stages <= 0 or self.microbatches <= 0 or len(self.per_stage) != self.stages:
            raise ValueError("Invalid pipeline dimensions")
        for stage, operations in enumerate(self.per_stage):
            expected = {(stage, mb, phase) for mb in range(self.microbatches) for phase in Phase}
            actual = {(op.stage, op.microbatch, op.phase) for op in operations}
            if actual != expected or len(operations) != len(expected):
                raise ValueError(f"Stage {stage} does not execute every forward/backward exactly once")
            self.max_live_microbatches(stage)
        self.topological_order()


def make_1f1b_schedule(stages: int, microbatches: int) -> PipelineSchedule:
    """Generate warmup, 1F1B steady state, and cooldown for any positive sizes."""
    for name, value in (("stages", stages), ("microbatches", microbatches)):
        _nonnegative_integer(name, value)
        if value == 0:
            raise ValueError(f"{name} must be positive")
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

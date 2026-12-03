"""Training schedule views consumed by profile-driven pipeline placement."""
from __future__ import annotations

import math
from typing import Mapping, Protocol, Sequence

from ...core.pipeline_layout import _integer


class ScheduledOperation(Protocol):
    @property
    def id(self) -> str: ...

    @property
    def stage(self) -> int: ...

    @property
    def phase(self) -> str: ...


class PipelineScheduleView(Protocol):
    """Immutable operation ordering and activation liveness, without a policy."""

    @property
    def stages(self) -> int: ...

    @property
    def microbatches(self) -> int: ...

    def dependencies(self) -> Mapping[str, tuple[str, ...]]: ...

    def topological_order(self) -> Sequence[ScheduledOperation]: ...

    def max_live_microbatches(self, stage: int) -> int: ...

    def validate(self) -> None: ...


class VirtualPipelineScheduleView(PipelineScheduleView, Protocol):
    """Placement view of logical chunks sharing physical pipeline positions."""

    @property
    def physical_stages(self) -> int: ...

    def activation_slots(self, rank: int) -> Mapping[tuple[int, int], int]: ...

    def max_live_on_rank(self, rank: int) -> int: ...


def normalize_stage_costs(
    costs: Sequence[Sequence[float]], logical_stages: int | None = None,
) -> tuple[tuple[float, float], ...]:
    """Freeze optional per-logical-stage forward/backward ordering estimates."""
    if isinstance(costs, (str, bytes)) or not isinstance(costs, Sequence):
        raise TypeError("stage_costs must be an ordered sequence of forward/backward pairs")
    if logical_stages is not None:
        _integer(logical_stages, "logical_stages", positive=True)
        if costs and len(costs) != logical_stages:
            raise ValueError("stage_costs must describe every logical pipeline stage")
    result = []
    for pair in costs:
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError("Each stage cost must contain forward and backward estimates")
        values = []
        for value in pair:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Stage costs must be finite nonnegative numbers")
            try:
                converted = float(value)
            except OverflowError as error:
                raise ValueError("Stage costs must be finite nonnegative numbers") from error
            if not math.isfinite(converted) or converted < 0:
                raise ValueError("Stage costs must be finite nonnegative numbers")
            values.append(converted)
        result.append(tuple(values))
    return tuple(result)


__all__ = ('ScheduledOperation', 'PipelineScheduleView', 'VirtualPipelineScheduleView', 'normalize_stage_costs')

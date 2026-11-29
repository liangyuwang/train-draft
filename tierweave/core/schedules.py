"""Schedule views consumed by placement; policy construction belongs to callers."""
from __future__ import annotations

from typing import Mapping, Protocol, Sequence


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

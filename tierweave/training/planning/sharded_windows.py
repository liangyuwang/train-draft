"""Compare one forward sweep with and without one-use-ahead weight gathers."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..state.hybrid import HybridShardGroups
from ..state.layout import BucketLayoutPlan
from ..state.sliced import SlicedTransfer, plan_optimizer_partition
from .profiles import InfeasiblePlacementError, InvocationProfile, _nonnegative_integer, _nonnegative_seconds


@dataclass(frozen=True)
class ShardedWeightWindow:
    invocation_id: str
    weight_bytes: int
    gather_rounds: int
    max_gather_input_bytes: int
    prefetched: bool
    live_weight_bytes: int
    wait_seconds: float | None


@dataclass(frozen=True)
class ShardedWeightPlan:
    rank: int
    shard_bytes: int
    persistent_bytes: int
    windows: tuple[ShardedWeightWindow, ...]

    @property
    def peak_live_weight_bytes(self) -> int:
        return max(window.live_weight_bytes for window in self.windows)

    @property
    def wait_seconds(self) -> float | None:
        total = 0.0
        for window in self.windows:
            if window.wait_seconds is None:
                return None
            total += window.wait_seconds
        return total


def _gather(transfer: SlicedTransfer, limit: int | None) -> tuple[int, int]:
    """Rounds and largest local input, with one FP32 strip per participant."""
    degree = transfer.shard_degree
    if degree == 1:
        return 0, 0
    width = transfer.width if limit is None else min(transfer.width, limit // (4 * degree))
    if not width:
        raise InfeasiblePlacementError(
            f"Gather on {transfer.group!r} requires at least {4 * degree} bytes, limit {limit}")
    return (transfer.width + width - 1) // width, 4 * width


class ShardedWeightPlanner:
    """Reuse the same storage cuts across ranks, invocation orders and timing profiles."""

    def __init__(
        self, layout: BucketLayoutPlan, *, hybrid_groups: Mapping[str, HybridShardGroups] | None = None,
    ):
        self._sliced = plan_optimizer_partition(
            "sliced", layout, weight_partition="sharded", hybrid_groups=hybrid_groups)

    def plan(
        self, invocations: Sequence[InvocationProfile], *, rank: int,
        gather_seconds: Mapping[str, float | None] | None = None, prefetch: bool = False,
        max_sharded_weight_bytes: int | None = None, max_gather_bytes: int | None = None,
    ) -> ShardedWeightPlan:
        """Estimate exposed AG time for one rank, without changing the executable schedule.

        Supply each invocation's total gather duration for the chosen round sizes.
        Absent remote timings remain unknown. Each gather can overlap only the
        preceding forward computation, assuming independent compute and communication.
        The view budget reserves every retained lease plus overlapping transient uses.
        A per-round output limit changes message sizes, never the consumer's view.
        """
        _nonnegative_integer("rank", rank)
        if not isinstance(prefetch, bool):
            raise ValueError("prefetch must be a boolean")
        for name, value in (("max_sharded_weight_bytes", max_sharded_weight_bytes),
                            ("max_gather_bytes", max_gather_bytes)):
            if value is not None:
                _nonnegative_integer(name, value)
        calls = tuple(invocations)
        if any(not isinstance(call, InvocationProfile) for call in calls):
            raise ValueError("invocations must contain InvocationProfile values")
        ids = {call.id for call in calls}
        if not calls or len(ids) != len(calls):
            raise ValueError("Invocation ids must be unique and nonempty")
        timings = {} if gather_seconds is None else gather_seconds
        if not isinstance(timings, Mapping):
            raise ValueError("gather_seconds must map invocation ids to durations")
        if set(timings) - ids:
            raise ValueError("gather_seconds references unknown invocations")
        for name, value in timings.items():
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Invalid gather duration for {name!r}")
            _nonnegative_seconds(name, value)

        sliced = self._sliced
        try:
            local = sliced.for_rank(rank)
        except KeyError:
            raise ValueError(f"Unknown rank {rank}") from None
        transfers = {t.buckets[0].keys[0]: t for t in local}
        used = {key for call in calls for key in call.parameters}
        if used != transfers.keys():
            raise ValueError(f"Invocation keys differ from rank {rank} layout: {sorted(used ^ transfers.keys())}")
        sizes = {key: 4 * t.padded_numel for key, t in transfers.items()}
        gathers = {key: _gather(t, max_gather_bytes) for key, t in transfers.items()}
        weights = [sum(sizes[key] for key in call.parameters) for call in calls]
        retained = sum(n for call, n in zip(calls, weights) if call.activation_policy == "retain")

        windows = []
        previous = 0
        for index, (call, size) in enumerate(zip(calls, weights)):
            transient = size if call.activation_policy == "recompute" else 0
            required = retained + transient
            if max_sharded_weight_bytes is not None and required > max_sharded_weight_bytes:
                raise InfeasiblePlacementError(
                    f"Invocation {call.id!r} on rank {rank} requires {required} full weight bytes "
                    f"including {retained} retained, limit {max_sharded_weight_bytes}")
            rounds = sum(gathers[key][0] for key in call.parameters)
            largest_input = max((gathers[key][1] for key in call.parameters), default=0)
            overlap = (prefetch and index > 0 and rounds > 0 and calls[index - 1].forward_seconds > 0
                       and (max_sharded_weight_bytes is None or required + previous <= max_sharded_weight_bytes))
            wait = timings.get(call.id) if rounds else 0.0
            if overlap:
                required += previous
                if wait is not None:
                    wait = max(0.0, wait - calls[index - 1].forward_seconds)
            windows.append(ShardedWeightWindow(call.id, size, rounds, largest_input, overlap, required, wait))
            previous = transient
        persistent = sum(buffer.nbytes for buffer in sliced.persistent_buffers(rank))
        return ShardedWeightPlan(rank, 4 * sliced.valid_numel(rank), persistent, tuple(windows))

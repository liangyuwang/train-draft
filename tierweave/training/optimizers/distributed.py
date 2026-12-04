"""Immutable complete-unit optimizer assembly and transport descriptions.

Storage keys identify local TP tensors. A task reconstructs one complete logical
optimizer unit on a selected rank and returns FP32 directions to its DP owners.
All routing offsets and lookup tables are prepared once, without tensor APIs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from types import MappingProxyType
from typing import Any

from ...core.communication import GroupSpec
from ...core.parameter_sharding import ParameterShard
from .config import OptimizerConfig
from .contracts import OptimizerPlan


def _text(value: Any, name: str) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{name} must be nonempty trimmed text")


def _shard_signature(shard: ParameterShard) -> tuple[Any, ...]:
    return (shard.global_shape, shard.axis, shard.ranges, shard.gradient_reduction)


def _group_signature(group: GroupSpec) -> tuple[Any, ...]:
    return (group.name, group.kind, group.ranks)


def _offsets(splits: tuple[int, ...]) -> tuple[int, ...]:
    result, offset = [], 0
    for count in splits:
        result.append(offset)
        offset += count
    return tuple(result)


@dataclass(frozen=True)
class OptimizerParameterShard:
    logical_key: str
    store_key: str
    rank: int
    group: GroupSpec
    shard: ParameterShard

    def __post_init__(self) -> None:
        _text(self.logical_key, "Logical optimizer key")
        _text(self.store_key, "Optimizer storage key")
        if not isinstance(self.group, GroupSpec) or type(self.rank) is not int or self.rank not in self.group.ranks:
            raise ValueError("Optimizer shard rank must belong to its declared TP group")
        if not isinstance(self.shard, ParameterShard) or self.shard.axis is None or not self.shard.is_sharded:
            raise ValueError("Optimizer assembly bindings require a proper TP shard")

    @property
    def signature(self) -> tuple[Any, ...]:
        return (self.logical_key, self.store_key, self.rank, _group_signature(self.group),
                _shard_signature(self.shard))


@dataclass(frozen=True)
class OptimizerTaskShard:
    key: str
    owner_rank: int
    shard: ParameterShard

    def __post_init__(self) -> None:
        _text(self.key, "Task storage key")
        if type(self.owner_rank) is not int or self.owner_rank < 0:
            raise ValueError("Task shard owner must be a nonnegative global rank")
        if not isinstance(self.shard, ParameterShard) or self.shard.axis is None or not self.shard.is_sharded:
            raise ValueError("Task storage mapping requires a proper TP shard")

    @property
    def numel(self) -> int:
        return math.prod(self.shard.local_shape)


@dataclass(frozen=True)
class DistributedOptimizerTask:
    id: str
    unit_key: str
    shape: tuple[int, ...]
    optimizer: OptimizerConfig
    math_plan: OptimizerPlan
    host_rank: int
    state_residency: str
    shards: tuple[OptimizerTaskShard, ...]
    group: GroupSpec
    copy_index: int = 0

    def __post_init__(self) -> None:
        _text(self.id, "Optimizer task id")
        _text(self.unit_key, "Logical optimizer key")
        shape, shards = tuple(self.shape), tuple(self.shards)
        if not shape or any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("Optimizer task shape requires positive dimensions")
        if not isinstance(self.optimizer, OptimizerConfig) or not isinstance(self.math_plan, OptimizerPlan):
            raise TypeError("Optimizer tasks require explicit configuration and math plan")
        if self.math_plan.parameter_shape != shape or self.math_plan.algorithm != self.optimizer.kind:
            raise ValueError("Optimizer task math plan differs from its global shape or configuration")
        if self.state_residency not in {"cpu", "device"}:
            raise ValueError("Optimizer task state residency must be cpu or device")
        if not isinstance(self.group, GroupSpec) or type(self.host_rank) is not int or self.host_rank not in self.group.ranks:
            raise ValueError("Optimizer task host must belong to its communication group")
        if type(self.copy_index) is not int or self.copy_index < 0:
            raise ValueError("Optimizer task copy index must be nonnegative")
        if not shards or any(not isinstance(item, OptimizerTaskShard) for item in shards):
            raise ValueError("Optimizer tasks require nonempty shard mappings")
        if len({item.key for item in shards}) != len(shards):
            raise ValueError("Optimizer task shard keys must be unique")
        axis = shards[0].shard.axis
        regions = []
        for item in shards:
            if item.owner_rank not in self.group.ranks:
                raise ValueError("Optimizer shard owner is outside its task group")
            if item.shard.global_shape != shape or item.shard.axis != axis:
                raise ValueError("Optimizer task shards must agree on global shape and axis")
            regions.extend(item.shard.ranges)
        offset = 0
        for start, stop in sorted(regions):
            if start != offset:
                raise ValueError("Optimizer task shards must cover the global axis exactly without overlap")
            offset = stop
        if offset != shape[axis]:
            raise ValueError("Optimizer task shards must cover the complete global axis")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "shards", shards)
        object.__setattr__(self, "numel", math.prod(shape))
        state_bytes = sum(math.prod(state.shape) * 4 for state in self.math_plan.states)
        object.__setattr__(self, "state_bytes", state_bytes)
        # Known payload only: full gradient/direction and transactional state
        # replacements. Algorithm workspace remains separately explicit/unknown.
        object.__setattr__(self, "transient_bytes", math.prod(shape) * 8 + state_bytes)
        object.__setattr__(self, "signature", (self.id, self.unit_key, shape,
            tuple(asdict(self.optimizer).items()), self.math_plan.signature, self.host_rank,
            self.state_residency, tuple((item.key, item.owner_rank, _shard_signature(item.shard)) for item in shards),
            _group_signature(self.group), self.copy_index))

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "unit_key": self.unit_key, "shape": self.shape,
                "optimizer": asdict(self.optimizer), "math_plan": self.math_plan.signature,
                "host_rank": self.host_rank, "state_residency": self.state_residency,
                "copy_index": self.copy_index, "group": _group_signature(self.group),
                "state_bytes": self.state_bytes, "transient_bytes": self.transient_bytes,
                "shards": [{"key": item.key, "owner_rank": item.owner_rank,
                            "shard": asdict(item.shard)} for item in self.shards]}


@dataclass(frozen=True)
class OptimizerShardRoute:
    task_id: str
    key: str
    owner_rank: int
    host_rank: int
    numel: int
    send_offset: int
    receive_offset: int


@dataclass(frozen=True)
class OptimizerRankTransfer:
    rank: int
    send_splits: tuple[int, ...]
    receive_splits: tuple[int, ...]

    def __post_init__(self) -> None:
        sends, receives = tuple(self.send_splits), tuple(self.receive_splits)
        if type(self.rank) is not int or self.rank < 0:
            raise ValueError("Optimizer transport rank must be nonnegative")
        if len(sends) != len(receives) or any(type(count) is not int or count < 0 for count in (*sends, *receives)):
            raise ValueError("Optimizer transport splits must be matching nonnegative element counts")
        object.__setattr__(self, "send_splits", sends)
        object.__setattr__(self, "receive_splits", receives)
        object.__setattr__(self, "send_offsets", _offsets(sends))
        object.__setattr__(self, "receive_offsets", _offsets(receives))
        object.__setattr__(self, "send_numel", sum(sends))
        object.__setattr__(self, "receive_numel", sum(receives))


@dataclass(frozen=True)
class OptimizerMicroGroup:
    id: str
    tasks: tuple[DistributedOptimizerTask, ...]
    group: GroupSpec
    dtype: str = "float32"

    def __post_init__(self) -> None:
        _text(self.id, "Optimizer microgroup id")
        tasks = tuple(self.tasks)
        if not isinstance(self.group, GroupSpec):
            raise TypeError("Optimizer microgroups require an explicit communication group")
        if not tasks or any(not isinstance(task, DistributedOptimizerTask) or task.group != self.group for task in tasks):
            raise ValueError("Optimizer microgroups require tasks with one communication group")
        if len({task.id for task in tasks}) != len(tasks) or len({task.state_residency for task in tasks}) != 1:
            raise ValueError("Optimizer microgroups require unique tasks and one state residency")
        if self.dtype != "float32":
            raise ValueError("Distributed optimizer transport requires float32")
        ranks = self.group.ranks
        counts = {(source, target): 0 for source in ranks for target in ranks}
        for task in tasks:
            for item in task.shards:
                counts[item.owner_rank, task.host_rank] += item.numel
        transfers = {rank: OptimizerRankTransfer(rank,
                        tuple(counts[rank, peer] for peer in ranks),
                        tuple(counts[peer, rank] for peer in ranks)) for rank in ranks}
        cursors = dict.fromkeys(counts, 0)
        positions = {rank: index for index, rank in enumerate(ranks)}
        routes = []
        for task in tasks:
            for item in task.shards:
                pair = item.owner_rank, task.host_rank
                cursor = cursors[pair]
                routes.append(OptimizerShardRoute(task.id, item.key, *pair, item.numel,
                    transfers[pair[0]].send_offsets[positions[pair[1]]] + cursor,
                    transfers[pair[1]].receive_offsets[positions[pair[0]]] + cursor))
                cursors[pair] += item.numel
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "routes", tuple(routes))
        object.__setattr__(self, "rank_transfers", MappingProxyType(transfers))
        object.__setattr__(self, "numel", sum(task.numel for task in tasks))
        object.__setattr__(self, "state_residency", tasks[0].state_residency)
        object.__setattr__(self, "routes_by_owner", MappingProxyType({rank: tuple(route for route in routes
            if route.owner_rank == rank) for rank in ranks}))
        object.__setattr__(self, "routes_by_host", MappingProxyType({rank: tuple(route for route in routes
            if route.host_rank == rank) for rank in ranks}))
        object.__setattr__(self, "routes_by_task", MappingProxyType({task.id: tuple(route for route in routes
            if route.task_id == task.id) for task in tasks}))
        object.__setattr__(self, "transient_bytes_by_rank", MappingProxyType({rank:
            (transfers[rank].send_numel + transfers[rank].receive_numel) * 4
            + sum(task.transient_bytes for task in tasks if task.host_rank == rank) for rank in ranks}))
        object.__setattr__(self, "signature", (self.id, tuple(task.signature for task in tasks),
                                              _group_signature(self.group), self.dtype))


@dataclass(frozen=True)
class DistributedOptimizerPlan:
    tasks: tuple[DistributedOptimizerTask, ...]
    microgroups: tuple[OptimizerMicroGroup, ...]
    parameter_shards: tuple[OptimizerParameterShard, ...] = ()

    def __post_init__(self) -> None:
        tasks, microgroups, bindings = tuple(self.tasks), tuple(self.microgroups), tuple(self.parameter_shards)
        if not tasks or any(not isinstance(task, DistributedOptimizerTask) for task in tasks):
            raise ValueError("Distributed optimizer plans require tasks")
        index = {task.id: task for task in tasks}
        if any(not isinstance(group, OptimizerMicroGroup) for group in microgroups):
            raise TypeError("Optimizer microgroups must contain OptimizerMicroGroup entries")
        if len(index) != len(tasks) or len({group.id for group in microgroups}) != len(microgroups):
            raise ValueError("Distributed optimizer task and microgroup ids must be unique")
        grouped = [task for group in microgroups for task in group.tasks]
        if len(grouped) != len(tasks) or {task.id for task in grouped} != index.keys() or any(
                index[task.id] != task for task in grouped):
            raise ValueError("Optimizer microgroups must partition the exact declared tasks")
        if any(not isinstance(binding, OptimizerParameterShard) for binding in bindings):
            raise TypeError("Optimizer bindings must contain OptimizerParameterShard entries")
        by_key, by_rank, state_bytes, transient_bytes, groups = {}, {}, {}, {}, {}
        bound_by_rank = {}
        for binding in bindings:
            local = bound_by_rank.setdefault(binding.rank, {})
            previous = local.setdefault(binding.store_key, binding)
            if previous.signature != binding.signature:
                raise ValueError("Optimizer storage keys have conflicting rank-local declarations")
        for task in tasks:
            for shard in task.shards:
                by_key.setdefault(shard.key, []).append(task)
            by_rank.setdefault(task.host_rank, []).append(task)
            state_bytes[task.host_rank] = state_bytes.get(task.host_rank, 0) + task.state_bytes
            if groups.setdefault(task.group.name, task.group) != task.group:
                raise ValueError("Optimizer group names must identify one membership")
        bound_by_key = {}
        for binding in bindings:
            bound_by_key.setdefault(binding.store_key, []).append(binding)
        if set(bound_by_key) != set(by_key):
            raise ValueError("Distributed optimizer tasks require matching original shard declarations")
        for key, key_tasks in by_key.items():
            for task in key_tasks:
                shard = next(item.shard for item in task.shards if item.key == key)
                if any(binding.logical_key != task.unit_key or _shard_signature(binding.shard) != _shard_signature(shard)
                       for binding in bound_by_key[key]):
                    raise ValueError("Optimizer task coordinates differ from the original shard declarations")
            if len({task.unit_key for task in key_tasks}) != 1 or any(
                    task.optimizer != key_tasks[0].optimizer or task.math_plan.signature != key_tasks[0].math_plan.signature
                    for task in key_tasks):
                raise ValueError("Replicated optimizer tasks must use identical logical units and recipes")
        for group in microgroups:
            for rank, size in group.transient_bytes_by_rank.items():
                transient_bytes[rank] = max(transient_bytes.get(rank, 0), size)
        object.__setattr__(self, "tasks", tasks)
        object.__setattr__(self, "microgroups", microgroups)
        object.__setattr__(self, "parameter_shards", bindings)
        object.__setattr__(self, "parameter_shards_by_rank", MappingProxyType({
            rank: MappingProxyType(local) for rank, local in bound_by_rank.items()}))
        object.__setattr__(self, "task_by_id", MappingProxyType(index))
        object.__setattr__(self, "microgroup_by_id", MappingProxyType({group.id: group for group in microgroups}))
        object.__setattr__(self, "tasks_by_key", MappingProxyType({key: tuple(value) for key, value in by_key.items()}))
        object.__setattr__(self, "tasks_by_host", MappingProxyType({rank: tuple(value) for rank, value in by_rank.items()}))
        object.__setattr__(self, "state_bytes_by_rank", MappingProxyType(state_bytes))
        object.__setattr__(self, "transient_bytes_by_rank", MappingProxyType(transient_bytes))
        object.__setattr__(self, "groups", tuple(groups[key] for key in sorted(groups)))
        object.__setattr__(self, "signature", (tuple(task.signature for task in tasks),
            tuple(group.signature for group in microgroups), tuple(binding.signature for binding in bindings)))

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [task.to_dict() for task in self.tasks],
                "microgroups": [{"id": group.id, "tasks": [task.id for task in group.tasks],
                                 "group": _group_signature(group.group), "dtype": group.dtype}
                                for group in self.microgroups],
                "parameter_shards": [binding.signature for binding in self.parameter_shards]}


__all__ = ["OptimizerParameterShard", "OptimizerTaskShard", "DistributedOptimizerTask",
           "OptimizerShardRoute", "OptimizerRankTransfer", "OptimizerMicroGroup", "DistributedOptimizerPlan"]

"""Plan complete logical optimizer units after local DP owners are assigned."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math

from ...core.communication import GroupSpec
from ...core.topology import ResourceTopology
from ..optimizers import OptimizerConfig, get_optimizer
from ..optimizers.distributed import (
    DistributedOptimizerPlan, DistributedOptimizerTask, OptimizerMicroGroup,
    OptimizerParameterShard, OptimizerTaskShard,
)
from ..state.layout import BucketLayout, ParameterLayoutSpec, PersistentBufferSpec
from .profiles import InfeasiblePlacementError


def prepare_optimizer_parameters(
    parameters: Sequence[ParameterLayoutSpec], groups: Sequence[GroupSpec],
    bindings: Sequence[OptimizerParameterShard], configs: Mapping[str, OptimizerConfig] | None,
) -> tuple[tuple[ParameterLayoutSpec, ...], tuple[OptimizerParameterShard, ...]]:
    """Replace only explicitly selected local state with complete-unit state."""
    if isinstance(bindings, (str, bytes)) or not isinstance(bindings, Sequence):
        raise TypeError("optimizer_parameter_shards must be an ordered sequence")
    if any(not isinstance(item, OptimizerParameterShard) for item in bindings):
        raise TypeError("optimizer_parameter_shards must contain OptimizerParameterShard entries")
    if configs is None:
        configs = {}
    if not isinstance(configs, Mapping) or any(not isinstance(key, str) or not key
            or not isinstance(config, OptimizerConfig) for key, config in configs.items()):
        raise TypeError("optimizer_configs must map logical keys to OptimizerConfig values")
    selected = {}
    for binding in bindings:
        if binding.logical_key not in configs:
            continue
        identity = binding.rank, binding.store_key
        old = selected.setdefault(identity, binding)
        if old.signature != binding.signature:
            raise ValueError("Optimizer shards have conflicting rank-local bindings")
    if {item.logical_key for item in selected.values()} != set(configs):
        raise ValueError("Every selected optimizer unit requires explicit TP shard declarations")
    by_key, by_group = {item.key: item for item in parameters}, {group.name: group for group in groups}
    by_storage = {}
    for binding in selected.values():
        parameter = by_key.get(binding.store_key)
        if parameter is None or parameter.shape != binding.shard.local_shape:
            raise ValueError("Optimizer shard binding references missing or incompatible local storage")
        replica = by_group[parameter.group]
        if binding.rank not in replica.ranks:
            raise ValueError("Optimizer shard declaration rank is outside its actual replica group")
        previous = by_storage.setdefault(binding.store_key, [])
        if previous and (binding.logical_key != previous[0].logical_key or
                binding.shard.global_shape != previous[0].shard.global_shape or
                binding.shard.axis != previous[0].shard.axis or binding.shard.ranges != previous[0].shard.ranges):
            raise ValueError("Replicas of one store key must describe the same logical TP shard")
        previous.append(binding)
    for key, declarations in by_storage.items():
        if {item.rank for item in declarations} != set(by_group[by_key[key].group].ranks):
            raise ValueError("Optimizer shard declarations must cover every actual parameter replica")
    prepared = []
    for parameter in parameters:
        declarations = by_storage.get(parameter.key)
        if declarations is None:
            if parameter.optimizer_unit is not None:
                raise ValueError("Managed optimizer storage requires matching selected declarations")
            prepared.append(parameter)
        else:
            prepared.append(replace(parameter, optimizer_unit=declarations[0].logical_key, state_names=()))
    return tuple(prepared), tuple(sorted(selected.values(), key=lambda item: (item.logical_key, item.store_key, item.rank)))


def plan_optimizer_tasks(
    parameters: Sequence[ParameterLayoutSpec], buckets: Sequence[BucketLayout], groups: Sequence[GroupSpec],
    bindings: Sequence[OptimizerParameterShard], configs: Mapping[str, OptimizerConfig] | None, *,
    state_bytes_by_rank: Mapping[int, int], state_memory_limits: Mapping[int, int] | None,
    buffers: Sequence[PersistentBufferSpec], topology: ResourceTopology | None,
    rank_stages: Mapping[int, tuple[int, ...]], group_bytes: int,
) -> DistributedOptimizerPlan | None:
    """Deterministic largest-first whole-unit host assignment and microgroups.

    Local masters retain existing DP ownership. Only complete optimizer states
    are assigned here. Largest-first assignment balances each microgroup before
    using cumulative host work to break ties. The soft group byte target counts
    fused FP32 input; one oversized complete unit is admitted without splitting.
    Capacity bounds persistent state; known transient payload and unknown kernel
    workspace remain explicit for runtime admission.
    """
    if type(group_bytes) is not int or group_bytes < 1:
        raise ValueError("optimizer_group_bytes must be positive")
    if not configs:
        return None
    by_key = {item.key: item for item in parameters}
    bucket_by_key = {key: bucket for bucket in buckets for key in bucket.keys}
    units = {}
    for binding in bindings:
        units.setdefault(binding.logical_key, {}).setdefault(binding.store_key, binding)
    rank_bytes = dict(state_bytes_by_rank)
    registry_ranks = set(rank_bytes)
    work = dict.fromkeys(registry_ranks, 0)
    domain_bytes = {}
    if topology is not None:
        for buffer in buffers:
            if buffer.location != "cpu":
                continue
            if buffer.cpu_locations:
                locations = set(buffer.cpu_locations)
            elif buffer.kind in {"backing", "gradient"} and by_key[buffer.regions[0].key].gradient_residency == "cpu":
                # Before BucketLayoutPlan normalization, shared backing/gradient
                # arenas already carry locations from _plan_storage.
                raise ValueError("Shared optimizer planning requires explicit CPU allocation locations")
            else:
                locations = set(buffer.ranks)
            for rank in locations:
                domain = topology.cpu_domain(rank).id
                domain_bytes[domain] = domain_bytes.get(domain, 0) + buffer.nbytes
    pending = []
    for unit, storage in sorted(units.items()):
        entries = [by_key[key] for key in sorted(storage)]
        if len({item.stage for item in entries}) != 1 or len({item.optimizer_state_residency for item in entries}) != 1:
            raise ValueError("A complete optimizer unit must share one stage and state residency")
        shape = next(iter(storage.values())).shard.global_shape
        math_plan = get_optimizer(configs[unit]).plan(shape, configs[unit])
        owner_sets = []
        for item in entries:
            bucket = bucket_by_key[item.key]
            owner_sets.append(tuple(owner.owner_rank for owner in bucket.optimizer_owners)
                              if bucket.optimizer_owners else (bucket.owner_rank,))
        if len({len(owners) for owners in owner_sets}) != 1:
            raise ValueError("TP shards must have the same number of replicated optimizer owners")
        for copy in range(len(owner_sets[0])):
            shards = tuple(OptimizerTaskShard(item.key, owners[copy], storage[item.key].shard)
                           for item, owners in zip(entries, owner_sets))
            sources = {item.owner_rank for item in shards}
            choices = [group for group in groups if sources.issubset(group.ranks)
                       and set(group.ranks).issubset(registry_ranks)]
            if not choices:
                raise ValueError("Distributed optimizer owners require a registered group with participating engines")
            group = min(choices, key=lambda value: (len(value.ranks), value.name, value.kind, value.ranks))
            candidates = tuple(rank for rank in group.ranks if entries[0].stage in rank_stages.get(rank, ()))
            if not candidates:
                raise ValueError("Distributed optimizer tasks require a host in their pipeline stage")
            prototype = DistributedOptimizerTask(f"optimizer/{unit}/copy/{copy}", unit, shape, configs[unit],
                math_plan, candidates[0], entries[0].optimizer_state_residency, shards, group, copy)
            # Declared phase kinds give only a deterministic work proxy, not a
            # measured duration. No algorithm-name dispatch is used.
            width = min(shape[-2:]) if len(shape) >= 2 and any(p.kind == "matrix" for p in math_plan.phases) else 1
            cost = math.prod(shape) * width * len(math_plan.phases)
            pending.append((prototype, candidates, cost))
    domains = {}
    for item in pending:
        task = item[0]
        domains.setdefault((task.group.name, task.state_residency), []).append(item)
    tasks, microgroups = [], []
    for domain in sorted(domains):
        current, size = [], 0
        group_work = dict.fromkeys(registry_ranks, 0)
        ordered = sorted(domains[domain], key=lambda item: (-item[2], -item[0].state_bytes, item[0].id))
        for task, candidates, cost in ordered:
            # Check the host-independent transport target before mutating the
            # tentative host assignment: a new group needs no state rollback.
            if current and size + task.numel * 4 > group_bytes:
                microgroups.append(OptimizerMicroGroup(f"optimizer-group/{len(microgroups)}", tuple(current), current[0].group))
                current, size = [], 0
                group_work = dict.fromkeys(registry_ranks, 0)
            feasible = []
            for rank in candidates:
                if state_memory_limits is not None and rank_bytes[rank] + task.state_bytes > state_memory_limits[rank]:
                    continue
                if topology is not None and task.state_residency == "cpu":
                    endpoint = topology.cpu_domain(rank)
                    if (endpoint.capacity_bytes is not None
                            and domain_bytes.get(endpoint.id, 0) + task.state_bytes > endpoint.capacity_bytes):
                        continue
                feasible.append(rank)
            if not feasible:
                raise InfeasiblePlacementError(f"No host can fit complete optimizer unit {task.unit_key!r} "
                                               f"({task.state_bytes} persistent state bytes)")
            host = min(feasible, key=lambda rank: (group_work[rank], work[rank], rank_bytes[rank], rank))
            task = replace(task, host_rank=host)
            tasks.append(task)
            rank_bytes[host] += task.state_bytes
            work[host] += cost
            group_work[host] += cost
            if topology is not None and task.state_residency == "cpu":
                endpoint = topology.cpu_domain(host).id
                domain_bytes[endpoint] = domain_bytes.get(endpoint, 0) + task.state_bytes
            current.append(task)
            size += task.numel * 4
        if current:
            microgroups.append(OptimizerMicroGroup(f"optimizer-group/{len(microgroups)}", tuple(current), current[0].group))
    return DistributedOptimizerPlan(tuple(sorted(tasks, key=lambda task: task.id)), tuple(microgroups), tuple(bindings))


__all__ = ["prepare_optimizer_parameters", "plan_optimizer_tasks"]

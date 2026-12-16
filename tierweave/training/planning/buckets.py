"""Bucket-first whole-unit ownership and packed persistent-storage planning."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
import math

from ...core.communication import GroupSpec
from ...core.parameter_layout import ParameterPack
from ..optimizers import OptimizerConfig
from ..optimizers.units import OptimizerUnitLayout
from ..optimizers.distributed import OptimizerParameterShard
from ..state.layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketHierarchy, BucketLayout, BucketLayoutPlan, OptimizerShardLayout, ParameterLayoutSpec, ParameterRegion, PersistentBufferSpec, validate_parameter_layouts
from ..state.ownership import OptimizerOwnership
from ...core.topology import MemoryDomain, ResourceTopology
from .profiles import InfeasiblePlacementError
from .optimizer_tasks import prepare_optimizer_parameters, plan_optimizer_tasks


DEFAULT_BUCKET_TARGET_BYTES = 256 << 20
_DTYPE_WIDTH = {"bfloat16": 2, "float16": 2, "float32": 4}
_PlacementDomain = tuple[int, str, str, str, str, str, str, str, str, str]
_BucketCandidate = tuple[_PlacementDomain, tuple[ParameterLayoutSpec, ...], int | None]


def _placement_domain(item: ParameterLayoutSpec | BucketLayout) -> _PlacementDomain:
    return (item.stage, item.group, item.dtype, item.residency, item.gradient_residency,
            item.master_weight_residency, item.optimizer_state_residency, item.grad_storage_dtype,
            item.optimizer_unit or "", item.effective_gradient_reduction_device)


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


def _regions(parameters: Sequence[ParameterLayoutSpec]) -> tuple[ParameterRegion, ...]:
    result, offset = [], 0
    for parameter in parameters:
        result.append(ParameterRegion(parameter.key, offset, parameter.numel, parameter.shape))
        offset += parameter.numel
    return tuple(result)


def _round_trip_cost(
    topology: ResourceTopology | None, kind: str, source: int, target: int,
    outbound_bytes: int, return_bytes: int, *, return_kind: str | None = None,
) -> float | None:
    """Endpoint-transfer estimate; excludes local arithmetic and backend trees."""
    if source == target:
        return 0.0
    if topology is None:
        return None
    forward, backward = topology.link(kind, source, target), topology.link(return_kind or kind, target, source)
    if forward is None or backward is None:
        return None
    try:
        outward, inward = forward.transfer_seconds(outbound_bytes), backward.transfer_seconds(return_bytes)
    except OverflowError:
        return None
    if outward is None or inward is None:
        return None
    total = outward + inward
    return total if math.isfinite(total) else None


def _complete_costs(values: Mapping[int, float | None]) -> Mapping[int, float] | None:
    # Partial knowledge must not make an unknown path look cheaper. Callers
    # disable the cost tie-break for the whole candidate set in this case.
    return None if any(value is None or not math.isfinite(value) for value in values.values()) else {
        rank: value for rank, value in values.items() if value is not None
    }


def _accumulation_groups(
    topology: ResourceTopology, members: Sequence[int], shard_groups: Sequence[GroupSpec] = (),
) -> tuple[tuple[int, ...], ...]:
    intersections = {tuple(rank for rank in topology.accumulation_group(member) if rank in members)
                     for member in members}
    if shard_groups:
        intersections = {tuple(rank for rank in selected if rank in group.ranks)
                         for selected in intersections for group in shard_groups
                         if set(selected).intersection(group.ranks)}
    return tuple(sorted(intersections))


def _pack_parameters(
    domains: Mapping[_PlacementDomain, Sequence[ParameterLayoutSpec]], bucket_target_bytes: int,
    parameter_layouts: Sequence[ParameterPack] = (),
) -> list[_BucketCandidate]:
    """Pack whole parameters and fix the global collective order."""
    candidates: list[_BucketCandidate] = []
    layout_by_key = {key: layout for layout in parameter_layouts for key in layout.keys}
    layout_anchors = {min(layout.keys) for layout in parameter_layouts}
    for domain, items in sorted(domains.items()):
        current: list[ParameterLayoutSpec] = []
        owner: int | None = None
        size = 0
        by_key = {item.key: item for item in items}
        ordered = []
        for item in sorted(items, key=lambda value: (value.ready_order, value.key)):
            layout = layout_by_key.get(item.key)
            if layout is None:
                ordered.append(item)
            elif item.key in layout_anchors:
                # A pack is an ordered family, not an indivisible bucket. Its
                # complete matrices may still split across buckets and owners.
                ordered.extend(by_key[key] for key in layout.keys)
        for item in ordered:
            conflict = owner is not None and item.owner_rank is not None and owner != item.owner_rank
            gradient_bytes = item.numel * _DTYPE_WIDTH[item.grad_storage_dtype]
            ready_boundary = bool(parameter_layouts and current and item.ready_order != current[-1].ready_order)
            if current and (size + gradient_bytes > bucket_target_bytes or conflict or ready_boundary):
                candidates.append((domain, tuple(current), owner))
                current, owner, size = [], None, 0
            current.append(item)
            size += gradient_bytes
            if item.owner_rank is not None:
                owner = item.owner_rank
        if current:
            candidates.append((domain, tuple(current), owner))
    # The eventual collective order is independent of the order used to balance
    # owners. It is fixed globally before any rank starts runtime execution.
    if parameter_layouts:
        # Equal-ready chunks of an ordered pack must keep their original
        # within-domain order, including expert indices >= 10. Sorting their
        # key tuples again would silently break cross-bucket contiguity.
        candidates = [item for _, item in sorted(enumerate(candidates), key=lambda indexed: (
            max(value.ready_order for value in indexed[1][1]), indexed[1][0], indexed[0],
        ))]
    else:
        candidates.sort(key=lambda item: (max(value.ready_order for value in item[1]),
                                          item[0], tuple(value.key for value in item[1])))
    return candidates


def _assign_owners(
    candidates: Sequence[_BucketCandidate], parameters: Sequence[ParameterLayoutSpec],
    used_groups: Mapping[str, GroupSpec], ranks: Sequence[int], *,
    limits: Mapping[int, int] | None, topology: ResourceTopology | None, balance_by: str,
    optimizer_shard_groups: Mapping[str, tuple[GroupSpec, ...]],
) -> tuple[dict[int, int], dict[int, int], dict[int, float | None]]:
    """Choose bucket owners within rank and CPU-domain capacity limits."""
    state_bytes = {rank: 0 for rank in ranks}
    seconds = {rank: 0.0 for rank in ranks}
    unknown_seconds: set[int] = set()
    owners: dict[int, int] = {}
    domain_bytes: dict[str, int] = {}
    domain_limits: dict[str, int | None] = {}
    if topology is not None:
        domain_limits = {domain.id: domain.capacity_bytes for domain in topology.cpu_domains}
        # Backing and gradient memory is independent of optimizer ownership.
        # Shared CPU paths allocate once per accumulation intersection; the
        # device-gradient path keeps a private CPU backing for each rank.
        for parameter in parameters:
            members = used_groups[parameter.group].ranks
            identifiers = [topology.cpu_domain(rank).id for rank in members]
            size = parameter.numel * _DTYPE_WIDTH[parameter.dtype]
            if parameter.gradient_residency == "cpu":
                identifiers = [topology.cpu_domain(selected[0]).id
                               for selected in _accumulation_groups(
                                   topology, members, optimizer_shard_groups.get(parameter.group, ()))]
                size += parameter.numel * 4
            for identifier in identifiers:
                domain_bytes[identifier] = domain_bytes.get(identifier, 0) + size
        for identifier, size in domain_bytes.items():
            limit = domain_limits[identifier]
            if limit is not None and size > limit:
                raise InfeasiblePlacementError(
                    f"CPU memory domain {identifier!r} cannot fit {size} persistent backing/gradient bytes")

    def weight(index: int) -> float | int:
        items = candidates[index][1]
        return (sum(item.owner_state_bytes for item in items) if balance_by == "state_bytes"
                else sum(item.optimizer_seconds for item in items if item.optimizer_seconds is not None))

    assignment_order = sorted(range(len(candidates)), key=lambda index: (
        1 if candidates[index][2] is not None else len(used_groups[candidates[index][0][1]].ranks),
        -weight(index), candidates[index][0], index,
    ))

    def owner_cost(owner: int, domain: _PlacementDomain,
                   items: Sequence[ParameterLayoutSpec]) -> float | None:
        members = used_groups[domain[1]].ranks
        gradient_bytes = sum(item.numel * _DTYPE_WIDTH[item.grad_storage_dtype] for item in items)
        backing_bytes = sum(item.numel * _DTYPE_WIDTH[item.dtype] for item in items)
        if domain[4] == "cpu":
            # Choose the least expensive possible representative in each
            # remote accumulation group for this candidate owner.
            selected_groups = _accumulation_groups(topology, members)
        else:
            selected_groups = tuple((rank,) for rank in members)
        total = 0.0
        for selected in sorted(selected_groups):
            if owner in selected:
                continue
            costs = [_round_trip_cost(topology, domain[9], rank, owner, gradient_bytes, backing_bytes,
                                      return_kind=domain[4]) for rank in selected]
            if any(cost is None for cost in costs):
                return None
            total += min(costs)
        return total

    for index in assignment_order:
        domain, items, constraint = candidates[index]
        members = used_groups[domain[1]].ranks
        possible = (constraint,) if constraint is not None else members
        required = sum(item.owner_state_bytes for item in items)
        required_cpu = sum(item.owner_cpu_state_bytes + (
            item.numel * _DTYPE_WIDTH[item.grad_storage_dtype] if item.host_gradient_reduction else 0)
            for item in items)
        elapsed = sum(item.optimizer_seconds for item in items if item.optimizer_seconds is not None)
        feasible = []
        for rank in possible:
            if limits is not None and state_bytes[rank] + required > limits[rank]:
                continue
            if topology is not None:
                identifier = topology.cpu_domain(rank).id
                limit = domain_limits[identifier]
                if limit is not None and domain_bytes.get(identifier, 0) + required_cpu > limit:
                    continue
            feasible.append(rank)
        if not feasible:
            raise InfeasiblePlacementError(
                f"No legal owner can fit bucket {[item.key for item in items]} ({required} state bytes); "
                "try a smaller bucket_target_bytes or larger owner budget; complete parameters are never split")
        costs = _complete_costs({rank: owner_cost(rank, domain, items) for rank in feasible})
        owner = min(feasible, key=lambda rank: (
            state_bytes[rank] if balance_by == "state_bytes" else seconds[rank], state_bytes[rank],
            0.0 if costs is None else costs[rank], rank,
        ))
        owners[index] = owner
        state_bytes[owner] += required
        if topology is not None:
            identifier = topology.cpu_domain(owner).id
            domain_bytes[identifier] = domain_bytes.get(identifier, 0) + required_cpu
        seconds[owner] += elapsed
        if not math.isfinite(seconds[owner]):
            raise ValueError("Aggregate optimizer duration must remain finite")
        if any(item.optimizer_seconds is None for item in items):
            unknown_seconds.add(owner)
    return owners, state_bytes, {rank: None if rank in unknown_seconds else seconds[rank] for rank in ranks}


def _plan_storage(
    buckets: Sequence[BucketLayout], domains: Mapping[_PlacementDomain, Sequence[ParameterLayoutSpec]],
    used_groups: Mapping[str, GroupSpec], by_key: Mapping[str, ParameterLayoutSpec],
    topology: ResourceTopology | None, cpu_ranks: set[int],
) -> tuple[tuple[OptimizerShardLayout, ...], tuple[PersistentBufferSpec, ...], tuple[BucketHierarchy, ...]]:
    """Lay out owner state, shared CPU reductions and persistent tensor arenas."""
    # A merged arena has one location vector for every bucket it contains.
    # The initialization rank, reduction representative and optimizer owner
    # have separate responsibilities and need not be the same rank.
    locations: dict[_PlacementDomain, tuple[int, ...]] = {}
    partitions = {bucket.group: tuple(value.group for value in bucket.optimizer_owners) for bucket in buckets}
    for domain, items in domains.items():
        if domain[4] != "cpu":
            continue
        members = used_groups[domain[1]].ranks
        gradient_bytes = sum(item.numel * 4 for item in items)
        backing_bytes = sum(item.numel * _DTYPE_WIDTH[item.dtype] for item in items)
        by_rank = {}
        for selected in _accumulation_groups(topology, members, partitions[domain[1]]):
            costs = {}
            for target in selected:
                accesses = [_round_trip_cost(topology, "cpu", source, target, gradient_bytes, backing_bytes)
                            for source in selected]
                costs[target] = None if any(cost is None for cost in accesses) else sum(accesses)
            complete = _complete_costs(costs)
            target = min(selected, key=lambda rank: (0.0 if complete is None else complete[rank], rank))
            by_rank.update({rank: target for rank in selected})
        locations[domain] = tuple(by_rank[rank] for rank in members)

    # Each accumulation/sharding intersection shares one partial per bucket.
    # Every subgroup owner represents its own intersection.
    accumulated_bytes = {rank: 0 for rank in cpu_ranks}
    hierarchies: list[BucketHierarchy] = []
    for bucket in buckets:
        if bucket.gradient_residency != "cpu":
            continue
        local_groups: list[GroupSpec] = []
        representatives: list[int] = []
        for members in _accumulation_groups(topology, used_groups[bucket.group].ranks, partitions[bucket.group]):
            owner = bucket.owner_for(members[0])
            domain = _placement_domain(bucket)
            replica_members = used_groups[bucket.group].ranks
            target = locations[domain][replica_members.index(members[0])]
            costs = {}
            for rank in members:
                storage = _round_trip_cost(topology, "cpu", target, rank,
                                           bucket.numel * 4, bucket.numel * _DTYPE_WIDTH[bucket.dtype])
                wire = _round_trip_cost(topology, "cpu", rank, owner,
                                        bucket.numel * 4, bucket.numel * _DTYPE_WIDTH[bucket.dtype])
                costs[rank] = None if storage is None or wire is None else storage + wire
            complete = _complete_costs(costs)
            representative = (owner if owner in members else
                              min(members, key=lambda rank: (accumulated_bytes[rank],
                                                            0.0 if complete is None else complete[rank], rank)))
            accumulated_bytes[representative] += bucket.numel * 4
            local_groups.append(GroupSpec("cpu/local/" + ",".join(map(str, members)), "cpu_dp_local", members))
            representatives.append(representative)
        hierarchies.append(BucketHierarchy(bucket.id, tuple(local_groups), tuple(representatives)))

    shard_buckets: dict[tuple[int, str, int, tuple[int, ...]], list[BucketLayout]] = {}
    for bucket in buckets:
        shard_buckets.setdefault((bucket.stage, bucket.group, bucket.owner_rank, bucket.owner_ranks), []).append(bucket)
    shards = tuple(OptimizerShardLayout(f"shard{index}", group, stage, owner,
                                        tuple(bucket.id for bucket in members), owners)
                   for index, ((stage, group, owner, owners), members) in enumerate(sorted(shard_buckets.items())))

    buffers: list[PersistentBufferSpec] = []
    for index, domain in enumerate(sorted(domains)):
        items = [by_key[key] for bucket in buckets
                 if _placement_domain(bucket) == domain
                 for key in bucket.keys]
        regions = _regions(items)
        numel = sum(item.numel for item in items)
        members = used_groups[domain[1]].ranks
        for kind in ("backing", "gradient", *(("resident",) if domain[3] == "resident" else ())):
            buffers.append(PersistentBufferSpec(f"domain{index}/{kind}", kind,
                domain[7] if kind == "gradient" else domain[2], numel, members, regions,
                location=(domain[4] if kind == "gradient" else "device" if kind == "resident" else "cpu"),
                cpu_locations=locations[domain] if domain[4] == "cpu" and kind in {"backing", "gradient"} else ()))
    by_bucket = {bucket.id: bucket for bucket in buckets}
    for shard in shards:
        items = [by_key[key] for identifier in shard.bucket_ids for key in by_bucket[identifier].keys]
        for dtype in sorted({item.grad_storage_dtype for item in items if item.host_gradient_reduction}):
            reduced = [item for item in items if item.host_gradient_reduction and item.grad_storage_dtype == dtype]
            buffers.append(PersistentBufferSpec(f"{shard.id}/reduced_gradient/{dtype}", "reduced_gradient",
                dtype, sum(item.numel for item in reduced), shard.owner_ranks, _regions(reduced), location="cpu"))
        master_locations = sorted({item.master_weight_residency for item in items})
        for location in master_locations:
            masters = [item for item in items if item.master_weight_residency == location]
            suffix = f"/{location}" if len(master_locations) > 1 else ""
            buffers.append(PersistentBufferSpec(f"{shard.id}/master{suffix}", "master", "float32",
                sum(item.numel for item in masters), shard.owner_ranks, _regions(masters), location=location))
        for name in sorted({name for item in items for name in item.state_names}):
            states = [item for item in items if name in item.state_names]
            state_locations = sorted({item.optimizer_state_residency for item in states})
            for location in state_locations:
                selected = [item for item in states if item.optimizer_state_residency == location]
                suffix = f"/{location}" if len(state_locations) > 1 else ""
                buffers.append(PersistentBufferSpec(f"{shard.id}/state/{name}{suffix}", "state", "float32",
                    sum(item.numel for item in selected), shard.owner_ranks, _regions(selected), name,
                    location=location))
    return shards, tuple(buffers), tuple(hierarchies)


def plan_bucket_layout(
    parameters: Sequence[ParameterLayoutSpec], groups: Sequence[GroupSpec], *,
    rank_stages: Mapping[int, int | Sequence[int]], bucket_target_bytes: int = DEFAULT_BUCKET_TARGET_BYTES,
    state_memory_limits: Mapping[int, int] | None = None,
    balance_by: str = "state_bytes",
    rank_hosts: Mapping[int, int] | None = None,
    topology: ResourceTopology | None = None,
    optimizer_shard_groups: Mapping[str, Sequence[GroupSpec]] | None = None,
    parameter_layouts: Sequence[ParameterPack] = (),
    optimizer_parameter_shards: Sequence[OptimizerParameterShard] = (),
    optimizer_configs: Mapping[str, OptimizerConfig] | None = None,
    optimizer_unit_layouts: Mapping[str, OptimizerUnitLayout] | None = None,
    optimizer_group_bytes: int = DEFAULT_OPTIMIZER_GROUP_BYTES,
) -> BucketLayoutPlan:
    """Pack compatible whole parameters, assign whole buckets, then lay out arenas.

    optimizer_shard_groups optionally maps a replica-group name to a complete,
    disjoint partition of explicit GroupSpecs. Each subgroup gets one owner per
    bucket and one complete copy of its master/optimizer state. Parameters keep
    one logical key. owner_rank constraints identify the canonical norm owner;
    other subgroups choose their own owners. Omitting a group retains ordinary
    full-replica-group owner sharding. State capacity and timing count all copies.

    The soft bucket target counts the declared gradient storage bytes. Oversized parameters stay
    intact. Every referenced replica group must lie in the declared PP stage;
    group names/kinds carry no implicit dense/expert semantics. Smaller replica
    domains are assigned first and all domains share global-rank load counters.
    ``rank_stages`` assigns one logical stage or a sequence of logical VPP
    stages to each physical rank. Chunk boundaries keep parameters and buckets
    whole; all chunks on a rank share the same owner-memory limits and loads.

    Owner limits include FP32 masters and all declared state tensors across CPU
    and device locations; CPU-domain capacity counts only CPU allocations. Allocation
    is a deterministic greedy heuristic: failure is explicit and does not prove
    no alternative packing exists. Reduce the target to retry smaller whole-unit
    buckets; no parameter or matrix is silently split. Timing balance requires
    an explicit finite estimate for every parameter.

    CPU gradients use each replica group's intersection with selected shared
    accumulation groups and optimizer subgroups. Shared-memory topology remains
    independent of optimizer scope; a sharing intersection never crosses a
    selected optimizer subgroup. Each route reduces partial sums to that
    subgroup's optimizer owner before owner synchronization.
    Legacy rank_hosts constructs one domain per physical host. A topology can
    instead describe multiple domains on one host or a domain spanning hosts;
    the runtime must support its declared memory backend. Domain capacities
    bound persistent CPU tensor payload, excluding arena headers/backend
    bookkeeping and transfer/kernel workspaces.

    Complete declared link costs break otherwise balanced owner/representative
    ties and choose the shared arena's CPU endpoint. Missing paths or bandwidth
    disable the cost tie-break for that candidate set. Costs estimate endpoint
    transfers, not backend collective algorithms, memory arithmetic or measured
    contention. Sharing partitions are explicit topology inputs.

    parameter_layouts declares contiguous physical groups of whole parameters.
    A group fixes member order before bucket formation without changing matrix
    shapes or optimizer ownership. Its members must share placement and ready
    order. Bucket boundaries and owners may split the group; the containing
    backing, gradient and resident arenas preserve its contiguous layout.
    Alignment must fit the realized offsets; this planner adds no padding.

    optimizer_configs explicitly selects complete logical TP units. Bindings
    identify their original global coordinates and rank-local store keys;
    selected shards retain local masters but carry no local optimizer states.
    After DP owners are assigned, the optimizer plan places full states on
    legal hosts and batches FP32 gradient/direction transport. No optimizer
    algorithm is selected from its name or a parameter's tensor rank.

    optimizer_unit_layouts explicitly changes selected matrices into independent
    equal-width mathematical units. Complete local units run as one batch at
    their actual DP owner; a shard cutting a unit retains complete-parameter
    assembly. Unit boundaries stay fixed when the TP degree changes.
    """
    _integer(bucket_target_bytes, "bucket_target_bytes", positive=True)
    if balance_by not in {"state_bytes", "compute_seconds"}:
        raise ValueError("balance_by must be 'state_bytes' or 'compute_seconds'")
    if isinstance(parameters, (str, bytes)) or not isinstance(parameters, Sequence):
        raise TypeError("parameters must be an ordered sequence")
    if isinstance(groups, (str, bytes)) or not isinstance(groups, Sequence):
        raise TypeError("groups must be an ordered sequence")
    parameters, groups = tuple(parameters), tuple(groups)
    if not parameters or any(not isinstance(item, ParameterLayoutSpec) for item in parameters):
        raise ValueError("Provide nonempty ParameterLayoutSpec entries")
    if any(not isinstance(item, GroupSpec) for item in groups):
        raise TypeError("groups must contain GroupSpec values")
    parameters, optimizer_parameter_shards = prepare_optimizer_parameters(
        parameters, groups, optimizer_parameter_shards, optimizer_configs, optimizer_unit_layouts)
    by_key = {item.key: item for item in parameters}
    by_group = {item.name: item for item in groups}
    if len(by_key) != len(parameters) or len(by_group) != len(groups):
        raise ValueError("Parameter keys and group names must be unique")
    if not isinstance(rank_stages, Mapping):
        raise TypeError("rank_stages must map global ranks to PP stages")
    stages_by_rank: dict[int, tuple[int, ...]] = {}
    for rank, stages in rank_stages.items():
        _integer(rank, "rank")
        if isinstance(stages, int):
            stages = (stages,)
        elif isinstance(stages, (str, bytes)) or not isinstance(stages, Sequence):
            raise TypeError("rank_stages values must be a stage or a sequence of stages")
        else:
            stages = tuple(stages)
        if not stages:
            raise ValueError("Every rank must host at least one logical PP stage")
        for stage in stages:
            _integer(stage, "stage")
        if len(set(stages)) != len(stages):
            raise ValueError("A rank's logical PP stages must be unique")
        stages_by_rank[rank] = stages
    used_groups = {}
    for parameter in parameters:
        group = by_group.get(parameter.group)
        if group is None:
            raise ValueError(f"Unknown replica group for {parameter.key!r}")
        if any(parameter.stage not in stages_by_rank.get(rank, ()) for rank in group.ranks):
            raise ValueError(f"Replica group for {parameter.key!r} must stay within its PP stage")
        if parameter.owner_rank is not None and parameter.owner_rank not in group.ranks:
            raise ValueError(f"Owner constraint for {parameter.key!r} is outside its replica group")
        if balance_by == "compute_seconds" and parameter.optimizer_seconds is None:
            raise ValueError("Timing balance requires optimizer_seconds for every parameter")
        used_groups[group.name] = group
    ranks = sorted({rank for group in used_groups.values() for rank in group.ranks})
    partitions: dict[str, tuple[GroupSpec, ...]] = {}
    if optimizer_shard_groups is not None:
        if not isinstance(optimizer_shard_groups, Mapping):
            raise TypeError("optimizer_shard_groups must map replica group names to GroupSpec partitions")
        if set(optimizer_shard_groups) - used_groups.keys():
            raise ValueError("Optimizer sharding partitions refer to unknown or unused replica groups")
        known_groups = dict(by_group)
        for name, selection in optimizer_shard_groups.items():
            if isinstance(selection, (str, bytes)) or not isinstance(selection, Sequence):
                raise TypeError("Optimizer sharding partitions must contain GroupSpec entries")
            selected = tuple(selection)
            if not selected or any(not isinstance(group, GroupSpec) for group in selected):
                raise ValueError("Optimizer sharding partitions require nonempty GroupSpec entries")
            seen = set()
            for group in selected:
                if seen.intersection(group.ranks):
                    raise ValueError("Optimizer sharding groups must form a disjoint partition")
                seen.update(group.ranks)
                if group.ranks != tuple(sorted(group.ranks)):
                    raise ValueError("Optimizer sharding group ranks must be sorted")
                if known_groups.setdefault(group.name, group) != group:
                    raise ValueError("Optimizer sharding group name denotes different memberships")
            if seen != set(used_groups[name].ranks):
                raise ValueError("Optimizer sharding groups must partition the complete replica group")
            if len({group.name for group in selected}) != len(selected):
                raise ValueError("Optimizer sharding groups must have unique names")
            partitions[name] = tuple(sorted(selected, key=lambda group: group.name))
    cpu_ranks = {rank for parameter in parameters if parameter.gradient_residency == "cpu"
                 for rank in used_groups[parameter.group].ranks}
    if topology is not None and not isinstance(topology, ResourceTopology):
        raise TypeError("topology must be a ResourceTopology")
    if rank_hosts is None:
        hosts = {} if topology is None else dict(topology.rank_hosts)
    else:
        if not isinstance(rank_hosts, Mapping):
            raise TypeError("rank_hosts must map global ranks to physical host ids")
        hosts = dict(rank_hosts)
        for rank, host in hosts.items():
            _integer(rank, "host rank")
            _integer(host, "host id")
    if topology is None:
        if any(len(used_groups[parameter.group].ranks) > 1 for parameter in parameters
               if parameter.gradient_residency == "cpu") and rank_hosts is None:
            raise ValueError("CPU gradient replica groups require explicit topology or rank_hosts")
        if rank_hosts is None and cpu_ranks:
            # Singleton replica groups need no shared-allocation locality
            # proof. Their rank identities are not physical host identities.
            topology = ResourceTopology({}, tuple(MemoryDomain(f"rank/{rank}", (rank,)) for rank in ranks))
        if rank_hosts is not None and cpu_ranks - hosts.keys():
            raise ValueError("rank_hosts must cover every CPU gradient participant")
        if hosts:
            legacy = ResourceTopology.from_hosts(hosts)
            topology = ResourceTopology(hosts, (*legacy.cpu_domains, *(
                MemoryDomain(f"rank/{rank}", (rank,)) for rank in ranks if rank not in hosts
            )))
    else:
        if set(ranks) - set(topology.ranks):
            raise ValueError("Topology must cover every participating rank")
        if set(hosts) - set(topology.ranks) or any(
            rank in topology.rank_hosts and topology.rank_hosts[rank] != host for rank, host in hosts.items()
        ):
            raise ValueError("rank_hosts differs from topology physical metadata")
        hosts = {**topology.rank_hosts, **hosts}
        if dict(topology.rank_hosts) != hosts:
            topology = replace(topology, rank_hosts=hosts)
    limits = None
    if state_memory_limits is not None:
        if not isinstance(state_memory_limits, Mapping) or set(state_memory_limits) != set(ranks):
            raise ValueError("State memory limits must cover exactly the participating global ranks")
        limits = dict(state_memory_limits)
        for limit in limits.values():
            _integer(limit, "state memory limit")

    # Domains establish legal communication/storage compatibility. Explicitly
    # constrained units can share a bucket with unconstrained units, but two
    # conflicting owner constraints always start separate buckets.
    domains: dict[_PlacementDomain, list[ParameterLayoutSpec]] = {}
    for parameter in parameters:
        domain = _placement_domain(parameter)
        domains.setdefault(domain, []).append(parameter)
    parameter_layouts = validate_parameter_layouts(by_key, parameter_layouts)
    candidates = _pack_parameters(domains, bucket_target_bytes, parameter_layouts)
    owner_candidates, owner_groups, candidate_copies = [], dict(used_groups), []
    for domain, items, constraint in candidates:
        copies = []
        for group in partitions.get(domain[1], (used_groups[domain[1]],)):
            owner_groups[group.name] = group
            copies.append((len(owner_candidates), group))
            owner_candidates.append(((domain[0], group.name, *domain[2:]), items,
                                     constraint if constraint in group.ranks else None))
        candidate_copies.append(copies)
    assigned, state_bytes, seconds = _assign_owners(
        owner_candidates, parameters, owner_groups, ranks,
        limits=limits, topology=topology, balance_by=balance_by, optimizer_shard_groups=partitions,
    )
    owners = {index: constraint if constraint is not None else assigned[candidate_copies[index][0][0]]
              for index, (_, _, constraint) in enumerate(candidates)}
    bindings = {index: tuple(OptimizerOwnership(group, assigned[copy]) for copy, group in candidate_copies[index])
                if domain[1] in partitions else () for index, (domain, _, _) in enumerate(candidates)}
    buckets = tuple(BucketLayout(
        f"bucket{index}", tuple(item.key for item in items), domain[1], domain[0], owners[index],
        domain[2], domain[3], sum(item.numel for item in items), _regions(items),
        domain[4], domain[5], domain[6], domain[7], bindings[index], domain[8] or None,
        gradient_reduction_device=domain[9] if domain[9] != domain[4] else None,
    ) for index, (domain, items, _) in enumerate(candidates))

    shards, buffers, hierarchies = _plan_storage(buckets, domains, used_groups, by_key, topology, cpu_ranks)
    optimizer_plan = plan_optimizer_tasks(parameters, buckets, groups, optimizer_parameter_shards, optimizer_configs,
        unit_layouts=optimizer_unit_layouts,
        state_bytes_by_rank=state_bytes, state_memory_limits=limits, buffers=buffers, topology=topology,
        rank_stages=stages_by_rank, group_bytes=optimizer_group_bytes)
    if optimizer_plan is not None:
        state_bytes = {rank: size + optimizer_plan.state_bytes_by_rank.get(rank, 0)
                       for rank, size in state_bytes.items()}
        # No measured whole-unit duration is inferred from local shard timings.
        seconds = {rank: (None if rank in optimizer_plan.tasks_by_host else value)
                   for rank, value in seconds.items()}
    return BucketLayoutPlan(
        tuple(by_key[key] for bucket in buckets for key in bucket.keys),
        tuple(used_groups[name] for name in sorted(used_groups)), buckets, shards, buffers,
        state_bytes, seconds, hosts, hierarchies, topology,
        rank_stages=({rank: stages_by_rank[rank] for rank in ranks}
                     if any(len(stages_by_rank[rank]) > 1 for rank in ranks) else {}),
        parameter_layouts=parameter_layouts,
        optimizer_plan=optimizer_plan,
        optimizer_group_bytes=optimizer_group_bytes,
        state_memory_limits=limits,
    )


__all__ = ["plan_bucket_layout"]

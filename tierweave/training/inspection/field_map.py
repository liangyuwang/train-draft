"""Read-only coordinates for training storage, transfers and optimizer fields."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING

from ...core.parameter_sharding import ParameterShard
from ...resharding import Piece
from ..optimizers.distributed import DistributedOptimizerPlan, validate_optimizer_shard_coverage
from ..state.field_coordinates import FieldSlice, field_pieces, local_interval, split_transfer
from ..state.layout import BucketLayoutPlan

if TYPE_CHECKING:
    from ..state.sliced import SlicedPlan


def resolve_field_shards(
    fields: Mapping[str, tuple[tuple[int, ...], str, tuple[str, ...]]],
    declared: Mapping[str, ParameterShard], tasks: DistributedOptimizerPlan | None,
) -> Mapping[str, ParameterShard]:
    """Resolve canonical names without parsing storage suffixes or counting replicas twice."""
    if not isinstance(declared, Mapping):
        raise TypeError("logical_shards must map storage keys to ParameterShard declarations")
    if unknown := declared.keys() - fields.keys():
        raise ValueError(f"Unknown storage keys in logical_shards: {sorted(unknown)}")
    # Task planning has checked agreement of all copies of each managed shard.
    managed = {b.store_key: b for b in tasks.parameter_shards} if tasks else {}
    managed_names = {b.logical_key for b in managed.values()}
    result, direct, signatures = {}, {}, {}
    for key, (shape, dtype, state_names) in fields.items():
        shard = declared.get(key)
        if key in declared and not isinstance(shard, ParameterShard):
            raise TypeError(f"Invalid logical shard for {key!r}")
        if key in managed:
            binding = managed[key]
            canonical = replace(binding.shard, key=binding.logical_key)
            if shard is not None and shard not in (binding.shard, canonical):
                raise ValueError(f"Conflicting optimizer shard declarations for {key!r}")
            shard = canonical
        else:
            shard = shard or ParameterShard(key, shape)
            if shard.key in managed_names:
                raise ValueError(f"Parameter {shard.key!r} cannot mix direct updates and optimizer tasks")
            direct.setdefault(shard.key, []).append(shard)
        if shard.local_shape != shape:
            raise ValueError(f"Logical shard must match the local placement for {key!r}")
        # Only the field definitions must agree. Each piece keeps its own owner and placement.
        signature = dtype, frozenset(state_names)
        previous = signatures.setdefault(shard.key, signature)
        if previous != signature:
            mismatch = "dtype" if previous[0] != dtype else "state names"
            raise ValueError(f"Conflicting {mismatch} for {shard.key!r} at storage key {key!r}")
        result[key] = shard
    for name, shards in direct.items():
        try:
            validate_optimizer_shard_coverage(tuple(shards))
        except ValueError as error:
            raise ValueError(f"Invalid direct shards for {name!r}: {error}") from error
    return MappingProxyType(result)


@dataclass(frozen=True)
class TrainingFieldMap:
    """Project storage and transfer intervals without changing ownership or allocating tensors.

    All bounds are half-open and in elements. Direct keys default to complete
    tensors. Supply their TP coordinates explicitly. Managed keys use the
    optimizer plan, whose state can have a different shape and host.
    """

    layout: BucketLayoutPlan
    logical_shards: Mapping[str, ParameterShard] = field(default_factory=dict)
    storage_keys: Mapping[str, tuple[str, ...]] = field(init=False)

    def __post_init__(self):
        if not isinstance(self.layout, BucketLayoutPlan):
            raise TypeError("TrainingFieldMap requires a BucketLayoutPlan")
        shards = resolve_field_shards({p.key: (p.shape, p.dtype, p.state_names) for p in self.layout.parameters},
                                      self.logical_shards, self.layout.optimizer_plan)
        keys = {}
        for key in self.layout.parameter_order:
            keys.setdefault(shards[key].key, []).append(key)
        object.__setattr__(self, "logical_shards", shards)
        object.__setattr__(self, "storage_keys", MappingProxyType({k: tuple(v) for k, v in keys.items()}))
        object.__setattr__(self, "_buckets", MappingProxyType({b.id: b for b in self.layout.buckets}))
        object.__setattr__(self, "_arenas", MappingProxyType({a.id: a for a in self.layout.buffers}))

    def bucket_interval(self, bucket_id: str, start: int, stop: int) -> tuple[FieldSlice, ...]:
        """Read a transfer in the bucket's wire order, splitting at key boundaries."""
        return split_transfer(self._buckets[bucket_id], self.logical_shards, start, stop)

    def arena_interval(self, arena_id: str, start: int, stop: int) -> tuple[FieldSlice, ...]:
        """Read valid fields only. A reserved gap is never a parameter."""
        return split_transfer(self._arenas[arena_id], self.logical_shards, start, stop)

    def arena_offsets(self, key: str, kind: str, pieces: Iterable[Piece], *,
                      state_name: str | None = None) -> tuple[str, int, int]:
        """Invert a global cover for one key into its existing persistent view."""
        arena, region = self.layout.region(key, kind, state_name)
        start, stop = local_interval(self.logical_shards[key], pieces)
        return arena.id, region.offset_elements + start, region.offset_elements + stop

    def to_dict(self, *, _sliced_plan: SlicedPlan | None = None) -> dict:
        """Detached report. Index shared arenas and task state once, independently of key count."""
        plan = self.layout.optimizer_plan
        entries, transfers, arenas = {}, [], {}
        sharded = _sliced_plan is not None and _sliced_plan.weight_partition == "sharded"
        # A sharded weight has its own wire interval even when its base bucket
        # contains several keys. Each such interval starts at zero.
        buckets = (tuple(b for t in _sliced_plan.transfers for b in t.buckets)
                   if sharded else self.layout.buckets)
        for bucket in buckets:
            transfers.append({
                "bucket": bucket.id, "keys": bucket.keys, "stage": bucket.stage, "group": bucket.group,
                "norm_owner": bucket.owner_rank, "owners": bucket.owner_ranks,
                "device_publication": bucket.device_publication,
                "subgroups": [(o.group.name, o.owner_rank) for o in bucket.optimizer_owners],
            })
            for region in bucket.regions:
                key = region.key
                shard = self.logical_shards[key]
                tasks = plan.tasks_by_key.get(key, ()) if plan else ()
                entries[key] = {
                    "logical_shard": asdict(shard), "pieces": [asdict(p) for p in field_pieces(shard)],
                    "bucket": bucket.id, "wire_offset": region.offset_elements, "numel": region.numel,
                    "fields": [], "optimizer_tasks": [task.id for task in tasks],
                }
        buffers = self.layout.buffers
        if _sliced_plan is not None:
            if sharded:
                buffers = tuple(b for rank in _sliced_plan.ranks for b in _sliced_plan.persistent_buffers(rank))
            else:
                buffers = tuple(b for b in buffers if b.kind not in {"master", "state"}) + tuple(
                    b for rank in _sliced_plan.ranks for b in _sliced_plan.buffers(rank))
            for entry in entries.values():
                entry["owner_slices"] = []
            for rank in _sliced_plan.ranks:
                for part in _sliced_plan.slices(rank):
                    pieces = field_pieces(self.logical_shards[part.key], part.start, part.stop)
                    entries[part.key]["owner_slices"].append({
                        "rank": rank, "start": part.start, "stop": part.stop, "offset": part.offset,
                        "pieces": [asdict(piece) for piece in pieces],
                    })
            for transfer in transfers:
                owners = sorted({part["rank"] for key in transfer["keys"]
                                 for part in entries[key]["owner_slices"]})
                hybrid = _sliced_plan.for_key(transfer["keys"][0]).hybrid if sharded else None
                norm_owners = [r for r in owners if hybrid is None or hybrid.canonical(r) == r]
                transfer.update(owners=owners, norm_owner=None, norm_owners=norm_owners, device_publication=not sharded)
        for arena in buffers:
            arenas[arena.id] = {
                "kind": arena.kind, "state_name": arena.state_name, "dtype": arena.dtype,
                "location": arena.location, "ranks": arena.ranks, "cpu_locations": arena.cpu_locations,
                "capacity": arena.numel, "padding": arena.numel - sum(r.numel for r in arena.regions),
            }
            for region in arena.regions:
                entries[region.key]["fields"].append({"arena": arena.id, "offset": region.offset_elements})
        return {
            "offset_unit": "elements", "storage_keys": dict(self.storage_keys), "parameters": entries,
            "transfers": transfers, "arenas": arenas,
            "optimizer_tasks": {task.id: {
                "host": task.host_rank, "copy": task.copy_index, "location": task.state_residency,
                "math_shape": task.math_shape, "states": [asdict(s) for s in task.math_plan.states],
            } for task in plan.tasks} if plan else {},
        }

"""Bind live compute weights to canonical model identities at a training step boundary."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import replace
from math import prod
from types import MappingProxyType

from ...core.parameter_sharding import ParameterShard
from ...resharding.layout import Layout, Shard, Slot, TensorLayout
from ..state.field_coordinates import field_pieces
from ..state.store import ParameterStore
from .engine import TrainingEngine


def weight_source(trainer: TrainingEngine | ParameterStore, *, participant: int | None = None,
                  parameter_shards: Mapping[str, ParameterShard] | None = None):
    """Describe one producer rank without reading weights or optimizer state.

    Complete parameters use their registered store keys as canonical names.
    Pass physical key -> named global ParameterShard for a different name or TP
    partition. Existing optimizer-plan bindings already supply both facts.
    A bare store carries no block declarations: describe any unbound TP slices
    explicitly. The endpoint is reusable across completed training steps.
    """
    from ...orchestration.weight_handoff import Source

    engine = trainer if isinstance(trainer, TrainingEngine) else None
    store = engine.store if engine is not None else trainer
    if not isinstance(store, ParameterStore):
        raise TypeError("weight_source requires a TrainingEngine or ParameterStore")
    if participant is None:
        participant = store.rank
    if type(participant) is not int or participant < 0:
        raise ValueError("Source participant must be a nonnegative integer")
    if parameter_shards is not None and not isinstance(parameter_shards, Mapping):
        raise TypeError("parameter_shards must map store keys to ParameterShard values")
    declarations = dict(parameter_shards or {})
    if any(type(key) is not str or not isinstance(value, ParameterShard) for key, value in declarations.items()):
        raise TypeError("parameter_shards must map store keys to ParameterShard values")
    if declarations.keys() - store.entries.keys():
        raise ValueError("Unknown source store key in parameter_shards")
    if store.optimizer_plan is not None:
        for key, binding in store.optimizer_plan.parameter_shards_by_rank.get(store.rank, {}).items():
            declared = replace(binding.shard, key=binding.logical_key)
            if declarations.setdefault(key, declared) != declared:
                raise ValueError(f"Source declaration differs from optimizer shard identity for {key!r}")
    if engine is not None:
        for call in engine.invocations:
            block = call.block
            for name, (_, shard) in getattr(block, "parameter_sharding", {}).items():
                key = block.parameter_names[name]
                if key not in declarations and shard.is_sharded and key != name:
                    raise ValueError(f"Declare the canonical parameter_shards identity for TP store key {key!r}")
                declared = declarations.setdefault(key, replace(shard, key=key))
                if replace(shard, key=declared.key) != declared:
                    raise ValueError(f"Source declaration differs from the model partition for {key!r}")

    if store.weight_partition == "sharded":
        return _sharded_source(store, participant, declarations)

    placements = defaultdict(list)
    for key, entry in store.weights.entries.items():
        shape = tuple(entry.backing.shape)
        declared = declarations.get(key)
        slot = Slot(participant, key)
        if declared is None:
            name, global_shape, shard = key, shape, Shard.full(shape, (slot,))
        else:
            if declared.local_shape != shape:
                raise ValueError(f"Source shard shape differs from the local weight for {key!r}")
            name, global_shape = declared.key, declared.global_shape
            shard = Shard.from_parameter_shard(declared, (slot,))
        placements[name, global_shape, entry.spec.dtype].append(shard)
    layout = Layout(tuple(TensorLayout(("weight", name), shape, dtype, tuple(shards))
                          for (name, shape, dtype), shards in placements.items()))
    return Source(store.weights, layout)


def _sharded_source(store, participant, declarations):
    """Project each owned interval into zero-copy rectangles of the committed FP32 shard."""
    from ...orchestration.weight_handoff import Source, WeightViews

    placements, schemas, views = defaultdict(list), {}, {}
    for key, entry in store.entries.items():
        shape = entry.logical_shape
        declared = declarations.get(key) or ParameterShard(key, shape)
        if declared.local_shape != shape:
            raise ValueError(f"Source shard shape differs from the local weight for {key!r}")
        part = store.sliced_plan.local_region(store.rank, key)
        if part is None:
            continue
        # Disjoint TP column ranges can interleave within a single flat DP cut.
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        for index, piece in enumerate(field_pieces(declared, part.start, part.stop)):
            name = f"{key}/{index}"
            start = sum(x * stride for x, stride in zip(piece.local_offset, strides))
            views[name] = key, start - part.start, strides
            schemas[name] = piece.extent, entry.spec.dtype
            local = replace(piece, local_offset=(0,) * len(shape))
            shard = Shard(piece.extent, (local,), (Slot(participant, name),))
            placements[declared.key, declared.global_shape, entry.spec.dtype].append(shard)

    @contextmanager
    def export_weights(keys, version):
        if type(version) is not int or version < 0:
            raise ValueError("Export version must be a nonnegative integer")
        with store.lock:
            # Even a rank with no valid elements must admit the same published epoch.
            store.weights.require_version(version)
            entries = {key: store._sharded_entry(key, version) for key in store.entries}
            tensors = {}
            for name in keys:
                key, offset, strides = views[name]
                master = entries[key].master
                tensors[name] = master.as_strided(schemas[name][0], strides, master.storage_offset() + offset)
            for entry in entries.values():
                entry.active_leases += 1
        try:
            yield tensors
        finally:
            with store.lock:
                for entry in entries.values():
                    entry.active_leases -= 1
                tensors.clear()

    layout = Layout(tuple(TensorLayout(("weight", name), shape, dtype, tuple(shards))
                          for (name, shape, dtype), shards in placements.items()))
    return Source(WeightViews(store.device, MappingProxyType(schemas), export_weights), layout)

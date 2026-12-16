"""Bind live compute weights to canonical model identities at a training step boundary."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import replace

from ...core.parameter_sharding import ParameterShard
from ...resharding.layout import Layout, Shard, Slot, TensorLayout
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
    if getattr(store, "weight_partition", None) == "sharded":
        raise ValueError("FSDP shards require a shard-aware weight source")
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

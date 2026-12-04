"""Bind explicit model TP declarations to stable logical and storage keys."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...core.parameter_sharding import collect_parameter_sharding
from ..optimizers.distributed import OptimizerParameterShard


def collect_optimizer_parameter_shards(
    model: Any, parameter_names: Mapping[str, str] | None = None, *, include_complete: bool = False,
) -> tuple[OptimizerParameterShard, ...]:
    """Describe this rank; callers exchange records before global planning.

    Logical identity is the first original model path of a tied parameter.
    Storage keys are explicit; their spelling never implies TP coordinates.
    Complete replicas are omitted by default. ``include_complete=True`` also
    emits declared complete parameters, allowing explicit optimizer-unit
    policies at TP size one without changing their mathematical boundaries.
    """
    if type(include_complete) is not bool:
        raise TypeError("include_complete must be a bool")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if parameter_names is not None and (not isinstance(parameter_names, Mapping)
                                       or set(parameter_names) != set(parameters)):
        raise ValueError("parameter_names must cover all model parameter paths, including aliases")
    identities, used_keys, result = {}, {}, {}
    sharding = collect_parameter_sharding(model)
    for name, parameter in parameters.items():
        logical = identities.setdefault(id(parameter), name)
        key = logical if parameter_names is None else parameter_names[name]
        if not isinstance(key, str) or not key or key.strip() != key:
            raise ValueError("Optimizer storage keys must be nonempty trimmed strings")
        if used_keys.setdefault(key, id(parameter)) != id(parameter):
            raise ValueError("Distinct model parameters cannot share an optimizer storage key")
        if logical in result and result[logical].store_key != key:
            raise ValueError("Aliases must share one optimizer storage key")
        declared = sharding.get(name)
        if declared is None:
            continue
        contract, shard = declared
        if not include_complete and (shard.axis is None or not shard.is_sharded):
            continue
        bound = OptimizerParameterShard(logical, key, contract.group.ranks[contract.rank], contract.group, shard)
        if logical in result and result[logical].signature != bound.signature:
            raise ValueError("Shared optimizer aliases have conflicting TP declarations")
        result[logical] = bound
    return tuple(result[key] for key in sorted(result))


__all__ = ["collect_optimizer_parameter_shards"]

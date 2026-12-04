"""Explicit global-to-local parameter regions, independent of tensor runtimes.

Symbol index:
    ParameterShard             Ordered regions along one global tensor axis.
    ParameterShardingContract  Complete module coverage and a parallel binding.
    declare/get/validate_parameter_sharding  Factory declarations and checks.
    collect_parameter_sharding Namespaced declarations in a composed model.

These records describe storage and replica-gradient facts, not optimizer math.
An undeclared parameter has no inferred distributed identity. A TP shard is not
an independent matrix optimization unit merely because its local tensor is 2D.
"""
from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from typing import Any

from .communication import GroupSpec


@dataclass(frozen=True)
class ParameterShard:
    """A local tensor formed by concatenating ordered global-axis intervals.

    ``axis=None`` declares a complete replica, with empty ``ranges``. Fused
    QKV can specify three disjoint intervals without pretending their local
    concatenation is one contiguous slice of the global parameter. ``sum``
    means replica gradients contain distinct contributions across the declared
    group; ``none`` means no additional reduction is requested by this layout.
    The records do not perform that reduction or select an optimizer.
    """

    key: str
    global_shape: tuple[int, ...]
    axis: int | None = None
    ranges: tuple[tuple[int, int], ...] = ()
    gradient_reduction: str = "none"

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key or self.key.strip() != self.key:
            raise ValueError("Parameter shard key must be a nonempty trimmed string")
        if isinstance(self.global_shape, (str, bytes)):
            raise TypeError("Global parameter shape must be a dimension sequence")
        shape = tuple(self.global_shape)
        if any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("Global parameter shape requires positive integer dimensions")
        if isinstance(self.ranges, (str, bytes)):
            raise TypeError("Parameter shard ranges must be integer interval pairs")
        ranges = []
        for region in self.ranges:
            if isinstance(region, (str, bytes)):
                raise TypeError("Parameter shard ranges must be integer interval pairs")
            bounds = tuple(region)
            if len(bounds) != 2 or any(type(bound) is not int for bound in bounds):
                raise ValueError("Parameter shard ranges must be integer interval pairs")
            ranges.append(bounds)
        ranges = tuple(ranges)
        if self.axis is None:
            if ranges:
                raise ValueError("Complete parameter replicas cannot declare shard ranges")
        else:
            if type(self.axis) is not int or not 0 <= self.axis < len(shape):
                raise ValueError("Parameter shard axis must index the global shape")
            if not ranges:
                raise ValueError("A parameter shard requires at least one nonempty range")
            end = 0
            for start, stop in ranges:
                if not 0 <= start < stop <= shape[self.axis] or start < end:
                    raise ValueError("Parameter shard ranges must be ordered, nonoverlapping and in bounds")
                end = stop
        if self.gradient_reduction not in {"none", "sum"}:
            raise ValueError("Parameter gradient_reduction must be 'none' or 'sum'")
        if self.axis is not None and self.gradient_reduction != "none":
            raise ValueError("Only complete replicas can request replica gradient reduction")
        object.__setattr__(self, "global_shape", shape)
        object.__setattr__(self, "ranges", ranges)

    @property
    def local_shape(self) -> tuple[int, ...]:
        if self.axis is None:
            return self.global_shape
        dimensions = list(self.global_shape)
        dimensions[self.axis] = sum(stop - start for start, stop in self.ranges)
        return tuple(dimensions)

    @property
    def is_sharded(self) -> bool:
        return self.local_shape != self.global_shape


@dataclass(frozen=True)
class ParameterShardingContract:
    """One module's complete parameter distribution on a group-local rank."""

    group: GroupSpec
    rank: int
    parameters: tuple[ParameterShard, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.group, GroupSpec):
            raise TypeError("Parameter sharding requires an explicit GroupSpec")
        if type(self.rank) is not int or not 0 <= self.rank < len(self.group.ranks):
            raise ValueError("Parameter sharding rank must be a group-local rank")
        if isinstance(self.parameters, (str, bytes)):
            raise TypeError("Parameter sharding entries must be ParameterShard values")
        parameters = tuple(self.parameters)
        if any(not isinstance(item, ParameterShard) for item in parameters):
            raise TypeError("Parameter sharding entries must be ParameterShard values")
        if len({item.key for item in parameters}) != len(parameters):
            raise ValueError("Parameter sharding entries must have unique keys")
        object.__setattr__(self, "parameters", parameters)


def get_parameter_sharding(module: Any) -> ParameterShardingContract | None:
    """Read an explicit immutable declaration, without inferring tensor roles."""
    contract = getattr(module, "_tierweave_parameter_sharding_contract", None)
    if contract is not None and not isinstance(contract, ParameterShardingContract):
        raise TypeError("Parameter sharding declaration must be ParameterShardingContract")
    return contract


def _region_identity(shard: ParameterShard) -> tuple[Any, ...]:
    return shard.global_shape, shard.axis, shard.ranges, shard.gradient_reduction


def validate_parameter_sharding(module: Any) -> ParameterShardingContract | None:
    """Validate complete local coverage, tensor shapes and tied declarations."""
    contract = get_parameter_sharding(module)
    if contract is None:
        return None
    named_parameters = getattr(module, "named_parameters", None)
    if not callable(named_parameters):
        raise TypeError("A parameter sharding declaration requires named_parameters")
    parameters = dict(named_parameters(remove_duplicate=False))
    if {shard.key for shard in contract.parameters} != set(parameters):
        raise ValueError("Parameter sharding declaration must cover all parameters exactly")
    aliases = {}
    for shard in contract.parameters:
        parameter = parameters[shard.key]
        if tuple(parameter.shape) != shard.local_shape:
            raise ValueError(f"Parameter sharding local shape differs for {shard.key!r}")
        identity = _region_identity(shard)
        previous = aliases.setdefault(id(parameter), identity)
        if previous != identity:
            raise ValueError("Tied parameters must have identical sharding declarations")
    return contract


def declare_parameter_sharding(module: Any, contract: ParameterShardingContract) -> Any:
    """Attach a factory declaration, restoring the old value on validation failure."""
    if not isinstance(contract, ParameterShardingContract):
        raise TypeError("Parameter sharding declaration must be ParameterShardingContract")
    absent = object()
    previous = getattr(module, "_tierweave_parameter_sharding_contract", absent)
    module._tierweave_parameter_sharding_contract = contract
    try:
        validate_parameter_sharding(module)
    except Exception:
        if previous is absent:
            delattr(module, "_tierweave_parameter_sharding_contract")
        else:
            module._tierweave_parameter_sharding_contract = previous
        raise
    return module


def collect_parameter_sharding(module: Any) -> dict[str, tuple[ParameterShardingContract, ParameterShard]]:
    """Return declared facts indexed by complete model-local parameter paths.

    Undeclared parameters are absent. Nested declarations may not cover the
    same path twice. Shared tensor aliases must agree even across components.
    This construction-time traversal owns no tensor data or collective calls.
    """
    named_modules = getattr(module, "named_modules", None)
    if callable(named_modules):
        try:
            signature(named_modules).bind(remove_duplicate=False)
        except (TypeError, ValueError):
            # Metadata-only adapters need not expose PyTorch's optional flag.
            nodes = named_modules()
        else:
            nodes = named_modules(remove_duplicate=False)
    else:
        nodes = (("", module),)
    result, aliases = {}, {}
    for path, child in nodes:
        contract = validate_parameter_sharding(child)
        if contract is None:
            continue
        parameters = dict(child.named_parameters(remove_duplicate=False))
        for shard in contract.parameters:
            key = f"{path}.{shard.key}" if path else shard.key
            if key in result:
                raise ValueError(f"Overlapping parameter sharding declarations for {key!r}")
            identity = contract.group, contract.rank, _region_identity(shard)
            previous = aliases.setdefault(id(parameters[shard.key]), identity)
            if previous != identity:
                raise ValueError("Tied parameters must have identical sharding declarations")
            result[key] = contract, shard
    return result


__all__ = (
    "ParameterShard", "ParameterShardingContract", "declare_parameter_sharding",
    "get_parameter_sharding", "validate_parameter_sharding", "collect_parameter_sharding",
)

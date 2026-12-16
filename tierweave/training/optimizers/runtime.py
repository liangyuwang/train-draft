"""Bind optimizer scalars to immutable step controls before execution begins.

Bindings are part of the static optimizer declaration. Their values belong to
one admitted step, so schedules neither rebuild plans nor mutate saved recipes.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from types import MappingProxyType
from typing import Any, get_type_hints

from ...core.step_context import StepContext, current_step_context
from .catalog import find_algorithm
from .config import OptimizerConfig


@lru_cache(maxsize=256)
def _config_schema(cls: type) -> tuple[frozenset[str], dict[str, type]]:
    return frozenset(item.name for item in fields(cls)), get_type_hints(cls)


@lru_cache(maxsize=256)
def _canonical_bindings(pairs: tuple[tuple[str, str], ...]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(pairs))


def _binding_types(config: OptimizerConfig) -> dict[str, type]:
    algorithm = find_algorithm(config.kind)
    allowed = algorithm.runtime_fields
    if not isinstance(allowed, frozenset) or any(type(name) is not str for name in allowed):
        raise TypeError("Optimizer runtime_fields must be a frozenset of field names")
    available, annotations = _config_schema(type(config))
    result = {}
    for name, _ in config.bindings:
        if name in {"kind", "bindings"} or "dtype" in name or name not in available or name not in allowed:
            raise ValueError(f"Optimizer {config.kind!r} does not support runtime field {name!r}")
        dtype = annotations.get(name)
        if dtype not in (bool, int, float):
            raise TypeError(f"Runtime optimizer field {name!r} must declare a bool, int or float type")
        result[name] = dtype
    return result


@dataclass(frozen=True)
class RuntimeOptimizerConfig(OptimizerConfig):
    """Static settings with explicit field-to-StepContext control bindings.

    For example, ``bindings={"lr": "optim.lr", "momentum": "optim.momentum"}``
    reads those controls at each step admission. Ordinary OptimizerConfig keeps
    its original serialization and checkpoint compatibility.
    """

    bindings: tuple[tuple[str, str], ...] | Mapping[str, str] = ()

    def __post_init__(self) -> None:
        source = self.bindings.items() if isinstance(self.bindings, Mapping) else self.bindings
        if isinstance(source, (str, bytes)):
            raise TypeError("Optimizer bindings must map field names to step control names")
        try:
            pairs = tuple(tuple(item) for item in source)
        except TypeError as error:
            raise TypeError("Optimizer bindings must map field names to step control names") from error
        if any(len(item) != 2 or any(type(name) is not str or not name or name.strip() != name
                                    for name in item) for item in pairs):
            raise ValueError("Optimizer bindings require nonempty field and control names")
        if len({item[0] for item in pairs}) != len(pairs):
            raise ValueError("Optimizer runtime fields may only be bound once")
        object.__setattr__(self, "bindings", _canonical_bindings(pairs))
        _binding_types(self)
        super().__post_init__()


def plain_optimizer_settings(config: OptimizerConfig) -> bool:
    """Reading these settings cannot invoke user-defined optimizer controls."""
    return (type(config) in (OptimizerConfig, RuntimeOptimizerConfig)
            and all(type(getattr(config, name)) in (bool, int, float, str)
                    for name in OptimizerConfig.__dataclass_fields__))


def _resolve_values(config: RuntimeOptimizerConfig, context: StepContext,
                    types: Mapping[str, type] | None = None) -> RuntimeOptimizerConfig:
    if not isinstance(context, StepContext):
        raise TypeError("Runtime optimizer settings require a StepContext")
    types = _binding_types(config) if types is None else types
    values = {}
    for field, control in config.bindings:
        if control not in context.values:
            raise ValueError(f"Missing step control {control!r} for optimizer field {field!r}")
        value, dtype = context.values[control], types[field]
        if dtype is float:
            if type(value) not in (float, int):
                raise TypeError(f"Optimizer field {field!r} requires a numeric step control, excluding bool")
            value = float(value)
        elif type(value) is not dtype:
            raise TypeError(f"Optimizer field {field!r} requires a {dtype.__name__} step control")
        values[field] = value
    # A resolved object remains the same declared recipe. Resolution itself
    # never recursively resolves the result; task bindings retain the snapshot.
    return replace(config, **values)


def resolve_optimizer_config(config: OptimizerConfig, ctx: Any = None) -> OptimizerConfig:
    """Read an admitted snapshot, or explicitly resolve a standalone step.

    Task callbacks must use the admission snapshot. Resolving controls again
    inside a task could turn one update into two different optimizer recipes.
    """
    if not isinstance(config, RuntimeOptimizerConfig):
        return config
    bindings = getattr(ctx, "bindings", None)
    if bindings is not None:
        snapshots = getattr(bindings, "optimizer_configs", {})
        if id(config) not in snapshots:
            raise ValueError("Runtime optimizer configuration has no admitted step snapshot")
        return snapshots[id(config)]
    context = ctx if isinstance(ctx, StepContext) else current_step_context()
    if context is None:
        raise ValueError("Runtime optimizer settings require an explicit step context")
    return _resolve_values(config, context)


def _algorithm_guard(algorithm: Any) -> tuple[Any, ...]:
    methods = tuple(getattr(method, "__func__", method) for method in (
        algorithm.state_specs, algorithm.phases, algorithm.cpu_offload_boundary,
        algorithm.workspace_bytes, algorithm.plan_cache_key, algorithm.validate_config,
        algorithm.validate_shape, algorithm.plan))
    return (id(algorithm), algorithm.kind, algorithm.recipe, algorithm.plan_generation,
            algorithm.runtime_fields, methods)


@dataclass(frozen=True)
class _PlanCheck:
    config: RuntimeOptimizerConfig
    shape: tuple[int, ...]
    signature: tuple[Any, ...]
    cache_key: Any
    guard: tuple[Any, ...]


def logical_shape(entry: Any) -> tuple[int, ...]:
    """Shape seen by the optimizer, independent of a local storage interval."""
    shape = getattr(entry, "logical_shape", None)
    return tuple(entry.backing.shape if shape is None else shape)


class OptimizerRuntimeAdmission:
    """Validate all local and remote task recipes before any step mutation.

    Static shape plans and binding types are cached. Algorithms declaring a
    structural plan-cache key need no plan construction on subsequent steps;
    custom uncached algorithms are checked against the original plan each time.
    """

    def __init__(self) -> None:
        self._optimizer_plan = None
        self._task_records: tuple[Any, ...] = ()
        self._tasks_by_key: dict[str, tuple[Any, ...]] = {}
        self._entry_identity: tuple[Any, ...] | None = None
        self._checks: tuple[_PlanCheck, ...] = ()
        self._configs: dict[int, RuntimeOptimizerConfig] = {}
        self._types: dict[int, dict[str, type]] = {}

    def _prepare(self, entries: Mapping[str, Any], optimizer_plan: Any) -> None:
        changed = optimizer_plan is not self._optimizer_plan
        task_records, tasks_by_key = self._task_records, self._tasks_by_key
        if changed:
            task_records = () if optimizer_plan is None else tuple(optimizer_plan.tasks)
            by_key: dict[str, list[Any]] = {}
            for task in task_records:
                for shard in task.shards:
                    by_key.setdefault(shard.key, []).append(task)
            tasks_by_key = {key: tuple(tasks) for key, tasks in by_key.items()}
        identity = tuple((key, id(entry.spec.optimizer), logical_shape(entry))
                         for key, entry in entries.items())
        if not changed and identity == self._entry_identity:
            return
        records: dict[tuple[int, tuple[int, ...]], tuple[RuntimeOptimizerConfig, Any]] = {}

        def add(config: OptimizerConfig, shape: tuple[int, ...], expected: Any = None) -> None:
            if isinstance(config, RuntimeOptimizerConfig):
                key = (id(config), tuple(shape))
                previous = records.get(key)
                if previous is not None and previous[1] is not None and expected is not None and (
                        previous[1].signature != expected.signature):
                    raise ValueError("Optimizer tasks disagree on their runtime configuration plan")
                records[key] = (config, expected if expected is not None else previous[1] if previous else None)

        for key, entry in entries.items():
            tasks = tasks_by_key.get(key, ())
            if tasks:
                for task in tasks:
                    add(entry.spec.optimizer, task.math_shape, task.math_plan)
            else:
                add(entry.spec.optimizer, logical_shape(entry))
        for task in task_records:
            add(task.optimizer, task.math_shape, task.math_plan)
        checks, configs, types = [], {}, {}
        for (config_id, shape), (config, expected) in records.items():
            algorithm = find_algorithm(config.kind)
            plan = algorithm.plan(shape, config)
            if expected is not None and plan.signature != expected.signature:
                raise ValueError("Runtime optimizer base configuration differs from the planned task")
            checks.append(_PlanCheck(config, shape, plan.signature, algorithm.plan_cache_key(config),
                                     _algorithm_guard(algorithm)))
            configs[config_id] = config
            types[config_id] = _binding_types(config)
        self._optimizer_plan = optimizer_plan
        self._task_records, self._tasks_by_key = task_records, tasks_by_key
        self._entry_identity = identity
        self._checks, self._configs, self._types = tuple(checks), configs, types

    def resolve(self, entries: Mapping[str, Any], optimizer_plan: Any,
                context: StepContext) -> Mapping[int, OptimizerConfig]:
        self._prepare(entries, optimizer_plan)
        resolved = {identity: _resolve_values(config, context, self._types[identity])
                    for identity, config in self._configs.items()}
        for check in self._checks:
            algorithm = find_algorithm(check.config.kind)
            if _algorithm_guard(algorithm) != check.guard:
                raise ValueError("Optimizer runtime capabilities or plan declarations changed after admission")
            effective = resolved[id(check.config)]
            algorithm.validate_shape(check.shape, effective)
            key = algorithm.plan_cache_key(effective)
            # The cache key is an explicit structural promise. An uncached
            # extension still receives full structural checking on every step.
            if check.cache_key is None or key != check.cache_key:
                if algorithm.plan(check.shape, effective).signature != check.signature:
                    raise ValueError("Runtime optimizer controls changed the planned state or phase contract")
        return MappingProxyType(resolved)


__all__ = ("RuntimeOptimizerConfig", "OptimizerRuntimeAdmission", "resolve_optimizer_config")

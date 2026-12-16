"""Explicit algorithm registration; an existing identifier cannot be replaced."""
from __future__ import annotations

import re
from collections import OrderedDict
from types import FunctionType, MappingProxyType
from typing import Literal

from .adamw import AdamWOptimizer
from .base import Optimizer
from .config import OptimizerConfig
from .muon import MuonOptimizer
from .catalog import add_algorithm, find_algorithm
from .contracts import OptimizerBenchmark


def _declarations(optimizer: Optimizer) -> tuple[OptimizerBenchmark, ...]:
    # A subclass may change the state schema or algorithm. It must opt in
    # explicitly rather than publishing its parent's reference and recipe.
    entries = vars(type(optimizer)).get("benchmarks", ())
    if not isinstance(entries, tuple) or not all(isinstance(item, OptimizerBenchmark) for item in entries):
        raise TypeError("Optimizer benchmarks must be a tuple of OptimizerBenchmark declarations")
    return entries


def register_optimizer(optimizer: Optimizer) -> None:
    if not isinstance(optimizer, Optimizer):
        raise TypeError("Registered optimizers must implement Optimizer")
    if not isinstance(optimizer.kind, str) or not optimizer.kind or optimizer.kind.strip() != optimizer.kind:
        raise ValueError("Optimizer kind must be nonempty text without surrounding whitespace")
    if not isinstance(optimizer.recipe, str) or re.search(r"[.@/:-]v?[0-9][A-Za-z0-9_.+-]*$", optimizer.recipe) is None:
        raise ValueError("Optimizer recipe must be a versioned identifier")
    _declarations(optimizer)
    add_algorithm(optimizer.kind, optimizer)


def get_optimizer(config: OptimizerConfig) -> Optimizer:
    return find_algorithm(config.kind)


_ABSENT = object()
# Attribute lookup, planning and math reached by eager update/finish.
_CALCULATION_FIELDS = (
    "__getattribute__", "__getattr__", "__dict__", "__setattr__", "_plan_cache",
    "eager_matrix_batch_bytes_per_element", "supports_independent_matrix_batches", "kind", "recipe",
    "plan_generation", "plan_cache_key", "plan", "validate_config", "validate_shape", "state_specs",
    "phases", "workspace_bytes", "cpu_offload_boundary", "scale_gradient", "update_direction", "finish",
    "_validate_state", "_run", "_check_payload", "_device_key", "execute_phase",
)


class _KernelBindings:
    """An identity key that never calls equality or hashing on a replacement."""

    __slots__ = ("references",)

    def __init__(self, references: tuple) -> None:
        self.references = references

    def __hash__(self) -> int:
        return hash(tuple(map(id, self.references)))

    def __eq__(self, other: object) -> bool:
        return (type(other) is _KernelBindings and len(self.references) == len(other.references)
                and all(a is b for a, b in zip(self.references, other.references)))


class _BuiltinCalculation:
    """Registration-time evidence that a candidate calculation is still pure."""

    def __init__(self, algorithm: Optimizer, kernel_names: tuple[str, ...], *, commit: bool = False) -> None:
        self.algorithm = algorithm
        # Pure size hint for the cheap no-match test. Actual admission uses
        # the live recipe after checking this registered implementation.
        self.element_bytes = algorithm.eager_matrix_batch_bytes_per_element(OptimizerConfig(kind=algorithm.kind))
        self.mro = type(algorithm).__mro__
        # Keep live mapping proxies. Reading raw descriptors also detects new
        # overrides of an inherited target without invoking the replacement.
        names = (*_CALCULATION_FIELDS, "prepare", "apply_master_") if commit else _CALCULATION_FIELDS
        self.instance_fields = frozenset(names) - {"_plan_cache"}
        self.fields = tuple((ns, tuple((name, ns.get(name, _ABSENT)) for name in names))
                            for ns in map(vars, self.mro[:-1]))
        self.kernel_globals = type(algorithm).execute_phase.__globals__
        self.kernel_names = kernel_names
        self.fields += ((self.kernel_globals, tuple((name, self.kernel_globals[name]) for name in kernel_names)),)
        self.methods = tuple((fn, fn.__code__, fn.__defaults__) for _, fields in self.fields for _, field in fields
                             for fn in (field.__func__ if type(field) is staticmethod else field,)
                             if type(fn) is FunctionType)

    def kernel_bindings(self) -> _KernelBindings:
        """Local implementation dependencies of this optimizer's phase functions."""
        bindings = []
        for name in self.kernel_names:
            fn = self.kernel_globals.get(name, _ABSENT)
            bindings.append(fn)
            if type(fn) is FunctionType:
                bindings.extend((fn.__code__, fn.__defaults__))
        return _KernelBindings(tuple(bindings))

    def matches(self) -> bool:
        if type(self.algorithm).__mro__ is not self.mro:
            return False
        for namespace, fields in self.fields:
            if any(namespace.get(name, _ABSENT) is not old for name, old in fields):
                return False
        if any(fn.__code__ is not code or fn.__defaults__ is not defaults for fn, code, defaults in self.methods):
            return False
        # Arbitrary labels and Python introspection caches never affect these
        # calls. An actual instance override or dynamic plan cache can.
        fields = vars(self.algorithm)
        return (self.instance_fields.isdisjoint(fields)
                and ("_plan_cache" not in fields or type(fields["_plan_cache"]) is OrderedDict))


# Only these exact builtins may regroup CPU commits across source buckets.
# The direct path has one dedicated writer. The transform path has one
# independent scratch window. Neither permission is inherited by a subclass.
CpuUpdateRoute = Literal["direct", "transform"]
CPU_DIRECT_KIND = AdamWOptimizer.kind
_CPU_UPDATE_ROUTES = MappingProxyType({CPU_DIRECT_KIND: "direct", MuonOptimizer.kind: "transform"})


_builtin_calculations = {}
_builtin_commits = {}
for _algorithm, _kernels in ((AdamWOptimizer(), ("adamw_moments", "adamw_direction")),
                             (MuonOptimizer(), ("muon_orthogonalize",))):
    register_optimizer(_algorithm)
    commit_guard = _BuiltinCalculation(_algorithm, _kernels, commit=True)
    _builtin_commits[_algorithm.kind] = commit_guard
    _builtin_calculations[_algorithm.kind] = (
        commit_guard if _algorithm.kind == CPU_DIRECT_KIND else _BuiltinCalculation(_algorithm, _kernels))


def builtin_calculation(kind: str, *, commit: bool = False) -> _BuiltinCalculation | None:
    return (_builtin_commits if commit else _builtin_calculations).get(kind)


def independent_optimizer_commit(kind: str) -> bool:
    """Whether this registered optimizer still has the built-in per-key effects."""
    rule = builtin_calculation(kind, commit=True)
    return rule is not None and find_algorithm(kind) is rule.algorithm and rule.matches()


def cpu_update_route(kind: str) -> CpuUpdateRoute | None:
    """Resolve a work route during planning, with the live commit guard."""
    route = _CPU_UPDATE_ROUTES.get(kind)
    return route if route is not None and independent_optimizer_commit(kind) else None

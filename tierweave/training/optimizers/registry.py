"""Explicit algorithm registration; an existing identifier cannot be replaced."""
from __future__ import annotations

import re
from collections import OrderedDict
from types import FunctionType

from .adamw import AdamWOptimizer
from .base import Optimizer
from .config import OptimizerConfig
from .muon import MuonOptimizer
from .catalog import add_algorithm, find_algorithm


def register_optimizer(optimizer: Optimizer) -> None:
    if not isinstance(optimizer, Optimizer):
        raise TypeError("Registered optimizers must implement Optimizer")
    if not isinstance(optimizer.kind, str) or not optimizer.kind or optimizer.kind.strip() != optimizer.kind:
        raise ValueError("Optimizer kind must be nonempty text without surrounding whitespace")
    if not isinstance(optimizer.recipe, str) or re.search(r"[.@/:-]v?[0-9][A-Za-z0-9_.+-]*$", optimizer.recipe) is None:
        raise ValueError("Optimizer recipe must be a versioned identifier")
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
_INSTANCE_FIELDS = frozenset(_CALCULATION_FIELDS) - {"_plan_cache"}


class _BuiltinCalculation:
    """Registration-time evidence that a candidate calculation is still pure."""

    def __init__(self, algorithm: Optimizer) -> None:
        self.algorithm = algorithm
        # Pure size hint for the cheap no-match test. Actual admission uses
        # the live recipe after checking this registered implementation.
        self.element_bytes = algorithm.eager_matrix_batch_bytes_per_element(OptimizerConfig(kind=algorithm.kind))
        self.mro = type(algorithm).__mro__
        # Keep live mapping proxies. Reading raw descriptors also detects new
        # overrides of an inherited target without invoking the replacement.
        self.fields = tuple((ns, tuple((name, ns.get(name, _ABSENT)) for name in _CALCULATION_FIELDS))
                            for ns in map(vars, self.mro[:-1]))
        self.methods = tuple((fn, fn.__code__, fn.__defaults__) for _, fields in self.fields for _, field in fields
                             for fn in (field.__func__ if type(field) is staticmethod else field,)
                             if type(fn) is FunctionType)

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
        return (_INSTANCE_FIELDS.isdisjoint(fields)
                and ("_plan_cache" not in fields or type(fields["_plan_cache"]) is OrderedDict))


_builtin_calculations = {}
for _algorithm in (AdamWOptimizer(), MuonOptimizer()):
    register_optimizer(_algorithm)
    _builtin_calculations[_algorithm.kind] = _BuiltinCalculation(_algorithm)


def builtin_calculation(kind: str) -> _BuiltinCalculation | None:
    return _builtin_calculations.get(kind)

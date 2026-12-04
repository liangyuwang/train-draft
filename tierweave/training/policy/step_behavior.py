"""Phase-owned declarations for runtime controls and optimizer-update policy.

Schema and structural choices belong to a phase. Resolved values belong to one
execution and never enter the graph-template cache. No callback or tensor is
accepted as control metadata.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ...core.step_context import Scalar, StepContext, freeze_step_values, scalar_signature


_RESERVED = frozenset(("step_index", "phase", "update_parameters"))


@dataclass(frozen=True)
class StepField:
    """One runtime scalar's exact type, default, and optional finite choices."""

    dtype: str = field(compare=False)
    default: Scalar = field(compare=False)
    choices: tuple[Scalar, ...] | None = field(default=None, compare=False)
    signature: tuple[Any, ...] = field(init=False, repr=False)
    _choice_signatures: frozenset[Any] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if type(self.dtype) is not str or self.dtype not in ("none", "bool", "int", "float", "str"):
            raise ValueError("StepField dtype must be none, bool, int, float or str")
        allowed = None
        if self.choices is not None:
            choices = tuple(self.choices)
            if not choices:
                raise ValueError("StepField choices cannot be empty")
            for value in choices:
                if scalar_signature(value)[0] != self.dtype:
                    raise TypeError("StepField choices must match its exact dtype")
            allowed = frozenset(scalar_signature(value) for value in choices)
            if len(allowed) != len(choices):
                raise ValueError("StepField choices must be unique")
            object.__setattr__(self, "choices", choices)
        object.__setattr__(self, "_choice_signatures", allowed)
        self.validate(self.default)
        object.__setattr__(self, "signature", (
            self.dtype, scalar_signature(self.default), None if self.choices is None else
            tuple(scalar_signature(value) for value in self.choices),
        ))

    def validate(self, value: Scalar) -> None:
        if scalar_signature(value)[0] != self.dtype:
            raise TypeError(f"Step control requires exact dtype {self.dtype}")
        if self._choice_signatures is not None and scalar_signature(value) not in self._choice_signatures:
            raise ValueError("Step control is outside its declared choices")


@dataclass(frozen=True)
class StepBehavior:
    """Fixed phase choices plus fields whose values may vary each step.

    update_parameters=False is a real no-update policy, preserving optimizer
    state, weight decay and update counters while advancing the training epoch.
    It is structural: select another registered phase to change this policy.
    All controls and the schema are agreed across distributed ranks.
    """

    runtime: Mapping[str, StepField] = field(default_factory=dict, compare=False)
    structural: Mapping[str, Scalar] = field(default_factory=dict, compare=False)
    update_parameters: bool = field(default=True, compare=False)
    signature: tuple[Any, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if type(self.update_parameters) is not bool:
            raise TypeError("update_parameters must be an explicit bool")
        if not isinstance(self.runtime, Mapping):
            raise TypeError("Runtime step fields must be a mapping")
        runtime = dict(self.runtime)
        freeze_step_values({name: None for name in runtime})
        if any(type(item) is not StepField for item in runtime.values()):
            raise TypeError("Runtime controls must declare StepField values")
        structural = freeze_step_values(self.structural)
        if runtime.keys() & structural.keys():
            raise ValueError("A step control cannot be both runtime and structural")
        if (runtime.keys() | structural.keys()) & _RESERVED:
            raise ValueError("Step controls cannot shadow step_index, phase or update_parameters")
        object.__setattr__(self, "runtime", MappingProxyType(runtime))
        object.__setattr__(self, "structural", structural)
        object.__setattr__(self, "signature", (
            "tierweave.step-behavior.v1", self.update_parameters,
            tuple((name, item.signature) for name, item in sorted(runtime.items())),
            tuple((name, *scalar_signature(value)) for name, value in sorted(structural.items())),
        ))

    def resolve(self, controls: Mapping[str, Scalar] | None = None, *,
                step_index: int, phase: str) -> StepContext:
        supplied = freeze_step_values({} if controls is None else controls)
        unknown = supplied.keys() - self.runtime.keys() - self.structural.keys()
        if unknown:
            raise ValueError(f"Undeclared step controls: {sorted(unknown)}")
        values = dict(self.structural)
        for name, item in self.runtime.items():
            value = supplied.get(name, item.default)
            try:
                item.validate(value)
            except (ValueError, TypeError) as error:
                raise type(error)(f"Step control {name!r}: {error}") from error
            values[name] = value
        for name in self.structural.keys() & supplied.keys():
            if scalar_signature(supplied[name]) != scalar_signature(self.structural[name]):
                raise ValueError(f"Structural control {name!r} is fixed by the phase; select another registered phase")
        return StepContext(step_index, phase, values)

    def __reduce__(self) -> Any:
        return type(self), (dict(self.runtime), dict(self.structural), self.update_parameters)


__all__ = ("StepField", "StepBehavior")

"""Immutable configuration metadata and structured validation results."""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from enum import Enum
import json
import math
import re
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence


class _Missing(Enum):
    VALUE = "missing"


MISSING = _Missing.VALUE
EFFECT_DOMAINS = ("update_semantics", "numerics", "reproducibility", "memory", "performance")
EFFECT_IMPACTS = ("unchanged", "changes", "conditional", "unknown")
_TYPES = {int: "integer", float: "number", bool: "boolean", str: "string"}
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*\Z")


def _text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a nonempty string")
    return value


def _name(value: str, field_name: str) -> str:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError(f"{field_name} must start with a letter and contain letters, digits, dots, underscores or hyphens")
    return value


def _texts(values: Sequence[str], field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a sequence of strings")
    return tuple(_text(value, field_name) for value in values)


def _schema_version(value: int) -> int:
    if type(value) is not int or value < 1:
        raise ValueError("schema_version must be a positive integer")
    return value


def _json(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False)


@dataclass(frozen=True)
class ValidationIssue:
    option: str | None
    code: str
    message: str
    severity: str = "error"
    constraint: str | None = None

    def __post_init__(self) -> None:
        # Unknown candidate keys may themselves be empty or whitespace. They
        # still need a structured issue rather than failing issue construction.
        if self.option is not None and not isinstance(self.option, str):
            raise TypeError("Issue option must be a string or None")
        _name(self.code, "issue code")
        _text(self.message, "issue message")
        if self.severity not in {"error", "warning"}:
            raise ValueError("Issue severity must be error or warning")
        if self.constraint is not None:
            _name(self.constraint, "constraint identifier")

    def to_dict(self) -> dict[str, Any]:
        return {"option": self.option, "code": self.code, "message": self.message,
                "severity": self.severity, "constraint": self.constraint}


@dataclass(frozen=True)
class EffectSpec:
    """An option's documented effect, including its applicability conditions.

    These are declarations, not measurements or a promise of faster execution.
    Missing domains are represented explicitly as unknown in OptionSpec.
    """

    domain: str
    impact: str
    description: str
    conditions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.domain not in EFFECT_DOMAINS:
            raise ValueError(f"Unknown effect domain: {self.domain!r}")
        if self.impact not in EFFECT_IMPACTS:
            raise ValueError(f"Unknown effect impact: {self.impact!r}")
        _text(self.description, "effect description")
        object.__setattr__(self, "conditions", _texts(self.conditions, "effect conditions"))

    def to_dict(self) -> dict[str, Any]:
        return {"domain": self.domain, "impact": self.impact, "description": self.description,
                "conditions": list(self.conditions)}


class _ValueProblem(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _scalar(value: Any, value_type: type, nullable: bool) -> Any:
    if value is None:
        if nullable:
            return None
        raise _ValueProblem("null", "Null is not allowed")
    if value_type is float and type(value) in (int, float):
        try:
            value = float(value)
        except OverflowError as error:
            raise _ValueProblem("non_finite", "Numeric values must be finite") from error
    elif type(value) is not value_type:
        raise _ValueProblem("type", f"Expected {_TYPES[value_type]}; values are not implicitly coerced")
    if type(value) is float and not math.isfinite(value):
        raise _ValueProblem("non_finite", "Numeric values must be finite")
    return value


@dataclass(frozen=True)
class OptionSpec:
    """One scalar option, its validation rules and documented effects.

    An omitted default makes the option required. Float options accept finite
    Python int/float values and normalize them to float; booleans never count as
    integers. Choices apply to null as well when nullable is true.
    """

    name: str
    value_type: type
    default: Any = MISSING
    _: KW_ONLY
    description: str
    unit: str | None = None
    minimum: int | float | None = None
    maximum: int | float | None = None
    minimum_inclusive: bool = True
    maximum_inclusive: bool = True
    choices: tuple[Any, ...] | None = None
    nullable: bool = False
    scope: str = "global"
    change_timing: str = "rebuild"
    effects: tuple[EffectSpec, ...] = ()

    def __post_init__(self) -> None:
        _name(self.name, "option name")
        if self.value_type not in _TYPES:
            raise TypeError("Option value_type must be int, float, bool or str")
        _text(self.description, "option description")
        _text(self.scope, "option scope")
        _text(self.change_timing, "option change timing")
        if self.unit is not None:
            _text(self.unit, "option unit")
        if any(type(value) is not bool for value in (self.nullable, self.minimum_inclusive, self.maximum_inclusive)):
            raise TypeError("Nullable and bound inclusivity must be booleans")
        for bound in (self.minimum, self.maximum):
            if bound is not None:
                if self.value_type not in (int, float) or type(bound) not in (int, float):
                    raise TypeError("Range bounds require a numeric option and numeric bounds")
                if type(bound) is float and not math.isfinite(bound):
                    raise ValueError("Range bounds must be finite")
        if self.minimum is not None and self.maximum is not None:
            if self.minimum > self.maximum or (
                self.minimum == self.maximum and not (self.minimum_inclusive and self.maximum_inclusive)
            ):
                raise ValueError("Option range is empty")
        if self.choices is not None:
            if isinstance(self.choices, (str, bytes)):
                raise TypeError("Option choices must be a sequence")
            try:
                choices = tuple(self._value(value, check_choices=False) for value in self.choices)
            except _ValueProblem as error:
                raise ValueError(f"Invalid choice for {self.name}: {error}") from error
            if not choices or len(set(choices)) != len(choices):
                raise ValueError("Option choices must be nonempty and unique")
            object.__setattr__(self, "choices", choices)
        if self.default is not MISSING:
            try:
                object.__setattr__(self, "default", self._value(self.default))
            except _ValueProblem as error:
                raise ValueError(f"Invalid default for {self.name}: {error}") from error
        supplied: dict[str, EffectSpec] = {}
        for effect in self.effects:
            if not isinstance(effect, EffectSpec):
                raise TypeError("Option effects must be EffectSpec values")
            if effect.domain in supplied:
                raise ValueError(f"Duplicate effect domain: {effect.domain}")
            supplied[effect.domain] = effect
        object.__setattr__(self, "effects", tuple(
            supplied.get(domain, EffectSpec(domain, "unknown", "This effect has not been characterized."))
            for domain in EFFECT_DOMAINS
        ))

    @property
    def required(self) -> bool:
        return self.default is MISSING

    def _value(self, value: Any, *, check_choices: bool = True) -> Any:
        value = _scalar(value, self.value_type, self.nullable)
        if value is not None:
            if self.minimum is not None and (
                value < self.minimum or (value == self.minimum and not self.minimum_inclusive)
            ):
                relation = ">=" if self.minimum_inclusive else ">"
                raise _ValueProblem("range", f"Value must be {relation} {self.minimum}")
            if self.maximum is not None and (
                value > self.maximum or (value == self.maximum and not self.maximum_inclusive)
            ):
                relation = "<=" if self.maximum_inclusive else "<"
                raise _ValueProblem("range", f"Value must be {relation} {self.maximum}")
        if check_choices and self.choices is not None and value not in self.choices:
            raise _ValueProblem("choice", "Value is not one of the declared choices")
        return value

    def to_dict(self) -> dict[str, Any]:
        result = {
            "name": self.name, "type": _TYPES[self.value_type], "required": self.required,
            "nullable": self.nullable, "description": self.description, "unit": self.unit,
            "range": {"minimum": self.minimum, "maximum": self.maximum,
                      "minimum_inclusive": self.minimum_inclusive,
                      "maximum_inclusive": self.maximum_inclusive},
            "choices": list(self.choices) if self.choices is not None else None,
            "scope": self.scope, "change_timing": self.change_timing,
            "effects": [effect.to_dict() for effect in self.effects],
        }
        if not self.required:
            result["default"] = self.default
        return result


@dataclass(frozen=True)
class ConstraintSpec:
    """Cross-field check invoked only when all declared dependencies resolved.

    The callable receives a read-only mapping of those dependencies and returns
    zero or more issues. It must be deterministic and side-effect free. Its code
    is supplied by the application, never loaded or evaluated from config data.
    """

    identifier: str
    dependencies: tuple[str, ...]
    description: str
    check: Callable[[Mapping[str, Any]], Sequence[ValidationIssue]] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        _name(self.identifier, "constraint identifier")
        _text(self.description, "constraint description")
        dependencies = _texts(self.dependencies, "constraint dependencies")
        for name in dependencies:
            _name(name, "constraint dependency")
        if len(set(dependencies)) != len(dependencies):
            raise ValueError("Constraint dependencies must be unique")
        if not callable(self.check):
            raise TypeError("Constraint check must be callable")
        object.__setattr__(self, "dependencies", dependencies)

    def to_dict(self) -> dict[str, Any]:
        return {"identifier": self.identifier, "dependencies": list(self.dependencies),
                "description": self.description}


@dataclass(frozen=True)
class ValidationResult:
    resolved: Mapping[str, Any]
    origins: Mapping[str, str]
    issues: tuple[ValidationIssue, ...] = ()
    schema_version: int = 1
    registry_name: str = "configuration"

    def __post_init__(self) -> None:
        _schema_version(self.schema_version)
        _text(self.registry_name, "registry name")
        resolved = dict(self.resolved)
        origins = dict(self.origins)
        if set(resolved) != set(origins) or any(value not in {"explicit", "default"} for value in origins.values()):
            raise ValueError("Every resolved value needs an explicit or default origin")
        for name, value in resolved.items():
            _name(name, "resolved option name")
            if value is not None and type(value) not in _TYPES:
                raise TypeError("Resolved values must be JSON scalar values")
            if type(value) is float and not math.isfinite(value):
                raise ValueError("Resolved numeric values must be finite")
        issues = tuple(self.issues)
        if any(not isinstance(issue, ValidationIssue) for issue in issues):
            raise TypeError("Validation issues must be ValidationIssue values")
        object.__setattr__(self, "resolved", MappingProxyType(resolved))
        object.__setattr__(self, "origins", MappingProxyType(origins))
        object.__setattr__(self, "issues", issues)

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "registry": self.registry_name,
                "valid": self.valid, "resolved": dict(self.resolved), "origins": dict(self.origins),
                "issues": [issue.to_dict() for issue in self.issues]}

    def to_json(self) -> str:
        return _json(self.to_dict())


__all__ = ["MISSING", "EFFECT_DOMAINS", "EFFECT_IMPACTS", "ValidationIssue", "EffectSpec",
           "OptionSpec", "ConstraintSpec", "ValidationResult"]

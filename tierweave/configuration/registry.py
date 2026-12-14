"""Explicit option registration, parsing and candidate validation."""
from __future__ import annotations

from dataclasses import replace
import json
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .models import (
    ConstraintSpec, OptionSpec, ValidationIssue, ValidationResult,
    _ValueProblem, _json, _schema_version, _text,
)


class ConfigRegistry:
    """Application-owned option registry; freeze before publishing it.

    Validation never executes a model, probes hardware or imports a runtime.
    Invalid candidates return structured issues. Invalid option/constraint
    declarations are programming errors and raise during registration.
    """

    def __init__(self, options: Sequence[OptionSpec] = (), constraints: Sequence[ConstraintSpec] = (),
                 *, name: str = "configuration", schema_version: int = 1) -> None:
        self._name = _text(name, "registry name")
        self._schema_version = _schema_version(schema_version)
        self._options: dict[str, OptionSpec] = {}
        self._constraints: dict[str, ConstraintSpec] = {}
        self._frozen = False
        for option in options:
            self.register(option)
        for constraint in constraints:
            self.register_constraint(constraint)

    @property
    def name(self) -> str:
        return self._name

    @property
    def schema_version(self) -> int:
        return self._schema_version

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def options(self) -> Mapping[str, OptionSpec]:
        return MappingProxyType(dict(self._options))

    @property
    def constraints(self) -> tuple[ConstraintSpec, ...]:
        return tuple(self._constraints[name] for name in sorted(self._constraints))

    def get(self, name: str) -> OptionSpec:
        return self._options[name]

    def register(self, option: OptionSpec) -> "ConfigRegistry":
        if self._frozen:
            raise RuntimeError("Cannot modify a frozen configuration registry")
        if not isinstance(option, OptionSpec):
            raise TypeError("Registered options must be OptionSpec values")
        if option.name in self._options:
            raise ValueError(f"Duplicate option: {option.name}")
        self._options[option.name] = option
        return self

    def register_constraint(self, constraint: ConstraintSpec) -> "ConfigRegistry":
        if self._frozen:
            raise RuntimeError("Cannot modify a frozen configuration registry")
        if not isinstance(constraint, ConstraintSpec):
            raise TypeError("Registered constraints must be ConstraintSpec values")
        if constraint.identifier in self._constraints:
            raise ValueError(f"Duplicate constraint: {constraint.identifier}")
        unknown = set(constraint.dependencies) - self._options.keys()
        if unknown:
            raise ValueError(f"Unknown constraint dependencies: {sorted(unknown)}")
        self._constraints[constraint.identifier] = constraint
        return self

    def freeze(self) -> "ConfigRegistry":
        self._frozen = True
        return self

    def _result(self, resolved: Mapping[str, Any], origins: Mapping[str, str],
                issues: Sequence[ValidationIssue]) -> ValidationResult:
        return ValidationResult(resolved, origins, tuple(issues), self.schema_version, self.name)

    def validate(self, candidate: Mapping[str, Any]) -> ValidationResult:
        issues: list[ValidationIssue] = []
        if not isinstance(candidate, Mapping):
            issues.append(ValidationIssue(None, "candidate_type", "Candidate must be an option mapping"))
            supplied: dict[Any, Any] = {}
        else:
            supplied = dict(candidate)
        for name in supplied:
            if not isinstance(name, str):
                issues.append(ValidationIssue(None, "invalid_key", "Configuration keys must be strings"))
            elif name not in self._options:
                issues.append(ValidationIssue(name or None, "unknown_option", "Option is not registered"))
        resolved: dict[str, Any] = {}
        origins: dict[str, str] = {}
        for name, option in sorted(self._options.items()):
            if name not in supplied and option.required:
                issues.append(ValidationIssue(name, "required", "Required option was not supplied"))
                continue
            value = supplied[name] if name in supplied else option.default
            try:
                resolved[name] = option._value(value)
                origins[name] = "explicit" if name in supplied else "default"
            except _ValueProblem as error:
                issues.append(ValidationIssue(name, error.code, str(error)))
        for constraint in self.constraints:
            if any(name not in resolved for name in constraint.dependencies):
                continue
            values = MappingProxyType({name: resolved[name] for name in constraint.dependencies})
            try:
                checked = constraint.check(values)
            except Exception as error:
                issues.append(ValidationIssue(None, "constraint_error",
                    f"Constraint could not validate the candidate: {error}", constraint=constraint.identifier))
                continue
            if not isinstance(checked, Sequence) or isinstance(checked, (str, bytes)):
                raise TypeError(f"Constraint {constraint.identifier} must return a sequence of ValidationIssue")
            for issue in checked:
                if not isinstance(issue, ValidationIssue):
                    raise TypeError(f"Constraint {constraint.identifier} returned a non-issue value")
                if issue.option is not None and issue.option not in constraint.dependencies:
                    raise ValueError(f"Constraint {constraint.identifier} reported an undeclared dependency")
                if issue.constraint is not None and issue.constraint != constraint.identifier:
                    raise ValueError(f"Constraint {constraint.identifier} reported another constraint's identity")
                issues.append(replace(issue, constraint=constraint.identifier))
        return self._result(resolved, origins, issues)

    def parse_args(self, argv: Sequence[str]) -> ValidationResult:
        """Parse registry-generated ``--name value`` or ``--name=value`` options.

        Names are used literally, including dots and underscores. Boolean
        options accept true/false; a bare boolean flag means true. Nullable
        options accept null. No abbreviations, duplicate assignments, positionals
        or implicit environment/config-file values are accepted. A string value
        starting with ``--`` must use the equals form.
        """
        if isinstance(argv, (str, bytes)) or not isinstance(argv, Sequence) or any(not isinstance(item, str) for item in argv):
            return self._result({}, {}, (ValidationIssue(None, "arguments_type", "Arguments must be a sequence of strings"),))
        values: dict[str, Any] = {}
        issues: list[ValidationIssue] = []
        seen: set[str] = set()
        index = 0
        while index < len(argv):
            token = argv[index]
            index += 1
            if not token.startswith("--") or token == "--":
                issues.append(ValidationIssue(None, "unexpected_argument", "Expected a registered --name option"))
                continue
            name, separator, raw = token[2:].partition("=")
            option = self._options.get(name)
            if option is None:
                issues.append(ValidationIssue(name or None, "unknown_option", "Option is not registered"))
                if not separator and index < len(argv) and not argv[index].startswith("--"):
                    index += 1
                continue
            duplicate = name in seen
            seen.add(name)
            if duplicate:
                issues.append(ValidationIssue(name, "duplicate_option", "Option was assigned more than once"))
            if not separator:
                if index < len(argv) and not argv[index].startswith("--"):
                    raw = argv[index]
                    index += 1
                elif option.value_type is bool:
                    raw = "true"
                else:
                    issues.append(ValidationIssue(name, "missing_value", "Option requires a value"))
                    # An explicitly invalid value must not silently fall back
                    # to its default in the result's resolved mapping.
                    values[name] = object()
                    continue
            if duplicate:
                continue
            value: Any = raw
            if raw == "null" and option.nullable:
                value = None
            elif option.value_type is bool and raw in {"true", "false"}:
                value = raw == "true"
            elif option.value_type in (int, float):
                try:
                    value = option.value_type(raw)
                except (ValueError, OverflowError):
                    pass  # The shared strict validator reports the type issue.
            values[name] = value
        result = self.validate(values)
        return self._result(result.resolved, result.origins, (*issues, *result.issues))

    def parse_json(self, source: str) -> ValidationResult:
        """Parse JSON data only, rejecting duplicate object keys and invalid JSON."""
        if not isinstance(source, str):
            return self._result({}, {}, (ValidationIssue(None, "json_type", "JSON source must be a string"),))

        def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
            result = {}
            for name, value in items:
                if name in result:
                    raise ValueError(f"Duplicate JSON option: {name}")
                result[name] = value
            return result

        def reject_constant(value: str) -> Any:
            raise ValueError(f"Nonstandard JSON numeric literal: {value}")

        try:
            candidate = json.loads(source, object_pairs_hook=pairs, parse_constant=reject_constant)
        except (ValueError, RecursionError) as error:
            return self._result({}, {}, (ValidationIssue(None, "invalid_json", str(error)),))
        return self.validate(candidate)

    def describe(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "name": self.name, "frozen": self.frozen,
                "options": [option.to_dict() for _, option in sorted(self._options.items())],
                "constraints": [constraint.to_dict() for constraint in self.constraints]}

    def describe_changes(self, reference: Mapping[str, Any] | str,
                         candidate: Mapping[str, Any] | str) -> dict[str, Any]:
        """Compare registered scalar values after defaults and validation.

        Inputs can be mappings or JSON objects. Keep issues and value origins on
        both sides. A null change list means validation failed. Declarations do
        not resolve inherited block settings or prove equivalent execution.
        """
        left, right = (self.parse_json(value) if isinstance(value, str) else self.validate(value)
                       for value in (reference, candidate))
        changes = None
        if left.valid and right.valid:
            changes = [
                {"name": name, "reference": left.resolved[name], "candidate": right.resolved[name],
                 "scope": option.scope, "change_timing": option.change_timing,
                 "effects": [effect.to_dict() for effect in option.effects]}
                for name, option in sorted(self._options.items())
                if left.resolved[name] != right.resolved[name]
            ]
        return {"reference": left.to_dict(), "candidate": right.to_dict(), "changes": changes}

    def to_json(self) -> str:
        return _json(self.describe())


__all__ = ["ConfigRegistry"]

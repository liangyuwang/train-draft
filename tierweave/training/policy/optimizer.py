"""Resolve optimizer recipes once on logical names, before placement or packing."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType

from ..optimizers.config import OptimizerConfig
from ..optimizers.registry import get_optimizer
from ..optimizers.units import OptimizerUnitLayout


def _path(name: str, *, pattern: bool = False) -> tuple[str, ...]:
    parts = tuple(name.split(".")) if isinstance(name, str) else ()
    if not parts or any(not part or part.strip() != part for part in parts):
        raise ValueError(f"Expected a nonempty dotted optimizer path, got {name!r}")
    if any("*" in part and not (pattern and part == "*") for part in parts):
        raise ValueError(f"Only a whole pattern component may be '*', got {name!r}")
    return parts


@dataclass(frozen=True)
class LogicalParameter:
    """One global tensor. Aliases are the other paths to this same parameter."""

    name: str
    shape: tuple[int, ...]
    aliases: tuple[str, ...] = ()
    role: str | None = None

    def __post_init__(self) -> None:
        for field in ("shape", "aliases"):
            value = getattr(self, field)
            if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
                raise TypeError(f"Logical parameter {field} must be a sequence")
            object.__setattr__(self, field, tuple(value))
        if any(type(n) is not int or n < 1 for n in self.shape):
            raise ValueError("Logical parameter shape requires positive integer dimensions")
        if self.role is not None and (not isinstance(self.role, str) or not self.role or self.role.strip() != self.role):
            raise ValueError("Logical parameter role must be nonempty trimmed text")
        names = (self.name, *self.aliases)
        for name in names:
            _path(name)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate logical parameter name or alias for {self.name!r}")


@dataclass(frozen=True)
class OptimizerChoice:
    optimizer: OptimizerConfig
    unit_layout: OptimizerUnitLayout | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("OptimizerChoice requires an OptimizerConfig")
        if self.unit_layout is not None and not isinstance(self.unit_layout, OptimizerUnitLayout):
            raise TypeError("OptimizerChoice unit_layout must be an OptimizerUnitLayout")


_Rule = OptimizerChoice | Callable[[LogicalParameter], OptimizerChoice]


@dataclass(frozen=True)
class OptimizerAssignment:
    parameter: LogicalParameter
    optimizer: OptimizerConfig
    unit_layout: OptimizerUnitLayout | None
    winner: str | None
    shadowed: tuple[str, ...]


@dataclass(frozen=True)
class ResolvedOptimizerPolicy:
    assignments: Mapping[str, OptimizerAssignment]
    unmatched: tuple[str, ...]

    def to_dict(self) -> dict:
        """Return detached inspection data, including static control bindings."""
        assignments = {}
        for name, item in sorted(self.assignments.items()):
            optimizer = asdict(item.optimizer)
            if "bindings" in optimizer:
                optimizer["bindings"] = dict(optimizer["bindings"])
            assignments[name] = {
                "shape": list(item.parameter.shape), "aliases": list(item.parameter.aliases),
                "role": item.parameter.role, "optimizer": optimizer,
                "unit_layout": None if item.unit_layout is None else asdict(item.unit_layout),
                "winner": item.winner, "shadowed": list(item.shadowed),
            }
        return {"assignments": assignments, "unmatched": list(self.unmatched)}


def _check_rule(rule: _Rule) -> None:
    if not isinstance(rule, OptimizerChoice) and not callable(rule):
        raise TypeError("Optimizer rules and default must be OptimizerChoice values or callables")


def _choose(rule: _Rule, parameter: LogicalParameter) -> OptimizerChoice:
    choice = rule(parameter) if callable(rule) else rule
    if not isinstance(choice, OptimizerChoice):
        raise TypeError(f"Optimizer rule for {parameter.name!r} must return an OptimizerChoice")
    return choice


def _matches(names, priority, patterns):
    """Keep each path's winner for conflict checks, and all hits for inspection."""
    matches, winners = set(), set()
    for name in names:
        hits = [name] if name in priority else []
        parts = name.split(".")
        for key, pattern in patterns:
            if len(parts) == len(pattern) and all(p == "*" or p == n for p, n in zip(pattern, parts)):
                hits.append(key)
        if hits:
            winners.add(hits[0])
            matches.update(hits)
    return sorted(matches, key=priority.__getitem__), winners


def resolve_optimizer_policy(
    parameters: Iterable[LogicalParameter], rules: Mapping[str, _Rule], *, default: _Rule | None = None,
) -> ResolvedOptimizerPolicy:
    """Resolve each path by exact name, first matching pattern, then explicit default.

    Explicit winners for different paths of one parameter must agree. The
    default applies only when no path matched. Unmatched rules are relative
    to the supplied inventory, which may be empty on an individual rank.
    """
    if not isinstance(rules, Mapping):
        raise TypeError("Optimizer rules must be an ordered mapping")
    priority, patterns = {}, []
    if default is not None:
        _check_rule(default)
    for index, (key, rule) in enumerate(rules.items()):
        _check_rule(rule)
        parts = _path(key, pattern=True)
        priority[key] = ("*" in parts, index)
        if "*" in parts:
            patterns.append((key, parts))

    assignments, seen, matched = {}, set(), set()
    for parameter in parameters:
        if not isinstance(parameter, LogicalParameter):
            raise TypeError("Optimizer policy requires LogicalParameter records")
        paths = (parameter.name, *parameter.aliases)
        if seen.intersection(paths):
            raise ValueError(f"Duplicate logical parameter name or alias for {parameter.name!r}")
        seen.update(paths)

        matches, winners = _matches(paths, priority, patterns)
        winner = matches[0] if matches else None
        if winner is None:
            if default is None:
                raise ValueError(f"No optimizer rule or default covers {parameter.name!r}")
            choice = _choose(default, parameter)
        else:
            choice = _choose(rules[winner], parameter)
            for key in matches[1:]:
                if key in winners and _choose(rules[key], parameter) != choice:
                    raise ValueError(f"Conflicting optimizer rules {winner!r} and {key!r} "
                                     f"for tied aliases of {parameter.name!r}")

        optimizer = get_optimizer(choice.optimizer)
        shape, layout = parameter.shape, choice.unit_layout
        try:
            if layout is not None:
                if not optimizer.supports_independent_matrix_batches:
                    raise ValueError("Optimizer does not support independent matrix batches")
                shape = layout.batch_shape(shape)
            optimizer.plan(shape, choice.optimizer)
        except ValueError as error:
            source = "default" if winner is None else f"rule {winner!r}"
            raise ValueError(f"Invalid optimizer {source} for {parameter.name!r} ({error})") from error
        assignments[parameter.name] = OptimizerAssignment(
            parameter, choice.optimizer, layout, winner, tuple(matches[1:]))
        matched.update(matches)
    return ResolvedOptimizerPolicy(MappingProxyType(assignments), tuple(key for key in rules if key not in matched))


__all__ = ["LogicalParameter", "OptimizerChoice", "resolve_optimizer_policy"]

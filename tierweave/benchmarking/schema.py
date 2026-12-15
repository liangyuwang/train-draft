"""Data-only experiment declarations and explicit overrides of a named experiment."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping

Scalar = str | int | bool


@dataclass(frozen=True)
class BenchmarkDefinition:
    """One named operation comparison or one axis including its baseline."""

    name: str
    workload: str
    parameters: Mapping[str, Scalar]
    baseline: Scalar
    # None selects all registered implementations of the declared operation.
    candidates: tuple[Scalar, ...] | None
    fixed: Mapping[str, Scalar]
    variable: str | None


def _object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate benchmark field {key!r}")
        result[key] = value
    return result


def read_manifest(path: str | Path) -> dict:
    """Read a single data-only snapshot for validation and subsequent execution."""
    document = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_object)
    if type(document) is not dict:
        raise ValueError("Expected a benchmark manifest object")
    return document


def _fields(record, expected, label):
    if type(record) is not dict or set(record) != set(expected):
        raise ValueError(f"{label} must contain exactly {sorted(expected)}")


def _identifier(value):
    if type(value) is not str or not re.fullmatch(r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*", value):
        raise ValueError(f"Expected a benchmark identifier, got {value!r}")
    return value


def _settings(record):
    if type(record) is not dict:
        raise ValueError("Expected a settings object")
    for key, value in record.items():
        _identifier(key)
        if type(value) not in (str, int, bool):
            raise ValueError(f"Expected a string, integer or boolean for {key}")
    return MappingProxyType(dict(record))


def _definition(item):
    common = {"name", "workload", "parameters", "baseline"}
    sweep = type(item) is dict and "variable" in item
    expected = common | ({"variable"} if sweep else {"candidates"})
    if sweep and "fixed" in item:
        expected.add("fixed")
    _fields(item, expected, "Experiment")
    name, workload = _identifier(item["name"]), _identifier(item["workload"])
    parameters = _settings(item["parameters"])
    fixed = _settings(item.get("fixed", {}))
    key = None
    if sweep:
        axis = item["variable"]
        if type(axis) is not dict or len(axis) != 1:
            raise ValueError(f"{name} must vary exactly one setting")
        key, values = next(iter(axis.items()))
        _identifier(key)
        if key in fixed:
            raise ValueError(f"{key} cannot be both fixed and variable")
        _fields(item["baseline"], {key}, "Baseline")
        base = _settings(item["baseline"])[key]
        if (type(values) is not list or len(values) < 2
                or any(type(v) is not type(base) for v in values)
                or len(set(values)) != len(values) or base not in values):
            raise ValueError(f"{key} needs distinct values of the baseline type including its baseline")
        candidates = tuple(v for v in values if v != base)
    else:
        base = _identifier(item["baseline"])
        values = item["candidates"]
        if values == "registered":
            candidates = None
        elif type(values) is list and values:
            candidates = tuple(_identifier(v) for v in values)
            if len(set(candidates)) != len(candidates) or base in candidates:
                raise ValueError(f"{name} must list distinct candidates excluding the baseline")
        else:
            raise ValueError(f"{name} needs registered or a nonempty list of candidates")
    return BenchmarkDefinition(name, workload, parameters, base, candidates, fixed, key)


def _override(items, name, overrides, optional_parameters):
    if type(name) is not str or not name:
        raise ValueError("Overrides require a single experiment name")
    patch = json.loads(overrides, object_pairs_hook=_object) if isinstance(overrides, str) else overrides
    if not isinstance(patch, Mapping) or not patch:
        raise ValueError("Expected a nonempty experiment override object")
    target = next((item for item in items if item["name"] == name), None)
    if target is None:
        raise ValueError(f"Unknown benchmark {name!r}")
    for key, value in patch.items():
        if key not in target or key in ("name", "workload"):
            raise ValueError(f"Cannot override field {key!r}")
        original = target[key]
        if isinstance(original, dict):
            types = {k: type(v) for k, v in original.items()}
            if key == "parameters" and optional_parameters:
                for field, kind in optional_parameters.get(target["workload"], {}).items():
                    types.setdefault(field, kind)
            if not isinstance(value, Mapping) or not value or set(value) - types.keys():
                raise ValueError(f"Expected existing settings in {key!r}")
            if any(type(v) is not types[k] for k, v in value.items()):
                raise ValueError(f"Overrides must preserve the types in {key!r}")
            target[key] = {**original, **value}
        else:
            target[key] = value


def parse_manifest(
    text: str | dict, *, name: str | None = None, overrides=None,
    optional_parameters: Mapping[str, Mapping[str, type]] | None = None,
) -> tuple[BenchmarkDefinition, ...]:
    """Validate JSON text or an in-memory document without changing the caller's declarations."""
    data = text if isinstance(text, dict) else json.loads(text, object_pairs_hook=_object)
    _fields(data, {"schema_version", "benchmarks"}, "Manifest")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Expected benchmark schema_version 1")
    if type(data["benchmarks"]) is not list or not data["benchmarks"]:
        raise ValueError("benchmarks must be a nonempty list")
    definitions = tuple(_definition(item) for item in data["benchmarks"])
    if len({item.name for item in definitions}) != len(definitions):
        raise ValueError("Duplicate benchmark name")
    if overrides is not None:
        items = [dict(item) for item in data["benchmarks"]]
        _override(items, name, overrides, optional_parameters)
        definitions = tuple(_definition(item) for item in items)
    return definitions

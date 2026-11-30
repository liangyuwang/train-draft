"""Declared implementation capabilities, conditions and validation evidence.

A capability describes code support. Neither the descriptor nor the catalog
probes hardware, imports a tensor runtime or claims execution availability.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from .models import _json, _name, _schema_version, _text, _texts


@dataclass(frozen=True)
class ValidationEvidence:
    kind: str
    status: str
    description: str
    reference: str | None = None

    def __post_init__(self) -> None:
        _name(self.kind, "evidence kind")
        if self.status not in {"not_run", "passed", "failed"}:
            raise ValueError("Evidence status must be not_run, passed or failed")
        _text(self.description, "evidence description")
        if self.reference is not None:
            _text(self.reference, "evidence reference")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "status": self.status, "description": self.description,
                "reference": self.reference}


@dataclass(frozen=True)
class CapabilitySpec:
    name: str
    status: str
    description: str
    conditions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    evidence: tuple[ValidationEvidence, ...] = ()

    def __post_init__(self) -> None:
        _name(self.name, "capability name")
        if self.status not in {"implemented", "unsupported"}:
            raise ValueError("Capability status must be implemented or unsupported")
        _text(self.description, "capability description")
        object.__setattr__(self, "conditions", _texts(self.conditions, "capability conditions"))
        object.__setattr__(self, "limitations", _texts(self.limitations, "capability limitations"))
        evidence = tuple(self.evidence)
        if any(not isinstance(item, ValidationEvidence) for item in evidence):
            raise TypeError("Capability evidence must contain ValidationEvidence values")
        object.__setattr__(self, "evidence", evidence)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "description": self.description,
                "conditions": list(self.conditions), "limitations": list(self.limitations),
                "evidence": [item.to_dict() for item in self.evidence]}


class CapabilityCatalog:
    def __init__(self, capabilities: Sequence[CapabilitySpec] = (), *, name: str = "capabilities",
                 schema_version: int = 1) -> None:
        self._name = _text(name, "catalog name")
        self._schema_version = _schema_version(schema_version)
        self._capabilities: dict[str, CapabilitySpec] = {}
        self._frozen = False
        for capability in capabilities:
            self.register(capability)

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
    def capabilities(self) -> Mapping[str, CapabilitySpec]:
        return MappingProxyType(dict(self._capabilities))

    def get(self, name: str) -> CapabilitySpec:
        return self._capabilities[name]

    def register(self, capability: CapabilitySpec) -> "CapabilityCatalog":
        if self._frozen:
            raise RuntimeError("Cannot modify a frozen capability catalog")
        if not isinstance(capability, CapabilitySpec):
            raise TypeError("Registered capabilities must be CapabilitySpec values")
        if capability.name in self._capabilities:
            raise ValueError(f"Duplicate capability: {capability.name}")
        self._capabilities[capability.name] = capability
        return self

    def freeze(self) -> "CapabilityCatalog":
        self._frozen = True
        return self

    def describe(self) -> dict[str, Any]:
        return {"schema_version": self.schema_version, "name": self.name, "frozen": self.frozen,
                "availability": "not_probed",
                "capabilities": [item.to_dict() for _, item in sorted(self._capabilities.items())]}

    def to_json(self) -> str:
        return _json(self.describe())


__all__ = ["ValidationEvidence", "CapabilitySpec", "CapabilityCatalog"]

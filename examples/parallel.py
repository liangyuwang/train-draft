"""Parallel dimensions and role sections shared by the runnable LLM examples."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ParallelConfig:
    """Degrees within one role. The role defines how EP and DP groups overlap."""

    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1
    sequence_parallel: bool = False
    virtual_chunks: int = 1

    def __post_init__(self):
        for name in ("dp", "tp", "pp", "cp", "ep", "virtual_chunks"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"parallel.{name} must be a positive integer")
        if type(self.sequence_parallel) is not bool:
            raise ValueError("parallel.sequence_parallel must be a boolean")
        if self.sequence_parallel and self.tp == 1:
            raise ValueError("parallel.sequence_parallel requires tp > 1")

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, dict):
            raise ValueError("parallel must be a JSON object")
        return cls(**values)


def load_role_sections(path: str | Path, standalone_role: str) -> dict[str, dict]:
    """Read all roles once, assigning a flat settings object to the invoking workflow."""
    roles = {"training", "inference", "grpo", "opd"}
    if standalone_role not in roles:
        raise ValueError(f"Unknown example role {standalone_role!r}")
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(settings, dict):
        raise ValueError("Example configuration must be a JSON object")
    if roles.isdisjoint(settings):
        return {standalone_role: settings}
    unknown = settings.keys() - roles
    if unknown:
        raise TypeError(f"Unknown top-level configuration fields: {sorted(unknown)}")
    if any(not isinstance(section, dict) for section in settings.values()):
        raise ValueError("Each example role must be a JSON object")
    return settings


def load_role_config(path: str | Path, role: str) -> dict:
    return load_role_sections(path, role).get(role, {})

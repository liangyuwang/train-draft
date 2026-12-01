"""Resolve block offload choices before bucket planning or tensor allocation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from ..core.layout import ParameterLayoutSpec
from ..runtime.weights import Residency
from .state import ParameterSpec


@dataclass(frozen=True)
class OffloadPolicy:
    """Independent compute-weight streaming and CPU gradient accumulation."""

    weight: bool = False
    grad: bool = False

    def __post_init__(self) -> None:
        if type(self.weight) is not bool or type(self.grad) is not bool:
            raise TypeError("Offload weight and grad choices must be booleans")

    @classmethod
    def from_mode(cls, mode: str) -> OffloadPolicy:
        if mode not in {"none", "weight", "grad", "both"}:
            raise ValueError("Offload mode must be none, weight, grad or both")
        return cls(weight=mode in {"weight", "both"}, grad=mode in {"grad", "both"})


def _policy(value: OffloadPolicy | str) -> OffloadPolicy:
    if isinstance(value, OffloadPolicy):
        return value
    if isinstance(value, str):
        return OffloadPolicy.from_mode(value)
    raise TypeError("Offload choices must be OffloadPolicy values or mode strings")


def resolve_block_offload(
    block_parameters: Mapping[str, Sequence[str]], policies: Mapping[str, OffloadPolicy | str],
    *, default: OffloadPolicy | str = OffloadPolicy(),
) -> dict[str, OffloadPolicy]:
    """Resolve every unique key, rejecting inconsistent shared-parameter uses.

    ``block_parameters`` must describe every use, including blocks relying on
    the default. Shared aliases must already use their one canonical key.
    No model tracing or mutation of an allocated store occurs here.
    """
    if not isinstance(block_parameters, Mapping) or not isinstance(policies, Mapping):
        raise TypeError("Block parameters and offload policies must be mappings")
    if set(policies) - block_parameters.keys():
        raise ValueError("Offload policies refer to unknown blocks")
    fallback = _policy(default)
    result: dict[str, OffloadPolicy] = {}
    first_block: dict[str, str] = {}
    for block, keys in block_parameters.items():
        if not isinstance(block, str) or not block:
            raise ValueError("Block ids must be nonempty strings")
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Sequence):
            raise TypeError("Block parameters must be ordered sequences of unique keys")
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError("Block parameters must contain unique nonempty keys")
        policy = _policy(policies[block]) if block in policies else fallback
        for key in keys:
            if key in result and result[key] != policy:
                raise ValueError(f"Shared parameter {key!r} has conflicting offload policies in "
                                 f"{first_block[key]!r} and {block!r}")
            result[key] = policy
            first_block.setdefault(key, block)
    return result


def apply_block_offload(
    parameters: Sequence[ParameterLayoutSpec], parameter_specs: Mapping[str, ParameterSpec],
    block_parameters: Mapping[str, Sequence[str]], policies: Mapping[str, OffloadPolicy | str],
    *, default: OffloadPolicy | str = OffloadPolicy(),
) -> tuple[tuple[ParameterLayoutSpec, ...], dict[str, ParameterSpec]]:
    """Apply the same init-time policy to layout and numerical-store metadata.

    Call before ``plan_bucket_layout`` and ``ParameterStore.from_plan``. Every
    described parameter must be used and have exactly one store specification;
    incomplete registries cannot silently hide a shared-parameter conflict.
    """
    if isinstance(parameters, (str, bytes)) or not isinstance(parameters, Sequence):
        raise TypeError("Parameters must be an ordered sequence of layout specifications")
    parameters = tuple(parameters)
    if not parameters or any(not isinstance(spec, ParameterLayoutSpec) for spec in parameters):
        raise ValueError("Provide nonempty ParameterLayoutSpec entries")
    if not isinstance(parameter_specs, Mapping):
        raise TypeError("Parameter specs must map unique keys to ParameterSpec values")
    keys = {spec.key for spec in parameters}
    if len(keys) != len(parameters) or set(parameter_specs) != keys:
        raise ValueError("Layout and store specifications must contain the same unique parameter keys")
    if any(not isinstance(spec, ParameterSpec) or spec.key != key for key, spec in parameter_specs.items()):
        raise ValueError("Store specifications must match their parameter keys")
    resolved = resolve_block_offload(block_parameters, policies, default=default)
    if set(resolved) != keys:
        raise ValueError("Block parameter uses must cover exactly the declared parameters")
    layouts, stores = [], {}
    for spec in parameters:
        policy = resolved[spec.key]
        residency = Residency.STREAMED if policy.weight else Residency.RESIDENT
        gradient_residency = "cpu" if policy.grad else "device"
        layouts.append(replace(spec, residency=residency.value, gradient_residency=gradient_residency))
        stores[spec.key] = replace(parameter_specs[spec.key], residency=residency,
                                  gradient_residency=gradient_residency)
    return tuple(layouts), stores


__all__ = ["OffloadPolicy", "resolve_block_offload", "apply_block_offload"]

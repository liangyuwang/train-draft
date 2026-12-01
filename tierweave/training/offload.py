"""Resolve block offload choices before bucket planning or tensor allocation."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from ..core.layout import ParameterLayoutSpec
from ..runtime.weights import Residency
from .options import offload_option_default, validate_offload_options
from .state import ParameterSpec


@dataclass(frozen=True, kw_only=True)
class OffloadPolicy:
    """Which parameter components use CPU storage or offload transfers.

    Master weights and optimizer state independently select owner CPU/device
    storage. Streamed compute weights require CPU master weights. ``grad``
    selects CPU FP32 accumulation; otherwise ``grad_storage_dtype`` selects
    device FP32 or BF16 storage. ``master_grad`` is a compatibility alias only.
    """

    master_weight: bool = offload_option_default("master_weight")
    master_grad: bool | None = offload_option_default("master_grad")
    weight: bool = offload_option_default("weight")
    grad: bool = offload_option_default("grad")
    optim_state: bool = offload_option_default("optim_state")
    # None records an omitted legacy precision selector. The effective public
    # value is still float32; the central block resolver must distinguish an
    # explicit float32 choice from inheritance when merging precision config.
    grad_storage_dtype: str | None = None

    def __post_init__(self) -> None:
        explicit = self.grad_storage_dtype is not None
        resolved = validate_offload_options({
            "master_weight": self.master_weight, "master_grad": self.master_grad,
            "weight": self.weight, "grad": self.grad, "optim_state": self.optim_state,
            "grad_storage_dtype": (self.grad_storage_dtype if explicit
                                   else offload_option_default("grad_storage_dtype")),
        })
        object.__setattr__(self, "master_grad", resolved["master_grad"])
        object.__setattr__(self, "grad_storage_dtype", resolved["grad_storage_dtype"])
        object.__setattr__(self, "_grad_storage_dtype_explicit", explicit)

    @property
    def has_explicit_gradient_dtype(self) -> bool:
        """Whether the deprecated precision selector was supplied explicitly."""
        return self._grad_storage_dtype_explicit

    @classmethod
    def from_components(cls, components: Sequence[str]) -> OffloadPolicy:
        """Parse a complete offload selection; absent components are not added."""
        if isinstance(components, (str, bytes)) or not isinstance(components, Sequence):
            raise TypeError("Offload choices must be a list of component names, not a mode string")
        if any(not isinstance(name, str) for name in components):
            raise TypeError("Offload component names must be strings")
        selected = set(components)
        if len(selected) != len(components):
            raise ValueError("Offload component names must be unique")
        unknown = selected - {"master_weight", "master_grad", "weight", "grad", "optim_state"}
        if unknown:
            raise ValueError(f"Unknown offload components: {sorted(unknown)}")
        return cls(master_weight="master_weight" in selected, master_grad=True if "master_grad" in selected else None,
                   weight="weight" in selected, grad="grad" in selected, optim_state="optim_state" in selected)


def _policy(value: OffloadPolicy | Sequence[str]) -> OffloadPolicy:
    if isinstance(value, OffloadPolicy):
        return value
    return OffloadPolicy.from_components(value)


def resolve_block_offload(
    block_parameters: Mapping[str, Sequence[str]], policies: Mapping[str, OffloadPolicy | Sequence[str]],
    *, default: OffloadPolicy | Sequence[str] = OffloadPolicy(),
) -> dict[str, OffloadPolicy]:
    """Resolve every unique key, rejecting inconsistent shared-parameter uses.

    ``block_parameters`` must describe every use, including blocks relying on
    the default. Shared aliases must already use their one canonical key.
    Each list is a complete selection; only blocks omitted from ``policies``
    inherit ``default`` (CPU master weights and optimizer state by default).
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
    block_parameters: Mapping[str, Sequence[str]], policies: Mapping[str, OffloadPolicy | Sequence[str]],
    *, default: OffloadPolicy | Sequence[str] = OffloadPolicy(),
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
        placements = {
            "gradient_residency": "cpu" if policy.grad else "device",
            "master_weight_residency": "cpu" if policy.master_weight else "device",
            "optimizer_state_residency": "cpu" if policy.optim_state else "device",
            "grad_storage_dtype": policy.grad_storage_dtype,
        }
        layouts.append(replace(spec, residency=residency.value, **placements))
        stores[spec.key] = replace(parameter_specs[spec.key], residency=residency,
                                  **placements)
    return tuple(layouts), stores


__all__ = ["OffloadPolicy", "resolve_block_offload", "apply_block_offload"]

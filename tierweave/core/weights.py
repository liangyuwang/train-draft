"""Read-only weight contracts shared by model execution adapters."""
from __future__ import annotations

from typing import Any, Mapping, Protocol


WEIGHT_STORAGE_DTYPES = frozenset({
    "float16", "bfloat16", "float32",
    "float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz",
    "int8", "uint8",
})


def validate_weight_conversion(source_dtype: str, target_dtype: str) -> None:
    """Allow dense floating conversion and require exact dtype for encoded weight slots."""
    if target_dtype in ("float16", "bfloat16", "float32"):
        if source_dtype in ("float16", "bfloat16", "float32", "float64"):
            return
    elif source_dtype == target_dtype and target_dtype in WEIGHT_STORAGE_DTYPES:
        return
    raise ValueError(f"Weight source dtype {source_dtype!r} cannot load into {target_dtype!r}")


class WeightView(Protocol):
    """Read-only view of a weight lease supplied by the execution owner.

    Implementations may expose parameter_layouts: tuple[ParameterPack, ...]
    to certify complete physical views in tensors. Ordinary legacy views omit
    that capability; adapters then retain their standalone parameter path.
    A live lease's tensor storage must not be rebound or resized in place.
    Native leases track mapping replacements and may cache storage identities
    and layout-name indexes for that mapping generation. Tensor values may be
    published only after all readers retire under the owner's version rules.
    An optional device_operations capability supplies prepared runtime mechanics
    for this lease's device. Legacy views may omit it; adapters retain fallback
    behavior based on the actual input device, not the template module device.
    """

    @property
    def tensors(self) -> Mapping[str, Any]: ...

    @property
    def version(self) -> int: ...

    @property
    def released(self) -> bool: ...


__all__ = ("WEIGHT_STORAGE_DTYPES", "WeightView", "validate_weight_conversion")

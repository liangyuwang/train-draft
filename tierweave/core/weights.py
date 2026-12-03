"""Read-only weight contracts shared by model execution adapters."""
from __future__ import annotations

from typing import Any, Mapping, Protocol


class WeightView(Protocol):
    """Read-only view of a weight lease supplied by the execution owner.

    Implementations may expose parameter_layouts: tuple[ParameterPack, ...]
    to certify complete physical views in tensors. Ordinary legacy views omit
    that capability; adapters then retain their standalone parameter path.
    """

    @property
    def tensors(self) -> Mapping[str, Any]: ...

    @property
    def version(self) -> int: ...

    @property
    def released(self) -> bool: ...


__all__ = ("WeightView",)

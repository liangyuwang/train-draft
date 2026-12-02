"""Explicit bindings to caller-owned process groups; no group creation here."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.communication import GroupSpec


@dataclass(frozen=True)
class ParallelGroup:
    """Bind a declared module group to an already initialized native handle.

    Construct with ``ParallelGroup(*process_groups.resolve(name))`` or supply
    a matching GroupSpec and PyTorch process group directly. ``None`` denotes
    the explicitly initialized WORLD group. Imports and metadata construction
    do not initialize distributed state, create groups or select devices.
    """

    spec: GroupSpec
    process_group: Any = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.spec, GroupSpec):
            raise TypeError("spec must be a GroupSpec")

    @property
    def size(self) -> int:
        return self.spec.size

    @property
    def rank(self) -> int:
        """Rank within the bound group, not the global process rank."""
        import torch.distributed as dist

        self.validate()
        return dist.get_rank(self.process_group)

    def validate(self) -> ParallelGroup:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("Initialize torch.distributed before constructing a parallel module")
        handle = dist.group.WORLD if self.process_group is None else self.process_group
        if handle is dist.GroupMember.NON_GROUP_MEMBER:
            raise ValueError("This rank is not a member of the module group")
        members = tuple(dist.get_process_group_ranks(handle))
        if members != self.spec.ranks or dist.get_rank() not in members:
            raise ValueError("Native process-group membership/order must match the declared GroupSpec")
        if dist.get_backend(handle) not in ("gloo", "nccl"):
            raise ValueError("Reference parallel modules support Gloo or NCCL groups")
        return self


__all__ = ("ParallelGroup",)

"""Leases for transient all-gather results and updates to committed FP32 shards."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ...core import Lane, TaskContext
from ...runtime.weights import WeightLease
from ..optimizers.base import disjoint_candidates, tensor_byte_interval


@dataclass
class _GatheredWeights(WeightLease):
    cancel_retirement: Callable[[], None] | None = None
    retain_until: str | None = None

    def discard(self) -> None:
        """A backend drain can retire a lease if its normal release task never ran."""
        self._require_owner()
        owner = self._owner()
        if owner is not None:
            owner.release_weights(self)
        self.cancel_retirement = None


class _ShardedWeights:
    """ParameterStore operations for one invocation's full weights and gradients."""

    def _sharded_entry(self, key: str, version: int):
        if self.weight_partition != "sharded":
            raise ValueError("Sharded access requires weight_partition='sharded'")
        self._validate_bucket_bindings()
        entry = self.entries[key]
        if (self._sliced_version != version or entry.version != version or entry.gpu_version != version
                or entry.weight.pending_version is not None
                or (entry.master is not None and entry.master_version != version)):
            raise RuntimeError(f"Sharded weight {key!r} has a stale or pending version")
        if self._sliced_identity(entry) != self._sliced_storage[key]:
            raise ValueError(f"Sliced optimizer storage changed for {key!r}")
        return entry

    def sharded_source(self, key: str, version: int, ctx: TaskContext) -> Any:
        """Return only valid elements. The communication task owns all wire padding."""
        with self.lock:
            entry = self._sharded_entry(key, version)
            value = self._sliced_master[:0] if entry.master is None else entry.master
            ctx.retain(value)
            return value

    def _check_sharded_temporary(self, tensor: Any, shape: tuple[int, ...], key: str) -> None:
        import torch

        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tensor.device != self.device or tensor.dtype != torch.float32
                or tuple(tensor.shape) != shape or not tensor.is_contiguous() or tensor.requires_grad):
            raise ValueError(f"Expected temporary FP32 storage of shape {shape} for {key!r}")
        if any(tensor.untyped_storage()._cdata == a.untyped_storage()._cdata for a in self.arenas.values()):
            raise ValueError(f"Temporary storage for {key!r} aliases a persistent shard")

    def acquire_sharded_weights(
        self, tensors: Mapping[str, Any], version: int, ctx: TaskContext | None = None, *,
        retain_until: str | None = None,
    ) -> WeightLease:
        """Lease the unpadded, reshaped views until all adapter consumers complete."""
        with self.lock:
            self._check_transfer_bindings(ctx)
            for key, tensor in tensors.items():
                entry = self._sharded_entry(key, version)
                self._check_sharded_temporary(tensor, entry.logical_shape, key)
            if len(tensors) > 1 and not disjoint_candidates(
                    (*tensor_byte_interval(t), True) for t in tensors.values()):
                raise ValueError("Temporary gathered weights must not overlap")
            lease = _GatheredWeights(dict(tensors), tuple(tensors), version,
                                    retain_until=retain_until,
                                    device_operations=self.device_operations)._issued_by(self.weights)
            for key in lease.keys:
                self.entries[key].active_leases += 1
            self._arm_transfer_retirement(lease, ctx)
            return lease

    def _retire_sharded_lease(self, lease: _GatheredWeights, ctx: TaskContext | None) -> None:
        with self.lock:
            lease._require_owner(self.weights)
            if lease.retain_until is not None and (
                    ctx is None or ctx.lane is not Lane.CPU or ctx.task_id != lease.retain_until
                    or not any(value is lease for value in ctx.values.values())):
                raise RuntimeError("Retained sharded weights must wait for their backward retirement")
            self.weights.release_weights(lease)
            self._live_cpu_transfers.pop(id(lease), None)
            if lease.cancel_retirement is not None:
                lease.cancel_retirement()
                lease.cancel_retirement = None

    def accumulate_sharded_gradient(self, key: str, value: Any, version: int, ctx: TaskContext) -> None:
        """Consume a completed RS on its lane. Padding never enters the accumulator."""
        import torch

        with self.lock, torch.no_grad():
            entry = self._sharded_entry(key, version)
            if self._gradient_version != version:
                raise RuntimeError("Stale sharded gradient contribution")
            self._check_sharded_temporary(value, (self.sliced_plan.width(key),), key)
            ctx.retain(value)
            if entry.master is not None:
                entry.gradient.add_(value[:entry.gradient.numel()])

    def commit_sharded_weights(self, version: int) -> int:
        """CPU task after the accepted update completes. The master is the new compute shard."""
        with self.lock:
            self._validate_storage_bindings()
            if (self.weight_partition != "sharded" or self._sliced_version != version
                    or self._gradient_version != version - 1
                    or any(e.active_leases or e.version != version - 1 or e.gpu_version != e.version
                           or e.weight.pending_version is not None
                           or (e.master is not None and e.master_version != version)
                           for e in self.entries.values())):
                raise RuntimeError("Sharded publication conflicts with readers or an incomplete update")
            for entry in self.entries.values():
                entry.version = entry.gpu_version = version
            return version

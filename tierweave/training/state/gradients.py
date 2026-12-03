"""Gradient epochs, device accumulation and explicit D2H contribution retirement.

The methods operate on ParameterStore's entries, version and shared arena
locks. This implementation fragment owns no storage or independent lifecycle.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ...core import TaskContext
from ...runtime.profiling import profile_lock, profile_span

from .records import GradientTransfer


class _GradientLifecycle:
    """Private implementation fragment sharing the authoritative store state."""

    def begin_step(self, version: int) -> None:
        """Call on the compute lane before gradient writes for this step."""
        with self.lock:
            self.weights.require_version(version)
            if any(entry.master is not None and entry.master_version != version
                   for entry in self.entries.values()):
                raise RuntimeError("Cannot begin a step with an unpublished master version")
            for entry in self.entries.values():
                if entry.spec.gradient_residency != "cpu" or entry.spec.key not in self._gradient_arenas:
                    entry.gradient.zero_()
            self._gradient_version = version

    def parameter_version(self, key: str) -> int:
        """GradientSink protocol: version consumed by a recomputed block."""
        return self.entries[key].version

    def gradient(self, key: str) -> Any:
        return self.entries[key].gradient

    def accumulate(self, key: str, gradient: Any) -> None:
        if self.entries[key].spec.gradient_residency == "cpu":
            raise RuntimeError("CPU gradients require the explicit D2H/accumulation path")
        if gradient is not None:
            import torch

            target = self.entries[key].gradient
            if (not isinstance(gradient, torch.Tensor)
                    or gradient.layout != torch.strided
                    or gradient.dtype not in {torch.float16, torch.bfloat16, torch.float32}
                    or gradient.shape != target.shape or gradient.device != target.device):
                raise ValueError("Gradient contributions must be dense strided tensors matching shape/device "
                                 "and use float16, bfloat16 or float32")
            # TensorIterator's native add kernel uses FP32 opmath for BF16.
            # Conversion happens in the kernel, not in a full-sized FP32 copy.
            target.add_(gradient.detach())

    def reserve_gradient_transfer(self, keys: Sequence[str], version: int) -> GradientTransfer:
        """Reserve the receive window before backward allocates its outputs."""
        import torch

        keys = tuple(dict.fromkeys(keys))
        templates = {}
        for key in keys:
            entry = self.entries[key]
            if entry.spec.gradient_residency != "cpu" or entry.version != version:
                raise RuntimeError("Gradient transfer differs from parameter placement/version")
            for dtype in {entry.spec.dtype, "float32"}:
                if dtype not in {"bfloat16", "float16", "float32", "float64"}:
                    raise ValueError("Unsupported offloaded gradient dtype")
                templates[f"{key}:{dtype}"] = torch.empty(
                    tuple(entry.backing.shape), dtype=getattr(torch, dtype), device="meta")
        return GradientTransfer(version, keys, self.pool.allocate(
            templates, group="gradients" if self.weights.slots_configured else None))

    def copy_gradients_to_cpu(
        self, packet: Mapping[str, Any], transfer: GradientTransfer, ctx: TaskContext,
    ) -> GradientTransfer:
        if transfer.host.released or set(packet) != set(transfer.keys):
            raise RuntimeError("Gradient packet differs from its receive lease")
        for key, gradient in packet.items():
            if gradient is None:
                transfer.gradients[key] = None
                continue
            entry = self.entries[key]
            dtype = str(gradient.dtype).removeprefix("torch.")
            if (tuple(gradient.shape) != tuple(entry.backing.shape)
                    or gradient.device != self.device or f"{key}:{dtype}" not in transfer.host.tensors):
                raise ValueError("Offloaded gradients must match shape/device and use compute dtype or FP32")
            target = transfer.host.tensors[f"{key}:{dtype}"]
            target.copy_(gradient.detach(), non_blocking=True)
            transfer.gradients[key] = target
            ctx.retain(gradient)
        ctx.retain(transfer)
        return transfer

    def accumulate_cpu_gradients(self, transfer: GradientTransfer) -> None:
        """CPU consumer after DMA completion; shared writes hold the arena lock."""
        import torch

        if transfer.host.released or transfer.version != self._gradient_version:
            raise RuntimeError("Stale CPU gradient contribution")
        try:
            with torch.no_grad():
                for key in transfer.keys:
                    gradient = transfer.gradients[key]
                    arena = self._gradient_arenas.get(key)
                    if arena is None:
                        with profile_lock(self.lock, "gradients.store", parameter=key):
                            if gradient is not None:
                                with profile_span("gradients.accumulate", "cpu_accumulate", parameter=key):
                                    self.entries[key].gradient.add_(gradient)
                    else:
                        with profile_lock(arena.lock(), "gradients.arena", parameter=key):
                            with profile_span("gradients.ensure_version", "cpu_epoch", parameter=key):
                                if type(transfer.version) is not int or not 0 <= transfer.version < 2**63:
                                    raise ValueError("Gradient version must be a nonnegative signed 64-bit integer")
                                epoch = arena.read_version()
                                if epoch > transfer.version:
                                    raise RuntimeError("A stale gradient contribution cannot overwrite a newer step")
                                if epoch < transfer.version:
                                    # One arena can contain several parameters. Clear all
                                    # of them once, including for a None contribution.
                                    arena.tensor.zero_()
                                    arena.write_version(transfer.version)
                            if gradient is not None:
                                # add_ converts while accumulating, without a
                                # separate FP32 copy of each received gradient.
                                with profile_span("gradients.accumulate", "cpu_accumulate", parameter=key):
                                    self.entries[key].gradient.add_(gradient)
        finally:
            transfer.gradients.clear()
            transfer.host.release()

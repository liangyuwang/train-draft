"""Gradient epochs, device accumulation and explicit D2H contribution retirement.

The methods operate on ParameterStore's entries, version and shared arena
locks. This implementation fragment owns no storage or independent lifecycle.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from ...core import TaskContext
from ...runtime.profiling import profile_lock, profile_span
from ...runtime.parameter_layout import (
    allocate_layout_batch, complete_layouts, copy_layout_tensors, packed_view,
)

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
            cleared = set()
            for layout in getattr(self, "parameter_layouts", ()):
                first = self.entries[layout.keys[0]]
                if first.spec.gradient_residency != "cpu" or layout.keys[0] not in self._gradient_arenas:
                    packed_view({key: self.entries[key].gradient for key in layout.keys}, layout).zero_()
                cleared.update(layout.keys)
            for key, entry in self.entries.items():
                if key in cleared:
                    continue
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

    def accumulate_packed(self, layout: Any, gradient: Any) -> None:
        """Accumulate one physical family while retaining logical optimizer views."""
        import torch

        if layout not in getattr(self, "parameter_layouts", ()):
            raise ValueError("Packed gradient layout is not configured on this store")
        if any(self.entries[key].spec.gradient_residency == "cpu" for key in layout.keys):
            raise RuntimeError("CPU gradients require the explicit D2H/accumulation path")
        if gradient is None:
            return
        target = packed_view({key: self.entries[key].gradient for key in layout.keys}, layout)
        if (not isinstance(gradient, torch.Tensor) or gradient.layout != torch.strided
                or gradient.dtype not in {torch.float16, torch.bfloat16, torch.float32}
                or tuple(gradient.shape) != layout.shape or gradient.device != target.device):
            raise ValueError("Packed gradients must match canonical shape/device and use float16, bfloat16 or float32")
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
        layouts = []
        for layout in complete_layouts(keys, getattr(self, "parameter_layouts", ())):
            for dtype in {self.entries[layout.keys[0]].spec.dtype, "float32"}:
                layouts.append(replace(layout, name=f"{layout.name}:{dtype}", members=tuple(
                    replace(member, key=f"{member.key}:{dtype}") for member in layout.members)))
        return GradientTransfer(version, keys, allocate_layout_batch(
            self.pool, templates, layouts, group="gradients" if self.weights.slots_configured else None))

    def copy_gradients_to_cpu(
        self, packet: Mapping[str, Any], transfer: GradientTransfer, ctx: TaskContext,
    ) -> GradientTransfer:
        if transfer.host.released or set(packet) != set(transfer.keys):
            raise RuntimeError("Gradient packet differs from its receive lease")
        sources, targets = {}, {}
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
            sources[key], targets[key] = gradient.detach(), target
            transfer.gradients[key] = target
            ctx.retain(gradient)
        copy_layout_tensors(targets, sources, getattr(self, "parameter_layouts", ()), non_blocking=True)
        ctx.retain(transfer)
        return transfer

    def accumulate_cpu_gradients(self, transfer: GradientTransfer) -> None:
        """CPU consumer after DMA completion; shared writes hold the arena lock."""
        import torch

        if transfer.host.released or transfer.version != self._gradient_version:
            raise RuntimeError("Stale CPU gradient contribution")
        try:
            with torch.no_grad():
                grouped = set()
                for layout in complete_layouts(transfer.keys, getattr(self, "parameter_layouts", ())):
                    values = {key: transfer.gradients[key] for key in layout.keys}
                    if all(value is None for value in values.values()):
                        gradient = None
                    elif any(value is None for value in values.values()):
                        continue
                    else:
                        gradient = packed_view(values, layout, strict=False)
                        if gradient is None:
                            continue
                    target = packed_view({key: self.entries[key].gradient for key in layout.keys}, layout)
                    arena = self._gradient_arenas.get(layout.keys[0])
                    if any(self._gradient_arenas.get(key) is not arena for key in layout.keys):
                        raise ValueError("Packed CPU gradients must share one arena lifecycle")
                    self._accumulate_cpu_span(layout.name, target, gradient, arena, transfer.version)
                    grouped.update(layout.keys)
                for key in transfer.keys:
                    if key in grouped:
                        continue
                    gradient = transfer.gradients[key]
                    arena = self._gradient_arenas.get(key)
                    self._accumulate_cpu_span(key, self.entries[key].gradient, gradient, arena, transfer.version)
        finally:
            transfer.gradients.clear()
            transfer.host.release()

    def _accumulate_cpu_span(self, name: str, target: Any, gradient: Any, arena: Any, version: int) -> None:
        if arena is None:
            with profile_lock(self.lock, "gradients.store", parameter=name):
                if gradient is not None:
                    with profile_span("gradients.accumulate", "cpu_accumulate", parameter=name):
                        target.add_(gradient)
            return
        with profile_lock(arena.lock(), "gradients.arena", parameter=name):
            with profile_span("gradients.ensure_version", "cpu_epoch", parameter=name):
                if type(version) is not int or not 0 <= version < 2 ** 63:
                    raise ValueError("Gradient version must be a nonnegative signed 64-bit integer")
                epoch = arena.read_version()
                if epoch > version:
                    raise RuntimeError("A stale gradient contribution cannot overwrite a newer step")
                if epoch < version:
                    # Clear the entire shared arena once, including on an all-None pack.
                    arena.tensor.zero_()
                    arena.write_version(version)
            if gradient is not None:
                with profile_span("gradients.accumulate", "cpu_accumulate", parameter=name):
                    target.add_(gradient)

"""Gradient epochs, device accumulation and explicit D2H contribution retirement.

The methods operate on ParameterStore's entries, version and shared arena
locks. This implementation fragment owns no storage or independent lifecycle.
"""
from __future__ import annotations

from dataclasses import replace
from collections import OrderedDict
from typing import Any, Mapping, Sequence

from ...core import TaskContext
from ...runtime.profiling import profile_lock, profile_span
from ...runtime.parameter_layout import (
    allocate_layout_batch, complete_layouts, copy_layout_tensors, packed_view, prepare_layout_transfer,
)

from .records import GradientReductionTransfer, GradientTransfer


class _GradientLifecycle:
    """Private implementation fragment sharing the authoritative store state."""

    def _gradient_layout_target(self, layout: Any) -> tuple[Any, Any, str]:
        """Bind fixed accumulation storage once per store structure generation."""
        token = self._state_cache_token()
        if token is None or token != getattr(self, "_gradient_targets_token", None):
            self._gradient_targets = {}
            self._gradient_targets_token = token
        target = self._gradient_targets.get(layout.name)
        if target is not None and target[0] is layout:
            return target[1:]
        configured = self.parameter_layout_by_name.get(layout.name)
        if configured is not layout and configured != layout:
            raise ValueError("Packed gradient layout is not configured on this store")
        entries = tuple(self.entries[key] for key in layout.keys)
        placement = entries[0].spec.gradient_residency
        if any(entry.spec.gradient_residency != placement for entry in entries):
            raise ValueError("Packed gradients must share one placement")
        arena = self._gradient_arenas.get(layout.first_key)
        if any(self._gradient_arenas.get(key) is not arena for key in layout.keys):
            raise ValueError("Packed CPU gradients must share one arena lifecycle")
        value = packed_view({key: entry.gradient for key, entry in zip(layout.keys, entries)}, layout)
        self._gradient_targets[layout.name] = (layout, value, arena, placement)
        return value, arena, placement

    def begin_step(self, version: int) -> None:
        """Call on the compute lane before gradient writes for this step."""
        with self.lock:
            self.weights.require_version(version)
            self._validate_storage_bindings()
            self._require_optimizer_task_version(version)
            if self.weight_partition == "sharded" and self._sliced_version != version:
                raise RuntimeError("Cannot begin a step with an unpublished sharded update")
            if any(entry.master is not None and entry.master_version != version
                   for entry in self.entries.values()):
                raise RuntimeError("Cannot begin a step with an unpublished master version")
            cleared = set()
            for layout in getattr(self, "parameter_layouts", ()):
                target, arena, placement = self._gradient_layout_target(layout)
                if placement != "cpu" or arena is None:
                    target.zero_()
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
        """Accumulation tensor on its configured device."""
        return self.entries[key].gradient

    def optimizer_gradient(self, key: str) -> Any:
        """Owner's optimizer input, valid after this step's reduction and owner sync."""
        entry = self.entries[key]
        if self.sliced_plan is not None:
            if key not in self._owner_reduced_gradients:
                raise RuntimeError(f"This rank has no valid optimizer slice for {key!r}")
            return self._owner_reduced_gradients[key]
        self._require_owner(entry)
        if entry.spec.host_gradient_reduction:
            return self._owner_reduced_gradients[key]
        return entry.gradient

    def owner_reduced_bucket(self, bucket_id: str) -> Any:
        return self._owner_reduced_buckets[bucket_id]

    def stage_gradient_reduction(self, bucket_id: str, ctx: TaskContext) -> GradientReductionTransfer:
        """D2H after the last contribution, into a private slot on every rank."""
        bucket = self.buckets[bucket_id]
        if not bucket.host_gradient_reduction:
            raise ValueError("CPU reduction staging requires device accumulation and CPU reduction")
        source = self.bucket_gradient(bucket_id)
        with self.lock:
            self._check_transfer_bindings(ctx)
            version = self.entries[bucket.keys[0]].version
            host = self.pool.allocate({"gradient": source}, group=(
                "gradient_reduction" if self.weights.slots_configured else None))
            packet = GradientReductionTransfer(bucket_id, version, host)._for_target(self, bucket)
            self._arm_transfer_retirement(packet, ctx)
        ctx.retain(source, packet)
        try:
            packet.tensor.copy_(source.detach(), non_blocking=True)
        except BaseException as error:
            # The device may already have enqueued part of the copy.
            try:
                complete = self.device_operations.complete_external_event
                if complete is not None:
                    complete(resources=(self, source, packet))
                with self.lock:
                    packet.discard()
                    self._live_cpu_transfers.pop(id(packet), None)
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        return packet

    def finish_gradient_reduction(self, bucket_id: str, packet: GradientReductionTransfer,
                                  ctx: TaskContext) -> Any:
        """Release each rank's transfer slot before global norm acceptance."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            packet._require_target(self, GradientReductionTransfer, bucket)
            if (not bucket.host_gradient_reduction or packet.bucket_id != bucket_id
                    or packet.host.pool is not self.pool or packet.host.released):
                raise RuntimeError("CPU reduction received a stale or mismatched bucket")
            try:
                if packet.version != self.entries[bucket.keys[0]].version:
                    raise RuntimeError("CPU reduction received a stale version")
                target = self._owner_reduced_buckets.get(bucket_id)
                if target is not None:
                    target.copy_(packet.tensor)
                return target
            finally:
                packet.discard()
                self._live_cpu_transfers.pop(id(packet), None)

    def accumulate(self, key: str, gradient: Any) -> None:
        if self.weight_partition == "sharded":
            raise RuntimeError("Sharded gradients require an explicit reduce-scatter")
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

        target, _, placement = self._gradient_layout_target(layout)
        if placement == "cpu":
            raise RuntimeError("CPU gradients require the explicit D2H/accumulation path")
        if gradient is None:
            return
        if (not isinstance(gradient, torch.Tensor) or gradient.layout != torch.strided
                or gradient.dtype not in {torch.float16, torch.bfloat16, torch.float32}
                or tuple(gradient.shape) != layout.shape or gradient.device != target.device):
            raise ValueError("Packed gradients must match canonical shape/device and use float16, bfloat16 or float32")
        target.add_(gradient.detach())

    def reserve_gradient_transfer(self, keys: Sequence[str], version: int) -> GradientTransfer:
        """Reserve the receive window before backward allocates its outputs."""
        import torch

        keys = tuple(dict.fromkeys(keys))
        for key in keys:
            entry = self.entries[key]
            if entry.spec.gradient_residency != "cpu" or entry.version != version:
                raise RuntimeError("Gradient transfer differs from parameter placement/version")
        token = (self._state_cache_token(), self.weights.slots_configured)
        if token[0] is None or token != getattr(self, "_gradient_recipes_token", None):
            self._gradient_recipes = OrderedDict()
            self._gradient_recipes_token = token
        cached = self._gradient_recipes.get(keys)
        group = "gradients" if self.weights.slots_configured else None
        if cached is None:
            templates, layouts = {}, []
            for key in keys:
                entry = self.entries[key]
                for dtype in dict.fromkeys((entry.spec.dtype, "float32")):
                    if dtype not in {"bfloat16", "float16", "float32", "float64"}:
                        raise ValueError("Unsupported offloaded gradient dtype")
                    templates[f"{key}:{dtype}"] = torch.empty(
                        tuple(entry.backing.shape), dtype=getattr(torch, dtype), device="meta")
            for layout in self.parameter_layout_index.complete(keys):
                for dtype in dict.fromkeys((self.entries[layout.first_key].spec.dtype, "float32")):
                    layouts.append(replace(layout, name=f"{layout.name}:{dtype}", members=tuple(
                        replace(member, key=f"{member.key}:{dtype}") for member in layout.members)))
            recipe = prepare_layout_transfer(self.pool, templates, layouts, group=group)
            cached = self._gradient_recipes[keys] = (templates, tuple(layouts), recipe)
            if len(self._gradient_recipes) > 256:
                self._gradient_recipes.popitem(last=False)
        templates, layouts, recipe = cached
        host = allocate_layout_batch(self.pool, templates, layouts, group=group, recipe=recipe)
        return GradientTransfer(version, keys, host)._for_target(self, keys)

    def copy_gradients_to_cpu(
        self, packet: Mapping[str, Any], transfer: GradientTransfer, ctx: TaskContext,
    ) -> GradientTransfer:
        transfer._require_target(self, GradientTransfer, transfer.keys)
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
        copy_layout_tensors(targets, sources, self.parameter_layout_index, non_blocking=True)
        ctx.retain(transfer)
        return transfer

    def accumulate_cpu_gradients(self, transfer: GradientTransfer) -> None:
        """CPU consumer after DMA completion; shared writes hold the arena lock."""
        import torch

        transfer._require_target(self, GradientTransfer, transfer.keys)
        if transfer.host.released or transfer.version != self._gradient_version:
            raise RuntimeError("Stale CPU gradient contribution")
        try:
            with torch.no_grad():
                grouped = set()
                contributions = {}
                for layout in self.parameter_layout_index.complete(transfer.keys):
                    values = {key: transfer.gradients[key] for key in layout.keys}
                    if all(value is None for value in values.values()):
                        gradient = None
                    elif any(value is None for value in values.values()):
                        continue
                    else:
                        gradient = packed_view(values, layout, strict=False)
                        if gradient is None:
                            continue
                    target, arena, _ = self._gradient_layout_target(layout)
                    contributions.setdefault(id(arena), (arena, []))[1].append((layout.name, target, gradient))
                    grouped.update(layout.keys)
                for key in transfer.keys:
                    if key in grouped:
                        continue
                    gradient = transfer.gradients[key]
                    arena = self._gradient_arenas.get(key)
                    contributions.setdefault(id(arena), (arena, []))[1].append((key, self.entries[key].gradient, gradient))
                for arena, spans in contributions.values():
                    self._accumulate_cpu_spans(spans, arena, transfer.version)
        finally:
            transfer.gradients.clear()
            transfer.host.release()

    def _accumulate_cpu_span(self, name: str, target: Any, gradient: Any, arena: Any, version: int) -> None:
        self._accumulate_cpu_spans(((name, target, gradient),), arena, version)

    def _accumulate_cpu_spans(self, spans: Any, arena: Any, version: int) -> None:
        metadata = {"parameter": spans[0][0]} if len(spans) == 1 else {"parameters": tuple(item[0] for item in spans)}
        if arena is None:
            with profile_lock(self.lock, "gradients.store", **metadata):
                with profile_span("gradients.accumulate", "cpu_accumulate", **metadata):
                    for _, target, gradient in spans:
                        if gradient is not None:
                            target.add_(gradient)
            return
        with profile_lock(arena.lock(), "gradients.arena", **metadata):
            with profile_span("gradients.ensure_version", "cpu_epoch", **metadata):
                if type(version) is not int or not 0 <= version < 2 ** 63:
                    raise ValueError("Gradient version must be a nonnegative signed 64-bit integer")
                epoch = arena.read_version()
                if epoch > version:
                    raise RuntimeError("A stale gradient contribution cannot overwrite a newer step")
                if epoch < version:
                    # Clear the entire shared arena once, including on an all-None pack.
                    arena.tensor.zero_()
                    arena.write_version(version)
            with profile_span("gradients.accumulate", "cpu_accumulate", **metadata):
                for _, target, gradient in spans:
                    if gradient is not None:
                        target.add_(gradient)

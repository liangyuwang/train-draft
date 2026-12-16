"""One local optimizer commit for all valid slices, followed by device publication.

Device fields stay in place. A CPU master receives an update direction or a
gradient and uploads its result through the same pinned slot. When only moments
live on CPU, the same slot loads their old values and returns the new values.
"""
from __future__ import annotations

from typing import Any

from ...core import TaskContext
from ..optimizers import get_optimizer
from ..optimizers.adamw import apply_cpu_adamw_
from ..optimizers.registry import CPU_DIRECT_KIND, builtin_calculation
from ..optimizers.runtime import resolve_optimizer_config
from .records import SlicedMuonUpdate, SlicedUpdate


class _SlicedUpdates:
    """Private implementation fragment sharing the authoritative store state."""

    def _sliced_controls(self, version: int, coefficient: float, ctx: TaskContext, *, writing: bool = False):
        plan = self.sliced_plan
        if plan is None:
            raise ValueError("Sliced updates require a sliced store")
        self._check_task_coefficient(coefficient)
        if (self._gradient_version != version or self._sliced_version != (None if writing else version)
                or any(e.active_leases or e.version != version or e.gpu_version != version
                       or e.weight.pending_version is not None or not 0 <= e.weight.backing_version <= version
                       for e in self.entries.values())):
            raise RuntimeError("Sliced update conflicts with readers or version ordering")
        controls = []
        for part in plan.slices(self.rank):
            entry = self.entries[part.key]
            if (entry.master_version != version or type(entry.optimizer_step) is not int
                    or not 0 <= entry.optimizer_step <= version):
                raise RuntimeError(f"Stale sliced optimizer state for {part.key!r}")
            controls.append((resolve_optimizer_config(entry.spec.optimizer, ctx), entry.optimizer_step + 1))
        return tuple(controls)

    def _apply_sliced_device(self, controls, coefficient, inputs, ctx, *, muon: SlicedMuonUpdate | None = None):
        """Compute all candidates first, then write only device-resident fields."""
        plan = self.sliced_plan
        parts = plan.slices(self.rank)
        requests = []
        for part, (config, step) in zip(parts, controls, strict=True):
            if part.key in plan.muon_keys:
                if muon is None:
                    raise ValueError("Sliced Muon requires complete matrix directions")
                continue
            state = self.entries[part.key].optimizer_state
            if inputs:
                state = {name: value.narrow(0, part.offset, part.numel) for name, value in inputs.items()}
            requests.append((self.optimizer_gradient(part.key), state, config, step))
        results = tuple(self._optimizer_math(("sliced", self.rank), tuple(requests), coefficient=coefficient))
        if muon is not None:
            adamw = iter(results)
            results = tuple((muon.directions[p.key], {"momentum": muon.momentum[p.key]})
                            if p.key in plan.muon_keys else next(adamw) for p in parts)
        ctx.retain(results)
        # A failed partial write must not look like a checkpointable epoch.
        self._sliced_version = None
        for part, (config, _), (direction, states) in zip(parts, controls, results, strict=True):
            entry = self.entries[part.key]
            if not plan.cpu_master(self.rank):
                get_optimizer(config).apply_master_(entry.master, direction, config)
            if not plan.cpu_moments(self.rank):
                for name, target in entry.optimizer_state.items():
                    target.copy_(states[name])
        return results

    def _advance_slices(self, version: int) -> None:
        for part in self.sliced_plan.slices(self.rank):
            entry = self.entries[part.key]
            entry.master_version = version + 1
            entry.optimizer_step += 1
        # An empty owner participates in AG and advances exactly once.
        self._sliced_version = version + 1

    def apply_sliced_update(self, coefficient: float, version: int, ctx: TaskContext) -> Any:
        """Device-only update, also used by empty owners on every route."""
        import torch

        with self.lock, torch.no_grad():
            self._validate_storage_bindings()
            controls = self._sliced_controls(version, coefficient, ctx)
            plan = self.sliced_plan
            if controls and (plan.cpu_master(self.rank) or plan.cpu_moments(self.rank)):
                raise ValueError("Sliced CPU fields require a staged update")
            self._apply_sliced_device(controls, coefficient, {}, ctx)
            self._advance_slices(version)
            return self._sliced_master

    def stage_sliced_update(self, coefficient: float, version: int, ctx: TaskContext) -> SlicedUpdate:
        """Reserve one pinned window after acceptance and retirement of old readers."""
        with self.lock:
            self._check_transfer_bindings(ctx)
            self._validate_storage_bindings()
            controls = self._sliced_controls(version, coefficient, ctx)
            plan = self.sliced_plan
            cpu_master = plan.cpu_master(self.rank)
            if not controls or not (cpu_master or plan.cpu_moments(self.rank)):
                raise ValueError("Sliced staging requires nonempty CPU fields")
            templates = {"master": self._sliced_master} if cpu_master else self._sliced_moments
            group = "sliced_update" if self.weights.slots_configured else None
            host = self.pool.allocate(templates, copy=not cpu_master, group=group)
            packet = SlicedUpdate(version, coefficient, controls, host, ctx.bindings)._for_target(self, plan)
            self._arm_transfer_retirement(packet, ctx)
            return packet

    def _check_sliced_packet(self, packet: SlicedUpdate, phase: str, ctx: TaskContext | None = None):
        plan = self.sliced_plan
        packet._require_target(self, SlicedUpdate, plan)
        if (packet._target is not plan or packet.host.pool is not self.pool or packet.host.released
                or packet.phase != phase or (ctx is not None and packet.bindings is not ctx.bindings)):
            raise RuntimeError("Stale or out-of-order sliced update")
        if ctx is not None:
            self._check_transfer_bindings(ctx)
            self._validate_storage_bindings()
            if self._gradient_version != packet.version:
                raise RuntimeError("Sliced transfer has a stale gradient version")
            ctx.retain(packet)
        return plan

    def load_sliced_update(self, packet: SlicedUpdate, ctx: TaskContext) -> SlicedUpdate:
        """H2D of packed moments for a device-master update."""
        plan = self._check_sliced_packet(packet, "staged", ctx)
        if plan.cpu_master(self.rank):
            raise ValueError("CPU master updates have no moment upload")
        for name, value in packet.host.tensors.items():
            packet.inputs[name] = value.to(device=self.device, non_blocking=True, copy=True)
        packet.phase = "loaded"
        return packet

    def compute_sliced_update(self, packet: SlicedUpdate, ctx: TaskContext) -> SlicedUpdate:
        """Mixed placement uses device math for the direction and both moments."""
        import torch

        with self.lock, torch.no_grad():
            plan = self.sliced_plan
            master = plan.cpu_master(self.rank)
            self._check_sliced_packet(packet, "staged" if master else "loaded", ctx)
            if master == plan.cpu_moments(self.rank):
                raise ValueError("Sliced device computation requires exactly one CPU field group")
            if self._sliced_controls(packet.version, packet.coefficient, ctx) != packet.controls:
                raise RuntimeError("Sliced optimizer controls or steps changed before computation")
            packet.results = self._apply_sliced_device(packet.controls, packet.coefficient, packet.inputs, ctx)
            packet.phase = "computed"
            return packet

    def download_sliced_update(self, packet: SlicedUpdate, ctx: TaskContext) -> SlicedUpdate:
        """D2H of gradients, directions or next moments into the one leased slot."""
        plan = self.sliced_plan
        master = plan.cpu_master(self.rank)
        cpu_math = master and plan.cpu_moments(self.rank)
        self._check_sliced_packet(packet, "staged" if cpu_math else "computed", ctx)
        for index, part in enumerate(plan.slices(self.rank)):
            if master:
                source = self.optimizer_gradient(part.key) if cpu_math else packet.results[index][0]
                packet.host.tensors["master"].narrow(0, part.offset, part.numel).copy_(source, non_blocking=True)
            else:
                for name, target in packet.host.tensors.items():
                    target.narrow(0, part.offset, part.numel).copy_(packet.results[index][1][name], non_blocking=True)
        packet.phase = "downloaded"
        return packet

    def commit_sliced_update(self, packet: SlicedUpdate, ctx: TaskContext) -> Any:
        """CPU lane after DMA completion. Return a device master or the packet to upload."""
        import torch

        with self.lock, torch.no_grad():
            plan = self._check_sliced_packet(packet, "downloaded", ctx)
            master = plan.cpu_master(self.rank)
            cpu_math = master and plan.cpu_moments(self.rank)
            if self._sliced_controls(packet.version, packet.coefficient, ctx, writing=not cpu_math) != packet.controls:
                raise RuntimeError("Sliced optimizer controls or steps changed before commit")
            packet.results = ()
            packet.inputs.clear()
            if master:
                packed = packet.host.tensors["master"]
                requests = []
                for part, (config, step) in zip(plan.slices(self.rank), packet.controls, strict=True):
                    entry = self.entries[part.key]
                    value = packed.narrow(0, part.offset, part.numel)
                    if cpu_math:
                        requests.append((entry.master, value, entry.optimizer_state, config, step))
                    else:
                        get_optimizer(config).apply_master_(entry.master, value, config)
                if cpu_math:
                    registered = builtin_calculation(CPU_DIRECT_KIND)
                    self._sliced_version = None
                    apply_cpu_adamw_(requests, packet.coefficient, algorithm=registered.algorithm,
                                     builtin=registered.matches(), prepare=False)
                packed.copy_(self._sliced_master)
            else:
                for name, tensor in self._sliced_moments.items():
                    tensor.copy_(packet.host.tensors[name])
            self._advance_slices(packet.version)
            if master:
                packet.phase = "committed"
                return packet
            packet.discard()
            self._live_cpu_transfers.pop(id(packet), None)
            return self._sliced_master

    def load_sliced_master(self, packet: SlicedUpdate, ctx: TaskContext) -> Any:
        """H2D into independent storage retained by all local AG consumers."""
        self._check_sliced_packet(packet, "committed", ctx)
        if self._sliced_version != packet.version + 1 or any(
                self.entries[part.key].master_version != packet.version + 1
                or self.entries[part.key].optimizer_step != step
                for part, (_, step) in zip(self.sliced_plan.slices(self.rank), packet.controls, strict=True)):
            raise RuntimeError("Sliced master upload has a stale version")
        master = packet.host.tensors["master"].to(device=self.device, non_blocking=True, copy=True)
        ctx.retain(master)
        packet.phase = "uploaded"
        return master

    def release_sliced_update(self, packet: SlicedUpdate) -> None:
        """CPU callback after the uploaded master is independent of the slot."""
        with self.lock:
            self._check_sliced_packet(packet, "uploaded")
            packet.discard()
            self._live_cpu_transfers.pop(id(packet), None)

    def begin_sliced_muon(self, coefficient: float, version: int, ctx: TaskContext) -> SlicedMuonUpdate:
        """Form local momentum candidates before the first matrix-wide reduction."""
        import torch

        with self.lock, torch.no_grad():
            self._validate_storage_bindings()
            controls = self._sliced_controls(version, coefficient, ctx)
            plan = self.sliced_plan
            if not plan.muon_keys:
                raise ValueError("Sliced Muon requires a declared momentum field")
            packet = SlicedMuonUpdate(version, coefficient, controls, ctx.bindings)._for_target(self, plan)
            ctx.retain(packet)
            for part, (config, step) in zip(plan.slices(self.rank), controls, strict=True):
                key = part.key
                plan.validate_config(key, config)
                if key not in plan.muon_keys:
                    continue
                algorithm = get_optimizer(config)
                gradient = algorithm.scale_gradient(self.optimizer_gradient(key), coefficient)
                value, state = algorithm.execute_phase(
                    "momentum", gradient, self.entries[key].optimizer_state, config, step)
                packet.inputs[key] = value
                packet.momentum[key] = state["momentum"]
                packet.directions[key] = torch.empty_like(value)
            return packet

    def _check_muon_packet(self, packet: SlicedMuonUpdate, ctx: TaskContext) -> None:
        packet._require_target(self, SlicedMuonUpdate, self.sliced_plan)
        if (packet._target is not self.sliced_plan or packet.consumed or packet.bindings is not ctx.bindings
                or packet.version != self._sliced_version or packet.version != self._gradient_version):
            raise RuntimeError("Stale or consumed sliced Muon candidate")
        ctx.retain(packet)

    def compute_sliced_muon(self, packet: SlicedMuonUpdate, key: str, matrix: Any, ctx: TaskContext) -> Any:
        """Normalize, orthogonalize and scale only complete units with their original aspect ratio."""
        import torch

        self._check_muon_packet(packet, ctx)
        plan = self.sliced_plan
        if key not in plan.muon_keys or key not in self.entries:
            raise ValueError(f"Unknown local sliced Muon matrix {key!r}")
        entry = self.entries[key]
        layout = plan.unit_layouts.get(key)
        shape = tuple(entry.backing.shape)
        count, rows, columns = layout.batch_shape(shape) if layout is not None else (1, *shape)
        if (not isinstance(matrix, torch.Tensor) or matrix.layout != torch.strided
                or matrix.ndim != 3 or matrix.dtype != torch.float32
                or matrix.device != entry.gpu_weight.device or not 0 < matrix.shape[0] <= count
                or tuple(matrix.shape[1:]) != (rows, columns)):
            raise ValueError(f"Sliced Muon requires complete FP32 units of shape {(rows, columns)} for {key!r}")
        config = resolve_optimizer_config(entry.spec.optimizer, ctx)
        plan.validate_config(key, config)
        algorithm = get_optimizer(config)
        # Hosts may own no valid slice. These phases use no state or update counter.
        with torch.no_grad():
            # Keep the original 2D matmul for whole matrices. Even a batch
            # of one can change rounding on the BF16 orthogonalization path.
            direction = matrix[0] if layout is None else matrix
            for phase in ("normalize", "orthogonalize", "shape_scale"):
                direction, _ = algorithm.execute_phase(phase, direction, {}, config, entry.optimizer_step + 1)
            return direction.unsqueeze(0) if layout is None else direction

    def commit_sliced_muon(self, packet: SlicedMuonUpdate, ctx: TaskContext) -> Any:
        """Join every local direction and mixed AdamW candidate before any accepted write."""
        import torch

        with self.lock, torch.no_grad():
            self._check_muon_packet(packet, ctx)
            self._validate_storage_bindings()
            controls = self._sliced_controls(packet.version, packet.coefficient, ctx)
            if controls != packet.controls:
                raise RuntimeError("Sliced optimizer controls or steps changed before Muon commit")
            for part in self.sliced_plan.slices(self.rank):
                if part.key in self.sliced_plan.muon_keys and packet.received.get(part.key) != part.numel:
                    raise RuntimeError(f"Incomplete sliced Muon direction for {part.key!r}")
            self._apply_sliced_device(controls, packet.coefficient, {}, ctx, muon=packet)
            self._advance_slices(packet.version)
            packet.consumed = True
            return self._sliced_master

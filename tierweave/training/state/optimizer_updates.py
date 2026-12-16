"""Optimizer candidate staging, computation and authoritative-state commit.

CPU-gradient, mixed-placement and device-gradient paths share the same store
and its lock. Algorithm mathematics remain in training.optimizers; these
methods manage versions, transfers, candidate lifetimes and accepted writes.
"""
from __future__ import annotations

import math
import weakref
from collections import OrderedDict
from types import SimpleNamespace
from typing import Any, Mapping

from ...core import TaskContext
from ...runtime.memory import HostBatch
from ..optimizers import get_optimizer
from ..optimizers.adamw import apply_cpu_adamw_
from ..optimizers.base import Optimizer, tensor_byte_interval
from ..optimizers.eager import eager_optimizer_math
from ..optimizers.matrix_batch import matrix_batch_chunks
from ..optimizers.registry import CPU_DIRECT_KIND, builtin_calculation
from ..optimizers.runtime import plain_optimizer_settings, resolve_optimizer_config

from .records import (
    OptimizerStaging, BucketUpdateRetirement, DeviceOptimizerState, DeviceUpdate, HostUpdate, GradientReductionTransfer,
    CpuOptimizerUpdate, ComponentOptimizerUpdate,
)
from .layout import BucketLayout
from .optimizer_buckets import GROUPED_TRANSFORM, GROUPED_TRANSFORM_INPUT, CpuOptimizerBucket


class _OptimizerUpdates:
    """Private implementation fragment sharing the authoritative store state."""

    def _update_bucket(self, bucket: str | BucketLayout) -> BucketLayout:
        return self.buckets[bucket] if isinstance(bucket, str) else bucket

    def optimizer_branches_disjoint(self, bucket: BucketLayout) -> bool:
        """Prove that the CPU AdamW branch and its sibling use separate storage."""
        # Inspect the actual reduction region even when evaluating proposed
        # entry changes that have not passed step admission yet.
        source = self._bucket_gradients[bucket.id]
        generation = self._state_cache_token()
        revisions = tuple(getattr(self.entries[key].optimizer_state, "revision", None) for key in bucket.keys)
        token = (generation, revisions)
        cached = self._optimizer_branch_storage.get(bucket.id)
        if (generation is not None and None not in revisions and cached is not None
                and cached[0] is bucket and cached[1] is source and cached[2] == token):
            return cached[3]
        disjoint = self._check_optimizer_branch_storage(bucket, source)
        self._optimizer_branch_storage[bucket.id] = (bucket, source, token, disjoint)
        return disjoint

    def _check_optimizer_branch_storage(self, bucket: BucketLayout, source: Any) -> bool:
        import torch

        types = (torch.Tensor, torch.nn.Parameter)
        if type(source) not in types or source.layout != torch.strided or source.device.type == "meta":
            return False
        intervals = {}
        for region in bucket.regions:
            entry = self.entries[region.key]
            if not plain_optimizer_settings(entry.spec.optimizer):
                return False
            adamw = entry.spec.optimizer.kind == CPU_DIRECT_KIND
            gradient = source.narrow(0, region.offset_elements, region.numel) if adamw else entry.gradient
            for tensor in (gradient, entry.master, entry.backing, *entry.optimizer_state.values()):
                if type(tensor) not in types or tensor.layout != torch.strided or tensor.device.type == "meta":
                    return False
                if tensor.numel():
                    start, end = tensor_byte_interval(tensor)
                    if not start:
                        return False
                    intervals.setdefault(tensor.device, []).append((start, end, adamw))
        for spans in intervals.values():
            active_end, active_branch = 0, None
            for start, end, adamw in sorted(spans):
                if start < active_end and adamw != active_branch:
                    return False
                active_end, active_branch = max(active_end, end), adamw
        return True

    def copy_cpu_adamw_gradients(self, bucket_id: str | BucketLayout, ctx: TaskContext) -> GradientReductionTransfer:
        """D2H lane after reduction. Only this owner's selected regions cross the link."""
        bucket = self._update_bucket(bucket_id)
        if bucket.gradient_residency != "device" or bucket.host_gradient_reduction:
            raise ValueError("Gradient download requires a device-gradient bucket")
        # The reduction and retirement edges protect this persistent gradient.
        # Other buckets may concurrently run a fused CPU commit under the store lock.
        versions = set()
        for key in bucket.keys:
            entry = self.entries[key]
            self._require_owner(entry)
            self._require_cpu_components(entry)
            versions.add(entry.version)
        if len(versions) != 1:
            raise RuntimeError("CPU AdamW download has inconsistent versions")
        source = self.bucket_gradient(bucket.id)
        group = "optimizer_gradient" if self.weights.slots_configured else None
        host = self.pool.allocate({"gradient": source[:bucket.numel]}, group=group)
        packet = GradientReductionTransfer(bucket.id, versions.pop(), host, keys=bucket.keys)._for_target(self, bucket)
        self._arm_transfer_retirement(packet, ctx)
        try:
            ctx.retain(source, packet)
            target = packet.tensor
            whole = self.buckets[bucket.id]
            if bucket.keys == whole.keys:
                target.copy_(source, non_blocking=True)
            else:
                regions = {region.key: region for region in whole.regions}
                for region in bucket.regions:
                    target.narrow(0, region.offset_elements, region.numel).copy_(
                        source.narrow(0, regions[region.key].offset_elements, region.numel), non_blocking=True)
        except BaseException as error:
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

    def apply_cpu_adamw(
        self, bucket_id: str | BucketLayout | CpuOptimizerBucket, version: int, coefficient: float,
        ctx: TaskContext | None = None,
        *, gradients: GradientReductionTransfer | None = None,
    ) -> int:
        """CPU lane after acceptance, readers and any gradient DMA have completed."""
        import torch

        bucket = self.buckets[bucket_id] if isinstance(bucket_id, str) else bucket_id
        if gradients is not None:
            gradients._require_target(self, GradientReductionTransfer, bucket)
            if (gradients.bucket_id != bucket.id or gradients.version != version or gradients.keys != bucket.keys
                    or gradients.host.pool is not self.pool or gradients.host.released):
                raise RuntimeError("CPU AdamW received a stale or mismatched gradient packet")
        with self.lock, torch.no_grad():
            try:
                cpu_gradient = (isinstance(bucket, CpuOptimizerBucket) or bucket.gradient_residency == "cpu"
                                or bucket.host_gradient_reduction)
                if (gradients is None) != cpu_gradient:
                    raise ValueError("CPU AdamW gradient packet does not match the declared placement")
                if (isinstance(coefficient, bool) or not isinstance(coefficient, (float, int))
                        or not math.isfinite(coefficient) or coefficient < 0):
                    raise ValueError("Gradient coefficient must be finite and nonnegative")
                requests = []
                for region in bucket.regions:
                    entry = self.entries[region.key]
                    self._require_owner(entry)
                    self._require_cpu_components(entry)
                    if cpu_gradient != (entry.spec.gradient_residency == "cpu" or entry.spec.host_gradient_reduction):
                        raise ValueError("CPU AdamW region differs from the declared gradient placement")
                    if (entry.active_leases or version != entry.version or entry.master_version != version
                            or entry.weight.pending_version is not None
                            or (entry.spec.gradient_residency == "device" and (entry.weight.backing_version != version
                                or (entry.spec.residency.value == "resident" and entry.gpu_version != version)))):
                        raise RuntimeError("CPU AdamW commit conflicts with readers or version ordering")
                    if entry.master.shape != region.shape or entry.backing.shape != region.shape:
                        raise ValueError("CPU AdamW master and backing must match the planned region")
                    gradient = (self.optimizer_gradient(region.key) if gradients is None else gradients.tensor.narrow(
                        0, region.offset_elements, region.numel).view(region.shape))
                    requests.append((entry.master, gradient, entry.optimizer_state,
                                     resolve_optimizer_config(entry.spec.optimizer, ctx), entry.optimizer_step + 1))
                if isinstance(bucket, BucketLayout) and len({request[-1] for request in requests}) != 1:
                    raise RuntimeError("CPU AdamW bucket has inconsistent optimizer steps")
                registered = builtin_calculation(CPU_DIRECT_KIND)
                apply_cpu_adamw_(requests, coefficient, algorithm=registered.algorithm,
                                 builtin=registered.matches(), prepare=gradients is None)
                for key in bucket.keys:
                    entry = self.entries[key]
                    entry.optimizer_step += 1
                    entry.master_version = version + 1
                    # CPU-gradient publication owns its shared backing reader fence.
                    if entry.spec.gradient_residency == "device":
                        self.weights.prepare_publication(key, entry.master, version + 1)
                return version + 1
            finally:
                if gradients is not None:
                    gradients.discard()
                    self._live_cpu_transfers.pop(id(gradients), None)

    def _optimizer_math(self, boundary: Any, requests: tuple[Any, ...], *,
                        mode: str = "update", coefficient: Any = 1.0,
                        destinations: tuple[Any, ...] | list[Any] | None = None,
                        matrix_batches: tuple[tuple[int, ...], ...] = (), replicated: bool = False) -> Any:
        """Run one already-ready bucket/task segment, without owning its inputs.

        Requests are (gradient or prepared payload, state, effective config,
        update count). Callers retain owner/version checks and all commits.
        """
        if not requests:
            return ()
        replicated = replicated or boundary in self._replicated_optimizer_boundaries
        options = self._replicated_optimizer_compile_options if replicated else self._optimizer_compile_options
        # Corresponding replicas must keep their agreed calculation and artifact.
        budget = 0 if replicated else self._optimizer_matrix_batch_bytes
        if options is None:
            return eager_optimizer_math(requests, mode, coefficient, destinations, budget)

        from ..optimizers.compiled import CompiledOptimizerMath, optimizer_math_signature

        if budget and destinations is not None and not matrix_batches:
            matrix_batches = matrix_batch_chunks(requests, mode, coefficient, destinations, budget)
        specifications = tuple((algorithm, algorithm.plan(tuple(value.shape), config), config)
                               for value, state, config, step in requests
                               for algorithm in (get_optimizer(config),))
        signature = optimizer_math_signature(specifications, mode=mode)
        if matrix_batches:
            signature = (*signature, matrix_batches)
        key = boundary, mode
        cache = self._compiled_optimizer_math
        prepared = cache.get(key)
        if prepared is None or prepared[0] != signature:
            if replicated:
                raise RuntimeError("Replicated optimizer artifact is not prepared for this calculation; "
                                   "prepare at a coordinated drained boundary")
            prepared = signature, CompiledOptimizerMath(specifications, mode=mode, compile_options=options,
                                                       matrix_batches=matrix_batches)
            # Keys come from this store's declared buckets/parameters/tasks;
            # keep one specialization per boundary instead of cycling a small
            # global limit and recompiling every step of a large model.
            cache[key] = prepared
        values, states, configs, steps = zip(*requests)
        calculation = prepared[1].run_admitted if matrix_batches else prepared[1]
        return calculation(values, states, configs, steps, coefficient=coefficient, destinations=destinations)

    def apply_sliced_update(self, coefficient: float, version: int, ctx: TaskContext) -> Any:
        """Apply an accepted update to valid local fields, leaving weights for AG."""
        import torch

        with self.lock, torch.no_grad():
            plan = self.sliced_plan
            if plan is None:
                raise ValueError("Sliced updates require a sliced store")
            self._check_task_coefficient(coefficient)
            self._validate_storage_bindings()
            if (self._gradient_version != version or self._sliced_version != version
                    or any(e.active_leases or e.version != version or e.gpu_version != version
                           or e.weight.pending_version is not None or not 0 <= e.weight.backing_version <= version
                           for e in self.entries.values())):
                raise RuntimeError("Sliced update conflicts with readers or version ordering")
            parts = plan.slices(self.rank)
            requests = []
            for part in parts:
                entry = self.entries[part.key]
                # Restored weights can have advanced through no-update phases.
                if entry.master_version != version or not 0 <= entry.optimizer_step <= version:
                    raise RuntimeError(f"Stale sliced optimizer state for {part.key!r}")
                config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                requests.append((self.optimizer_gradient(part.key), entry.optimizer_state, config,
                                 entry.optimizer_step + 1))
            # Finish candidate calculation for every intersected key before
            # touching committed values. Each request keeps its own settings.
            results = tuple(self._optimizer_math(("sliced", plan.group), tuple(requests), coefficient=coefficient))
            ctx.retain(results)
            for part, request, (direction, states) in zip(parts, requests, results, strict=True):
                entry = self.entries[part.key]
                config = request[2]
                get_optimizer(config).apply_master_(entry.master, direction, config)
                for name, target in entry.optimizer_state.items():
                    target.copy_(states[name])
                entry.master_version = version + 1
                entry.optimizer_step += 1
            # Empty owners participate in AG and must advance exactly once.
            self._sliced_version = version + 1
            return self._sliced_master

    def _write_optimizer_candidates(self, boundary: tuple[str, str], requests: Any, targets: Any,
                                    packet: DeviceOptimizerState | ComponentOptimizerUpdate | CpuOptimizerUpdate,
                                    scratch: tuple[HostBatch | None, ...], *,
                                    mode: str = "update", coefficient: Any = 1.0, replicated: bool = False) -> None:
        """Write tentative outputs and retire this calculation's leases if it fails."""
        try:
            results = self._optimizer_math(boundary, tuple(requests), mode=mode,
                                           coefficient=coefficient, destinations=tuple(targets), replicated=replicated)
            for (target, state_targets), (direction, new_states) in zip(targets, results):
                if target is not direction:
                    target.copy_(direction)
                for name, value in new_states.items():
                    if state_targets[name] is not value:
                        state_targets[name].copy_(value)
        except BaseException as error:
            try:
                complete = self.device_operations.complete_external_event
                if complete is not None:
                    # The calculation lane already waited for input DMA. Never
                    # recycle a packet if completion of this stream is unknown.
                    complete(resources=(self, packet, *scratch, requests, targets))
                for batch in scratch:
                    if (batch is not None and batch.pool is not None
                            and (batch.pool is self.pool or batch.pool is self.weights.device_pool)):
                        batch.release()
                if isinstance(packet, DeviceOptimizerState):
                    if packet.buffers is not None and packet.buffers.released:
                        packet.states = {}
                else:
                    packet.consumed = True
                    if isinstance(packet, ComponentOptimizerUpdate):
                        packet.inputs = {}
                        packet.outputs = {}
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def _optimizer_bucket_recipe(self, bucket: Any) -> Any:
        """Compile transfer geometry, never values, for one stable state schema.

        Entry structure and owned state mappings provide cheap invalidation.
        Unknown mappings retain conservative field inspection. Cached region
        views belong only to persistent pool slots, never transient updates.
        """
        import torch

        entries = tuple(self.entries[key] for key in bucket.keys)
        token = self._state_cache_token()
        schema = tuple((id(entry.optimizer_state),
                        getattr(entry.optimizer_state, "revision", None)
                        if hasattr(entry.optimizer_state, "revision")
                        else tuple(entry.optimizer_state)) for entry in entries)
        signature = token, id(bucket), schema
        cache = getattr(self, "_optimizer_recipes", None)
        if cache is None or getattr(self, "_optimizer_recipe_generation", None) != token:
            cache = self._optimizer_recipes = OrderedDict()
            self._optimizer_recipe_generation = token
        cached = cache.get(bucket.id) if token is not None else None
        if cached is not None and cached.signature == signature:
            return cached
        names = tuple(sorted(set().union(*(entry.optimizer_state for entry in entries))))
        template = torch.empty(bucket.numel, dtype=torch.float32, device="meta")
        incoming = {name: template for name in names}
        outgoing = {"direction": template, **{f"state:{name}": template for name in names}}
        offset = 0
        covered = True
        for region in sorted(bucket.regions, key=lambda item: item.offset_elements):
            covered = covered and region.offset_elements == offset
            offset = region.offset_elements + region.numel
        covered = covered and offset == bucket.numel
        complete = frozenset(name for name in names if covered and all(name in entry.optimizer_state for entry in entries))
        regions = tuple((region, self.entries[region.key], tuple(self.entries[region.key].optimizer_state))
                        for region in bucket.regions)
        component_in, component_out = {}, {}
        component_copy = []
        for key, entry in zip(bucket.keys, entries):
            if entry.spec.gradient_residency == "cpu":
                component_in[f"gradient:{key}"] = entry.gradient
            if entry.spec.optimizer_state_residency == "cpu":
                component_in.update({f"state:{key}:{name}": value for name, value in entry.optimizer_state.items()})
            value = torch.empty(tuple(entry.backing.shape), dtype=torch.float32, device="meta")
            component_out[f"direction:{key}"] = value
            component_out.update({f"state:{key}:{name}": value for name in entry.optimizer_state})
            if entry.spec.master_weight_residency == "device" and not bucket.device_publication:
                component_out[f"backing:{key}"] = torch.empty(tuple(entry.backing.shape), dtype=entry.backing.dtype, device="meta")
                component_copy.append(f"backing:{key}")
            elif entry.spec.master_weight_residency == "cpu":
                component_copy.append(f"direction:{key}")
            if entry.spec.optimizer_state_residency == "cpu":
                component_copy.extend(f"state:{key}:{name}" for name in entry.optimizer_state)
        result = SimpleNamespace(signature=signature, entries=entries, names=names, incoming=incoming,
                                 outgoing=outgoing, regions=regions, complete=complete,
                                 component_in=component_in, component_out=component_out,
                                 component_copy=tuple(component_copy), view_key=object())
        if token is not None:
            cache[bucket.id] = result
            if len(cache) > 256:
                cache.popitem(last=False)
        return result

    def _optimizer_packet_views(self, batch: HostBatch, recipe: Any, *, output: bool = False) -> Any:
        def build():
            return tuple((region,
                          {name: batch.tensors[f"state:{name}" if output else name].narrow(
                              0, region.offset_elements, region.numel).view(region.shape)
                           for name in names},
                          batch.tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape)
                          if output else None)
                         for region, entry, names in recipe.regions)
        pool = batch.pool
        return (pool.cached_views(batch, (recipe.view_key, output), build)
                if pool is not None else build())

    def prepare_cpu_update(
        self, bucket_id: str | BucketLayout | CpuOptimizerBucket, coefficient: float = 1.0,
        *, ctx: TaskContext | None = None,
    ) -> CpuOptimizerUpdate:
        """Prepare a bounded owner update without mutating authoritative state."""
        import torch

        bucket = self.buckets[bucket_id] if isinstance(bucket_id, str) else bucket_id
        bucket_id = bucket.id
        work = isinstance(bucket, CpuOptimizerBucket)
        directions, states, inputs = {}, {}, {}
        versions, steps = set(), {}
        with self.lock, torch.no_grad():
            self._check_transfer_bindings(ctx)
            requests, transforms = [], []
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                self._require_cpu_components(entry)
                if entry.spec.gradient_residency != "cpu" and not entry.spec.host_gradient_reduction:
                    raise ValueError("CPU update requires a CPU reduced gradient")
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("CPU optimizer input has an unpublished version")
                versions.add(entry.version)
                steps[key] = entry.optimizer_step + 1
                config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                algorithm = get_optimizer(config)
                plan = algorithm.plan(tuple(entry.backing.shape), config)
                requests.append((self.optimizer_gradient(key), entry.optimizer_state, config, steps[key]))
                transforms.append(plan.has_cpu_transform)
            if len(versions) != 1 or (not work and len(set(steps.values())) != 1):
                raise RuntimeError("CPU optimizer bucket has inconsistent versions/steps")
            boundary = ("cpu_work" if work else "bucket", bucket_id)
            results = self._optimizer_math(boundary, tuple(requests),
                                           mode="prepare", coefficient=coefficient,
                                           replicated=work and bucket.replicated)
            for key, transform, (prepared, new_states) in zip(bucket.keys, transforms, results):
                states[key] = new_states
                if transform:
                    inputs[key] = prepared
                else:
                    directions[key] = prepared
            # Per-source and grouped transforms can run concurrently.
            separate = work and self._slot_signature is not None and GROUPED_TRANSFORM_INPUT in self._slot_signature[0]
            slot_group = GROUPED_TRANSFORM if separate else "optimizer_transform"
            host = None
            if inputs:
                group = f"{slot_group}_in" if self.weights.slots_configured else None
                host = self.pool.allocate(inputs, copy=True, group=group)
            packet = CpuOptimizerUpdate(bucket_id, versions.pop(), steps, directions, states, host, slot_group=slot_group)
            packet._for_target(self, bucket)
            if host is not None:
                self._arm_transfer_retirement(packet, ctx)
            return packet

    def load_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext) -> CpuOptimizerUpdate:
        update._require_bucket(self, CpuOptimizerUpdate)
        if update.host_input is not None:
            update.device_input = self.weights.device_pool.allocate(update.host_input.tensors,
                                                                    group=f"{update.slot_group}_in")
            for key, value in update.device_input.tensors.items():
                value.copy_(update.host_input.tensors[key], non_blocking=True)
        ctx.retain(update)
        return update

    def compute_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext, *,
                              bucket: BucketLayout | CpuOptimizerBucket | None = None) -> CpuOptimizerUpdate:
        bucket = update._require_bucket(self, CpuOptimizerUpdate, bucket)
        if update.consumed:
            raise RuntimeError("CPU optimizer candidate was already consumed")
        if update.device_input is not None:
            keys = tuple(update.device_input.tensors)
            # CPU masters already declare each direction's FP32 shape. The
            # allocator reads geometry only and gives the candidate fresh storage.
            templates = {key: self.entries[key].master for key in keys}
            update.device_output = self.weights.device_pool.allocate(templates, group=f"{update.slot_group}_out")
            requests = tuple((value, {}, resolve_optimizer_config(self.entries[key].spec.optimizer, ctx), update.steps[key])
                             for key, value in update.device_input.tensors.items())
            targets = tuple((update.device_output.tensors[key], {}) for key in keys)
            boundary = ("cpu_work" if isinstance(bucket, CpuOptimizerBucket) else "bucket", update.key)
            self._write_optimizer_candidates(boundary, requests, targets, update,
                (update.host_input, update.device_input, update.device_output), mode="finish",
                replicated=isinstance(bucket, CpuOptimizerBucket) and bucket.replicated)
        ctx.retain(update)
        return update

    def copy_cpu_transform(self, update: CpuOptimizerUpdate, ctx: TaskContext) -> CpuOptimizerUpdate:
        update._require_bucket(self, CpuOptimizerUpdate)
        if update.device_output is not None:
            update.host_output = self.pool.allocate(update.device_output.tensors, group=f"{update.slot_group}_out")
            for key, value in update.device_output.tensors.items():
                update.host_output.tensors[key].copy_(value, non_blocking=True)
        ctx.retain(update)
        return update

    def retire_cpu_transform(self, update: CpuOptimizerUpdate) -> None:
        """After output D2H, release DMA input/device slots before CPU commit."""
        update._require_bucket(self, CpuOptimizerUpdate)
        for name in ("host_input", "device_input", "device_output"):
            batch = getattr(update, name)
            if batch is not None:
                batch.release()
                setattr(update, name, None)

    def apply_cpu_update(self, update: CpuOptimizerUpdate, *, ctx: TaskContext | None = None,
                         bucket: BucketLayout | CpuOptimizerBucket | None = None) -> int:
        import torch

        with self.lock, torch.no_grad():
            bucket = update._require_bucket(self, CpuOptimizerUpdate, bucket or self.buckets[update.key])
            if update.consumed:
                raise RuntimeError("CPU optimizer update was already consumed")
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if (entry.active_leases or entry.version != update.version
                        or entry.master_version != update.version or entry.optimizer_step + 1 != update.steps[key]):
                    raise RuntimeError("CPU optimizer commit conflicts with readers/version")
            for key in bucket.keys:
                entry = self.entries[key]
                direction = (update.directions[key] if key in update.directions
                             else update.host_output.tensors[key])
                config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                get_optimizer(config).apply_master_(entry.master, direction, config)
                for name, state in entry.optimizer_state.items():
                    state.copy_(update.states[key][name])
                entry.optimizer_step = update.steps[key]
                entry.master_version = update.version + 1
                if entry.spec.host_gradient_reduction:
                    self.weights.prepare_publication(key, entry.master, update.version + 1)
            # Shared backing is deliberately untouched until every local
            # replica has finished reading its old weights (host publication).
            update.discard()
            self._live_cpu_transfers.pop(id(update), None)
            return update.version + 1

    def abort_cpu_optimizer_work(self, bindings: Any, backend: Any, *, globally_rejected: bool = False) -> None:
        """Retire speculative slots only after submitted work has drained."""
        if callable(getattr(backend, "retire_on_close", None)):
            # Global acceptance has reached the same fail-stop decision on every
            # rank. Close can now drain speculative transfers before returning.
            close = getattr(backend, "close", None)
            if (globally_rejected and self._slot_signature is not None
                    and "optimizer_gradient" in self._slot_signature[0]
                    and callable(getattr(backend, "release_execution", None)) and callable(close)):
                close()
            return
        with self.lock:
            # A submitted CPU prepare may still be queued when its sibling
            # fails. Prevent it from acquiring a lease after this inventory.
            self._aborted_transfer_bindings = weakref.ref(bindings)
            packets = tuple(packet for owner, packet in self._live_cpu_transfers.values() if owner is bindings)
        if packets:
            backend.close()
            with self.lock:
                for packet in packets:
                    packet.discard()
                    self._live_cpu_transfers.pop(id(packet), None)

    def stage_component_update(self, bucket_id: str, coefficient: float = 1.0) -> ComponentOptimizerUpdate:
        """CPU task: stage only CPU-resident optimizer inputs after reduction."""
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (float, int))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError("Gradient coefficient must be finite and nonnegative")
        with self.lock:
            bucket = self.buckets[bucket_id]
            recipe = self._optimizer_bucket_recipe(bucket)
            entries = recipe.entries
            templates, versions, steps = recipe.component_in, set(), set()
            for entry in entries:
                self._require_owner(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("Finish publication before staging another component update")
                key = entry.spec.key
                versions.add(entry.version)
                steps.add(entry.optimizer_step + 1)
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("Component bucket members must have matching versions and optimizer steps")
            host = (self.pool.allocate(templates, copy=True,
                    group="component_in" if self.weights.slots_configured else None) if templates else None)
            packet = ComponentOptimizerUpdate(bucket_id, versions.pop(), steps.pop(), float(coefficient), host)
            return packet._for_target(self, bucket)

    def _component_device_buffers(self, templates: Mapping[str, Any], group: str) -> tuple[HostBatch | None, dict[str, Any]]:
        import torch

        if self.weights.device_pool is not None:
            batch = self.weights.device_pool.allocate(templates, group=group)
            return batch, dict(batch.tensors)
        return None, {name: torch.empty(tuple(value.shape), dtype=value.dtype, device=self.device)
                      for name, value in templates.items()}

    def load_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """H2D task: copy CPU inputs; device authoritative states stay in place."""
        update._require_bucket(self, ComponentOptimizerUpdate)
        if update.loaded or update.consumed:
            raise RuntimeError("Component inputs were already loaded or consumed")
        if update.host_input is not None:
            update.device_input, update.inputs = self._component_device_buffers(
                update.host_input.tensors, "component_in")
            for name, tensor in update.inputs.items():
                tensor.copy_(update.host_input.tensors[name], non_blocking=True)
        update.loaded = True
        ctx.retain(update)
        return update

    def compute_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """Optimizer task: create candidates without changing authoritative state."""
        import torch

        if not update.loaded or update.computed or update.consumed:
            raise RuntimeError("Component update requires fresh loaded inputs")
        bucket = update._require_bucket(self, ComponentOptimizerUpdate, self.buckets[update.key])
        recipe = self._optimizer_bucket_recipe(bucket)
        update.device_output, update.outputs = self._component_device_buffers(recipe.component_out, "component_out")
        with torch.no_grad():
            requests, targets = [], []
            for key in bucket.keys:
                entry = self.entries[key]
                if update.version != entry.version or update.step != entry.optimizer_step + 1:
                    raise RuntimeError("Component optimizer inputs have a stale version")
                gradient = (update.inputs[f"gradient:{key}"] if entry.spec.gradient_residency == "cpu"
                            else entry.gradient)
                # Apply clipping in FP32; never write it back to BF16 storage.
                config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                states = (entry.optimizer_state if entry.spec.optimizer_state_residency == "device"
                          else {name: update.inputs[f"state:{key}:{name}"] for name in entry.optimizer_state})
                requests.append((gradient, states, config, update.step))
                targets.append((update.outputs[f"direction:{key}"],
                                {name: update.outputs[f"state:{key}:{name}"] for name in entry.optimizer_state}))
            self._write_optimizer_candidates(("bucket", update.key), requests, targets, update,
                (update.host_input, update.device_input, update.device_output), coefficient=update.coefficient)
        update.computed = True
        ctx.retain(update)
        return update

    def _validate_component_commit(self, update: ComponentOptimizerUpdate) -> BucketLayout:
        bucket = update._require_bucket(self, ComponentOptimizerUpdate, self.buckets[update.key])
        if not update.computed or update.consumed:
            raise RuntimeError("Component commit requires an unconsumed candidate update")
        for key in bucket.keys:
            entry = self.entries[key]
            self._require_owner(entry)
            if (entry.active_leases or update.version != entry.version
                    or entry.master_version != entry.version or update.step != entry.optimizer_step + 1
                    or (entry.gpu_version if bucket.device_publication
                        else entry.weight.backing_version) != entry.version
                    or not 0 <= entry.weight.backing_version <= entry.version
                    or entry.weight.pending_version is not None):
                raise RuntimeError("Component update conflicts with readers or version ordering")
        return bucket

    def commit_component_device(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """Optimizer task after acceptance/readers: commit only device components.

        Version counters advance later, after these kernels and the required
        D2H copies have actually completed and CPU components have committed.
        """
        import torch

        with self.lock, torch.no_grad():
            bucket = self._validate_component_commit(update)
            if update.device_committed:
                raise RuntimeError("Device components were already committed")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.spec.master_weight_residency == "device":
                    config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                    get_optimizer(config).apply_master_(entry.master, update.outputs[f"direction:{key}"], config)
                    if not bucket.device_publication:
                        update.outputs[f"backing:{key}"].copy_(entry.master)
                if entry.spec.optimizer_state_residency == "device":
                    for name, target in entry.optimizer_state.items():
                        target.copy_(update.outputs[f"state:{key}:{name}"])
            update.device_committed = True
        ctx.retain(update)
        return update

    def copy_component_update(self, update: ComponentOptimizerUpdate, ctx: TaskContext) -> ComponentOptimizerUpdate:
        """D2H task: copy CPU components and any host publication payload."""
        bucket = update._require_bucket(self, ComponentOptimizerUpdate, self.buckets[update.key])
        if not update.device_committed or update.copied or update.consumed:
            raise RuntimeError("Component output copy requires a fresh device commit")
        recipe = self._optimizer_bucket_recipe(bucket)
        templates = {name: update.outputs[name] for name in recipe.component_copy}
        update.host_output = (self.pool.allocate(
            templates, group="component_out" if self.weights.slots_configured else None) if templates else None)
        for name, value in templates.items():
            update.host_output.tensors[name].copy_(value, non_blocking=True)
        update.copied = True
        ctx.retain(update)
        return update

    def apply_component_update(self, update: ComponentOptimizerUpdate, *, ctx: TaskContext | None = None) -> int:
        """CPU task after device/DMA completion: finish the accepted update."""
        import torch

        with self.lock, torch.no_grad():
            bucket = self._validate_component_commit(update)
            copied_names = self._optimizer_bucket_recipe(bucket).component_copy
            if not update.device_committed or (copied_names and (
                    not update.copied or update.host_output is None or update.host_output.released)):
                raise RuntimeError("Component commit requires completed host output")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.spec.master_weight_residency == "cpu":
                    config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                    get_optimizer(config).apply_master_(entry.master, update.host_output.tensors[f"direction:{key}"], config)
                if entry.spec.optimizer_state_residency == "cpu":
                    for name, target in entry.optimizer_state.items():
                        target.copy_(update.host_output.tensors[f"state:{key}:{name}"])
                entry.master_version = update.version + 1
                entry.optimizer_step = update.step
                if bucket.gradient_residency != "cpu" and not bucket.device_publication:
                    value = (entry.master if entry.spec.master_weight_residency == "cpu"
                             else update.host_output.tensors[f"backing:{key}"])
                    self.weights.prepare_publication(key, value, update.version + 1)
            if bucket.gradient_residency == "cpu" and bucket.master_weight_residency == "device":
                if bucket.id in self._cpu_publication_mirrors:
                    raise RuntimeError("A CPU publication mirror is already pending")
                # Shared backing must wait for every local rank's reader fence.
                self._cpu_publication_mirrors[bucket.id] = update.version + 1, update.host_output
                update.host_output = None
            for name in ("host_input", "device_input", "device_output", "host_output"):
                batch = getattr(update, name)
                if batch is not None:
                    batch.release()
                    setattr(update, name, None)
            update.inputs.clear()
            update.outputs.clear()
            update.consumed = True
            return update.version + 1

    def stage_optimizer(self, key: str) -> OptimizerStaging:
        """CPU task: stage owner states only, never authoritative master weights."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            self._require_cpu_components(entry)
            if entry.master_version != entry.version:
                raise RuntimeError("Finish weight publication before staging another optimizer step")
            return OptimizerStaging(
                key, entry.version, entry.optimizer_step + 1,
                self.pool.allocate(entry.optimizer_state, copy=True),
            )._for_target(self, key)

    def load_optimizer(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        staging._require_target(self, OptimizerStaging, staging.key)
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        states = {
            name: tensor.to(self.device, non_blocking=True, copy=True)
            for name, tensor in staging.host.tensors.items()
        }
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, states)._for_target(self, staging.key)
        ctx.retain(staging, result)
        return result

    def compute_update(self, key: str, loaded: DeviceOptimizerState, ctx: TaskContext) -> DeviceUpdate:
        loaded._require_target(self, DeviceOptimizerState, key)
        entry = self.entries[key]
        self._require_owner(entry)
        if loaded.key != key or loaded.version != entry.version:
            raise RuntimeError("Optimizer state does not match parameter/version")
        config = resolve_optimizer_config(entry.spec.optimizer, ctx)
        if getattr(self, "_optimizer_compile_options", None) is None:
            direction, states = get_optimizer(config).update_direction(
                entry.gradient, loaded.states, config, loaded.step)
        else:
            (direction, states), = self._optimizer_math(("parameter", key),
                ((entry.gradient, loaded.states, config, loaded.step),))
        result = DeviceUpdate(key, loaded.version, loaded.step, direction, states)._from_loaded(self, loaded)
        ctx.retain(loaded, result, entry.gradient)
        return result

    def copy_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        """D2H task. Returned host buffers must not be read until event completion."""
        update._require_target(self, DeviceUpdate, update.key)
        templates = {"direction": update.direction, **{f"state:{k}": v for k, v in update.states.items()}}
        host = self.pool.allocate(templates)
        for key, tensor in templates.items():
            host.tensors[key].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host)._for_target(self, update.key)
        ctx.retain(update, result)
        return result

    def apply_update(
        self, update: HostUpdate, *, commit: bool = True, ctx: TaskContext | None = None,
    ) -> int:
        """CPU task after D2H and global finite/clip decision. Commits once.

        Clip reduced gradients before compute_update. ``commit=False`` discards
        the tentative update without changing optimizer or parameter versions.
        """
        import torch

        with self.lock, torch.no_grad():
            update._require_target(self, HostUpdate, update.key)
            if update.consumed or update.host.released:
                raise RuntimeError("Update has already been consumed")
            entry = self.entries[update.key]
            self._require_owner(entry)
            if entry.active_leases:
                raise RuntimeError("Cannot update a parameter while old-version leases are active")
            if (update.version != entry.version or update.step != entry.optimizer_step + 1
                    or entry.master_version != entry.version or entry.weight.backing_version != entry.version
                    or entry.weight.pending_version is not None):
                raise RuntimeError("Stale or out-of-order optimizer update")
            if commit:
                config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                get_optimizer(config).apply_master_(entry.master, update.host.tensors["direction"], config)
                for name, state in entry.optimizer_state.items():
                    state.copy_(update.host.tensors[f"state:{name}"])
                entry.optimizer_step = update.step
                entry.master_version = update.version + 1
                self.weights.prepare_publication(update.key, entry.master, entry.master_version)
            update.consumed = True
            update.host.release()
            return entry.master_version if commit else entry.version

    def stage_optimizer_bucket(self, bucket_id: str | BucketLayout, *, ctx: TaskContext | None = None) -> OptimizerStaging:
        """Stage owner state into a reusable flat packet, preserving unit shapes."""
        import torch

        with self.lock:
            self._check_transfer_bindings(ctx)
            bucket = self._update_bucket(bucket_id)
            bucket_id = bucket.id
            entries = [self.entries[key] for key in bucket.keys]
            for entry in entries:
                self._require_owner(entry)
                self._require_cpu_components(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("Finish publication before staging another bucket update")
            versions = {entry.version for entry in entries}
            steps = {entry.optimizer_step for entry in entries}
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("Bucket members must have matching versions and optimizer steps")
            recipe = self._optimizer_bucket_recipe(bucket)
            # Only schema holes require initialization; complete fields are overwritten.
            host = self.pool.allocate(recipe.incoming,
                                      group="optimizer_in" if self.weights.slots_configured else None)
            try:
                for name, tensor in host.tensors.items():
                    if name not in recipe.complete:
                        tensor.zero_()
                for region, targets, _ in self._optimizer_packet_views(host, recipe):
                    for name, target in targets.items():
                        target.copy_(self.entries[region.key].optimizer_state[name])
                staging = OptimizerStaging(bucket_id, next(iter(versions)), next(iter(steps)) + 1, host)
                staging._for_target(self, bucket)
                if ctx is not None:
                    retirement = BucketUpdateRetirement([host.release])
                    if self._arm_transfer_retirement(retirement, ctx):
                        staging.retirement = retirement
                return staging
            except BaseException:
                host.release()
                raise

    def load_optimizer_bucket(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        bucket = staging._require_bucket(self, OptimizerStaging)
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, {}, retirement=staging.retirement)
        result._for_target(self, bucket)
        if result.retirement is not None:
            result.retirement.releases.append(result.release)
        if self.weights.device_pool is not None:
            result.buffers = self.weights.device_pool.allocate(staging.host.tensors, group="optimizer_in")
            result.states = dict(result.buffers.tensors)
            for name, tensor in result.states.items():
                tensor.copy_(staging.host.tensors[name], non_blocking=True)
        else:
            for name, tensor in staging.host.tensors.items():
                result.states[name] = tensor.to(self.device, non_blocking=True, copy=True)
        ctx.retain(staging, result)
        return result

    def compute_bucket_update(
        self, bucket_id: str | BucketLayout, loaded: DeviceOptimizerState, ctx: TaskContext, *, coefficient: Any = 1.0,
    ) -> DeviceUpdate:
        import torch

        bucket = self._update_bucket(bucket_id)
        bucket_id = bucket.id
        loaded._require_bucket(self, DeviceOptimizerState, bucket)
        recipe = self._optimizer_bucket_recipe(bucket)
        if loaded.states.keys() != set(recipe.names):
            raise ValueError("Optimizer packet fields differ from the bucket state schema")
        templates = recipe.outgoing
        result = DeviceUpdate(bucket_id, loaded.version, loaded.step, None, {}, retirement=loaded.retirement)
        result._from_loaded(self, loaded)
        if result.retirement is not None:
            result.retirement.releases.append(result.release)
        if self.weights.device_pool is not None:
            result.buffers = self.weights.device_pool.allocate(templates, group="optimizer_out")
            tensors = result.buffers.tensors
        else:
            tensors = {name: torch.empty_like(template, device=self.device) for name, template in templates.items()}
        states = {name: tensors[f"state:{name}"] for name in loaded.states}
        result.direction, result.states = tensors["direction"], states
        # The generic phase runner returns every input state. Custom overrides
        # may return partial state, so preserve their deterministic zero holes.
        complete = recipe.complete if all(
            getattr(get_optimizer(entry.spec.optimizer).update_direction, "__func__", None)
            is Optimizer.update_direction for entry in recipe.entries) else frozenset()
        for name, tensor in states.items():
            if name not in complete:
                tensor.zero_()
        requests, targets = [], []
        for region in bucket.regions:
            entry = self.entries[region.key]
            self._require_owner(entry)
            if loaded.version != entry.version or loaded.step != entry.optimizer_step + 1:
                raise RuntimeError("Optimizer state does not match parameter/version")
            inputs = {name: loaded.states[name].narrow(0, region.offset_elements, region.numel).view(region.shape)
                      for name in entry.optimizer_state}
            # Every optimizer sees the original complete optimization unit.
            config = resolve_optimizer_config(entry.spec.optimizer, ctx)
            requests.append((entry.gradient, inputs, config, loaded.step))
            targets.append((tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape),
                            {name: states[name].narrow(0, region.offset_elements, region.numel).view(region.shape)
                             for name in entry.optimizer_state}))
        self._write_optimizer_candidates(("bucket", bucket_id), requests, targets, loaded,
                                         (loaded.buffers, result.buffers), coefficient=coefficient)
        ctx.retain(loaded, result)
        return result

    def copy_bucket_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        bucket = update._require_bucket(self, DeviceUpdate)
        templates = {"direction": update.direction, **{f"state:{name}": tensor for name, tensor in update.states.items()}}
        host = self.pool.allocate(templates, group="optimizer_out" if self.weights.slots_configured else None)
        if update.retirement is not None:
            update.retirement.releases.append(host.release)
        for name, tensor in templates.items():
            host.tensors[name].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host, retirement=update.retirement)
        result._for_target(self, bucket)
        ctx.retain(update, result)
        return result

    def release_bucket_update(self, update: DeviceUpdate, loaded: DeviceOptimizerState) -> None:
        """CPU retirement after the optimizer and its output DMA have completed."""
        update._require_owner(self)
        if type(update) is not DeviceUpdate or update._loaded() is not loaded:
            raise RuntimeError("Bucket update must retire its original optimizer input")
        update.release()
        loaded.release()

    def apply_bucket_update(
        self, update: HostUpdate, *, commit: bool = True, ctx: TaskContext | None = None,
        bucket: BucketLayout | None = None,
    ) -> int:
        import torch

        with self.lock, torch.no_grad():
            bucket = update._require_bucket(self, HostUpdate, bucket or self.buckets[update.key])
            if update.consumed or update.host.released:
                raise RuntimeError("Bucket update has already been consumed")
            for key in bucket.keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if (entry.active_leases or update.version != entry.version
                        or update.step != entry.optimizer_step + 1 or entry.master_version != entry.version
                        or entry.weight.backing_version != entry.version or entry.weight.pending_version is not None):
                    raise RuntimeError("Bucket update conflicts with readers or version ordering")
            if commit:
                for region in bucket.regions:
                    entry = self.entries[region.key]
                    config = resolve_optimizer_config(entry.spec.optimizer, ctx)
                    direction = update.host.tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape)
                    get_optimizer(config).apply_master_(entry.master, direction, config)
                    for name, state in entry.optimizer_state.items():
                        state.copy_(update.host.tensors[f"state:{name}"].narrow(
                            0, region.offset_elements, region.numel).view(region.shape))
                    entry.optimizer_step = update.step
                    entry.master_version = update.version + 1
                    self.weights.prepare_publication(region.key, entry.master, entry.master_version)
            update.host.release()
            update.consumed = True
            if update.retirement is not None:
                update.retirement.disarm()
                self._live_cpu_transfers.pop(id(update.retirement), None)
            return update.version + int(commit)

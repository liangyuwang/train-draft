"""Training state composed with the shared weight-transfer runtime.

Gradient buffers, owner FP32 masters, optimizer states and checkpoint semantics
live here. WeightStore owns compute-weight copies, transfer leases and published
versions; it can be used without constructing any of this training state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Iterable, Mapping, Sequence

from ..core import TaskContext
from ..core.layout import BucketLayout, BucketLayoutPlan, ParameterRegion
from ..runtime.memory import HostBatch, PinnedPool
from ..runtime.weights import (
    DEFAULT_MAX_PINNED_BYTES, HostPublication, PublicationStaging, Residency, WeightEntry, WeightLease,
    WeightSpec, WeightStaging, WeightStore,
)
from .buffers import buffer_slot_bytes, buffer_slot_layouts
from .optim import OptimizerConfig, initial_state, update_direction


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    owner_rank: int = 0
    residency: Residency = Residency.RESIDENT
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    dtype: str = "bfloat16"

    def __post_init__(self) -> None:
        WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)
        if not isinstance(self.optimizer, OptimizerConfig):
            raise TypeError("optimizer must be an OptimizerConfig")

    def weight_spec(self) -> WeightSpec:
        return WeightSpec(self.key, self.owner_rank, self.residency, self.dtype)


@dataclass
class ParameterEntry:
    """Training state with an explicit view of its shared weight entry."""

    spec: ParameterSpec
    weight: WeightEntry
    gradient: Any
    master: Any = None
    optimizer_state: dict[str, Any] = field(default_factory=dict)
    optimizer_step: int = 0
    master_version: int = 0

    @property
    def backing(self) -> Any:
        return self.weight.backing

    @backing.setter
    def backing(self, value: Any) -> None:
        self.weight.backing = value

    @property
    def version(self) -> int:
        return self.weight.version

    @version.setter
    def version(self, value: int) -> None:
        self.weight.version = value

    @property
    def gpu_version(self) -> int:
        return self.weight.gpu_version

    @gpu_version.setter
    def gpu_version(self, value: int) -> None:
        self.weight.gpu_version = value

    @property
    def gpu_weight(self) -> Any:
        return self.weight.gpu_weight

    @gpu_weight.setter
    def gpu_weight(self, value: Any) -> None:
        self.weight.gpu_weight = value

    @property
    def active_leases(self) -> int:
        return self.weight.active_leases

    @active_leases.setter
    def active_leases(self, value: int) -> None:
        self.weight.active_leases = value


@dataclass
class OptimizerStaging:
    key: str
    version: int
    step: int
    host: HostBatch

    def release(self) -> None:
        self.host.release()


@dataclass
class DeviceOptimizerState:
    key: str
    version: int
    step: int
    states: dict[str, Any]
    buffers: HostBatch | None = None

    def release(self) -> None:
        """CPU cleanup after the optimizer kernel no longer uses these states."""
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()


@dataclass
class DeviceUpdate:
    key: str
    version: int
    step: int
    direction: Any
    states: dict[str, Any]
    buffers: HostBatch | None = None

    def release(self) -> None:
        """CPU cleanup after D2H copies finish."""
        self.direction = None
        self.states.clear()
        if self.buffers is not None:
            self.buffers.release()


@dataclass
class HostUpdate:
    key: str
    version: int
    step: int
    host: HostBatch
    consumed: bool = False


class ParameterStore:
    """One rank's training state, with weights delegated to WeightStore.

    Owner ranks are global ranks. Every replica must register the same initial
    value or explicitly synchronize before training. Only owners allocate FP32
    master parameters and optimizer state. Every local parameter has an FP32
    device gradient buffer, independent of its compute-weight residency.
    """

    def __init__(self, device: Any = "cuda", rank: int = 0, max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES) -> None:
        self.weights = WeightStore(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        self.entries: dict[str, ParameterEntry] = {}
        self.layout_plan: BucketLayoutPlan | None = None
        self.buckets: dict[str, BucketLayout] = {}
        self.bucket_order: tuple[str, ...] = ()
        self.arenas: dict[str, Any] = {}
        self._bucket_backings: dict[str, Any] = {}
        self._bucket_gradients: dict[str, Any] = {}
        self._bucket_residents: dict[str, Any] = {}
        self._publication_buffers: dict[str, HostBatch] = {}
        self._slot_signature: Any = None

    @classmethod
    def from_plan(
        cls, plan: BucketLayoutPlan, parameter_specs: Mapping[str, ParameterSpec],
        initial_values: Mapping[str, Any], *, device: Any = "cuda", rank: int = 0,
        max_pinned_bytes: int = DEFAULT_MAX_PINNED_BYTES,
    ) -> ParameterStore:
        """Allocate final arenas once; the plan is authoritative for ownership.

        Initial FP32 masters are copied from the original CPU values, never
        reconstructed from rounded compute backing. Nonlocal values are ignored.
        """
        import torch

        if not isinstance(plan, BucketLayoutPlan):
            raise TypeError("plan must be a BucketLayoutPlan")
        store = cls(device=device, rank=rank, max_pinned_bytes=max_pinned_bytes)
        local_buffers = tuple(plan.buffers_for_rank(rank))
        local_keys = {region.key for buffer in local_buffers if buffer.kind == "backing"
                      for region in buffer.regions}
        if local_keys - parameter_specs.keys() or local_keys - initial_values.keys():
            raise ValueError("Every local planned parameter needs a specification and initial value")
        specs: dict[str, ParameterSpec] = {}
        declared_parameters = {parameter.key: parameter for parameter in plan.parameters}
        for key in local_keys:
            spec, initial = parameter_specs[key], initial_values[key]
            bucket = plan.bucket_for_parameter(key)
            _, region = plan.region(key, "backing")
            if not isinstance(spec, ParameterSpec) or spec.key != key:
                raise ValueError("Parameter specification identity differs from its map key")
            if (not isinstance(initial, torch.Tensor) or initial.device.type != "cpu"
                    or not initial.is_floating_point() or tuple(initial.shape) != region.shape):
                raise ValueError(f"Initial value must be a matching floating CPU tensor: {key}")
            if spec.dtype != bucket.dtype or spec.residency.value != bucket.residency:
                raise ValueError(f"Parameter dtype/residency differs from the layout: {key}")
            if spec.optimizer.kind == "muon" and initial.ndim < 2:
                raise ValueError("Muon parameters must consist of complete matrices")
            expected_states = ({"momentum"} if spec.optimizer.kind == "muon"
                               else {"first_moment", "second_moment"})
            declared = declared_parameters[key]
            if set(declared.state_names) != expected_states:
                raise ValueError(f"Optimizer state schema differs from the layout: {key}")
            specs[key] = replace(spec, owner_rank=bucket.owner_rank)
        with torch.no_grad():
            for buffer in local_buffers:
                where = store.device if buffer.kind in {"gradient", "resident"} else "cpu"
                store.arenas[buffer.id] = torch.empty(buffer.numel, dtype=getattr(torch, buffer.dtype), device=where)
                if buffer.kind in {"gradient", "state"}:
                    store.arenas[buffer.id].zero_()

            def view(key: str, kind: str, state_name: str | None = None) -> Any:
                buffer, region = plan.region(key, kind, state_name)
                return store.arenas[buffer.id].narrow(0, region.offset_elements, region.numel).view(region.shape)

            for key in (key for key in plan.parameter_order if key in local_keys):
                spec, initial = specs[key], initial_values[key]
                backing = view(key, "backing")
                backing.copy_(initial)
                resident = view(key, "resident") if spec.residency is Residency.RESIDENT else None
                if resident is not None:
                    resident.copy_(backing)
                weight = WeightEntry(spec.weight_spec(), backing, gpu_weight=resident)
                master, states = None, {}
                if spec.owner_rank == rank:
                    master = view(key, "master")
                    master.copy_(initial)
                    names = ("momentum",) if spec.optimizer.kind == "muon" else ("first_moment", "second_moment")
                    states = {name: view(key, "state", name) for name in names}
                store.weights.entries[key] = weight
                store.entries[key] = ParameterEntry(spec, weight, view(key, "gradient"), master, states)
            for bucket in plan.buckets:
                if not set(bucket.keys).issubset(local_keys):
                    continue
                store.buckets[bucket.id] = bucket
                for kind, target in (("backing", store._bucket_backings),
                                     ("gradient", store._bucket_gradients),
                                     ("resident", store._bucket_residents)):
                    if kind == "resident" and bucket.residency != Residency.RESIDENT.value:
                        continue
                    buffer, first = plan.region(bucket.keys[0], kind)
                    for relative in bucket.regions:
                        other_buffer, absolute = plan.region(relative.key, kind)
                        if other_buffer.id != buffer.id or absolute.offset_elements != first.offset_elements + relative.offset_elements:
                            raise ValueError("Bucket parameters must occupy one contiguous arena range")
                    target[bucket.id] = store.arenas[buffer.id].narrow(0, first.offset_elements, bucket.numel)
        store.layout_plan = plan
        store.bucket_order = tuple(store.buckets)
        return store

    @property
    def device(self) -> Any:
        return self.weights.device

    @property
    def rank(self) -> int:
        return self.weights.rank

    @property
    def pool(self) -> PinnedPool:
        return self.weights.pool

    @property
    def lock(self) -> Any:
        # One lock protects both training mutations and weight publication.
        return self.weights.lock

    def register(self, spec: ParameterSpec, initial: Any) -> ParameterEntry:
        import torch

        with self.lock, torch.no_grad():
            if self.layout_plan is not None or self._slot_signature is not None:
                raise RuntimeError("Registration is closed after layout or slot configuration")
            if not isinstance(spec, ParameterSpec):
                raise TypeError("spec must be a ParameterSpec")
            if spec.key in self.entries or spec.key in self.weights.entries:
                raise ValueError(f"Duplicate parameter identity: {spec.key}")
            if not isinstance(initial, torch.Tensor) or initial.device.type != "cpu" or not initial.is_floating_point():
                raise ValueError("Register floating CPU tensors before GPU execution starts")
            if initial.numel() == 0:
                raise ValueError("Empty parameters are unsupported")
            if spec.optimizer.kind == "muon" and initial.ndim < 2:
                raise ValueError("Muon parameters must consist of complete matrices")
            master = initial.detach().float().clone() if self.rank == spec.owner_rank else None
            gradient = torch.zeros(initial.shape, dtype=torch.float32, device=self.device)
            optimizer_state = initial_state(master, spec.optimizer) if master is not None else {}
            # Allocate training tensors before publishing the weight entry, so
            # a failed allocation cannot leave a half-registered parameter.
            weight = self.weights.register(spec.weight_spec(), initial)
            entry = ParameterEntry(spec, weight, gradient, master, optimizer_state)
            self.entries[spec.key] = entry
            region = ParameterRegion(spec.key, 0, initial.numel(), tuple(initial.shape))
            self.buckets[spec.key] = BucketLayout(
                id=spec.key, keys=(spec.key,), group=f"local/{self.rank}", stage=0,
                owner_rank=spec.owner_rank, dtype=spec.dtype, residency=spec.residency.value,
                numel=initial.numel(), regions=(region,),
            )
            self._bucket_backings[spec.key] = weight.backing.view(-1)
            self._bucket_gradients[spec.key] = gradient.view(-1)
            if weight.gpu_weight is not None:
                self._bucket_residents[spec.key] = weight.gpu_weight.view(-1)
            self.bucket_order = tuple(self.buckets)
            return entry

    def bind_bucket_groups(self, parameter_groups: Mapping[str, str]) -> None:
        """Bind legacy singleton buckets; planned groups cannot be changed."""
        with self.lock:
            for bucket_id, bucket in tuple(self.buckets.items()):
                groups = {parameter_groups[key] for key in bucket.keys if key in parameter_groups}
                if not groups:
                    continue
                if len(groups) != 1:
                    raise ValueError("A bucket cannot span different replica groups")
                group = next(iter(groups))
                if self.layout_plan is not None and group != bucket.group:
                    raise ValueError("Runtime replica group differs from the planned bucket")
                if self.layout_plan is None:
                    self.buckets[bucket_id] = replace(bucket, group=group)

    def bucket_gradient(self, bucket_id: str) -> Any:
        """Return the persistent flat gradient view; never pack a temporary."""
        return self._bucket_gradients[bucket_id]

    def _slot_layouts(
        self, prefetch_depth: int, optimizer_window: int,
        invocation_keys: Sequence[Sequence[str]], *, retained_keys: Sequence[str] = (),
    ) -> tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]:
        parameters = {
            key: (entry.backing.numel(), entry.spec.dtype, entry.spec.residency.value,
                  tuple(entry.optimizer_state))
            for key, entry in self.entries.items()
        }
        return buffer_slot_layouts(parameters, tuple(self.buckets.values()), self.rank,
                                   prefetch_depth, optimizer_window, invocation_keys,
                                   retained_keys=retained_keys)

    @staticmethod
    def _slot_bytes(layouts: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
        return buffer_slot_bytes(layouts)

    def required_staging_bytes(
        self, prefetch_depth: int, optimizer_window: int, *,
        invocation_keys: Sequence[Sequence[str]] = (), retained_keys: Sequence[str] = (),
    ) -> int:
        host, _ = self._slot_layouts(prefetch_depth, optimizer_window, invocation_keys,
                                   retained_keys=retained_keys)
        return self._slot_bytes(host)

    def configure_slots(
        self, prefetch_depth: int, optimizer_window: int, *,
        invocation_keys: Sequence[Sequence[str]] = (), retained_keys: Sequence[str] = (),
    ) -> None:
        """Prewarm bounded transfer slots before execution, including CPU fallback.

        Persistent gradients/resident weights and optimizer kernel workspaces
        are additional device memory; these slots do not bound total GPU peak.
        """
        if isinstance(retained_keys, (str, bytes)):
            raise ValueError("Retained weight keys must be a sequence of parameter keys")
        retained_keys = tuple(dict.fromkeys(retained_keys))
        host, device = self._slot_layouts(prefetch_depth, optimizer_window, invocation_keys,
                                        retained_keys=retained_keys)
        signature = (host, device, retained_keys)
        with self.lock:
            self.weights.require_drained()
            if self._slot_signature is not None:
                if self._slot_signature != signature:
                    raise ValueError("Rebuild the store to change preallocated slot windows")
                return
            if self._slot_bytes(host) > self.pool.capacity_bytes:
                raise ValueError("Pinned staging budget is smaller than the preallocated slot layout")
            for group, (capacities, count) in host.items():
                self.pool.prepare(group, capacities, count)
            self.weights.device_pool = PinnedPool(max(1, self._slot_bytes(device)), pin=False, device=self.device)
            for group, (capacities, count) in device.items():
                self.weights.device_pool.prepare(group, capacities, count)
            self.weights.configure_retained_weights(retained_keys)
            self.weights.slots_configured = True
            self._slot_signature = signature

    def begin_step(self, version: int) -> None:
        """Call on the compute lane before gradient writes for this step."""
        with self.lock:
            self.weights.require_version(version)
            if any(entry.master is not None and entry.master_version != version
                   for entry in self.entries.values()):
                raise RuntimeError("Cannot begin a step with an unpublished master version")
            for entry in self.entries.values():
                entry.gradient.zero_()

    def parameter_version(self, key: str) -> int:
        """GradientSink protocol: version consumed by a recomputed block."""
        return self.entries[key].version

    def gradient(self, key: str) -> Any:
        return self.entries[key].gradient

    def accumulate(self, key: str, gradient: Any) -> None:
        if gradient is not None:
            self.entries[key].gradient.add_(gradient.detach().float())

    def stage_weights(self, keys: Iterable[str], version: int) -> WeightStaging:
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            for key in keys:
                entry = self.entries[key]
                if entry.master is not None and entry.master_version != version:
                    raise RuntimeError(f"Cannot read {key} while a new publication is pending")
            return self.weights.stage_weights(keys, version)

    def load_weights(self, staging: WeightStaging, ctx: TaskContext) -> WeightLease:
        return self.weights.load_weights(staging, ctx)

    def release_weights(self, lease: WeightLease) -> None:
        self.weights.release_weights(lease)

    def stage_retained_weights(self, version: int) -> WeightStaging:
        with self.lock:
            for key in self.weights.retained_keys:
                entry = self.entries[key]
                if entry.master is not None and entry.master_version != version:
                    raise RuntimeError("Cannot cache a weight while a new publication is pending")
            return self.weights.stage_retained_weights(version)

    def load_retained_weights(self, staging: WeightStaging, ctx: TaskContext) -> None:
        self.weights.load_retained_weights(staging, ctx)

    def release_retained_weights(self) -> None:
        self.weights.release_retained_weights()

    def stage_optimizer(self, key: str) -> OptimizerStaging:
        """CPU task: stage owner states only, never authoritative master weights."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if entry.master_version != entry.version:
                raise RuntimeError("Finish weight publication before staging another optimizer step")
            return OptimizerStaging(
                key, entry.version, entry.optimizer_step + 1,
                self.pool.allocate(entry.optimizer_state, copy=True),
            )

    def load_optimizer(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        states = {
            name: tensor.to(self.device, non_blocking=True, copy=True)
            for name, tensor in staging.host.tensors.items()
        }
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, states)
        ctx.retain(staging, result)
        return result

    def compute_update(self, key: str, loaded: DeviceOptimizerState, ctx: TaskContext) -> DeviceUpdate:
        entry = self.entries[key]
        self._require_owner(entry)
        if loaded.key != key or loaded.version != entry.version:
            raise RuntimeError("Optimizer state does not match parameter/version")
        direction, states = update_direction(entry.gradient, loaded.states, entry.spec.optimizer, loaded.step)
        result = DeviceUpdate(key, loaded.version, loaded.step, direction, states)
        ctx.retain(loaded, result, entry.gradient)
        return result

    def copy_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        """D2H task. Returned host buffers must not be read until event completion."""
        templates = {"direction": update.direction, **{f"state:{k}": v for k, v in update.states.items()}}
        host = self.pool.allocate(templates)
        for key, tensor in templates.items():
            host.tensors[key].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host)
        ctx.retain(update, result)
        return result

    def apply_update(self, update: HostUpdate, *, commit: bool = True) -> int:
        """CPU task after D2H and global finite/clip decision. Commits once.

        Clip reduced gradients before compute_update. ``commit=False`` discards
        the tentative update without changing optimizer or parameter versions.
        """
        import torch

        with self.lock, torch.no_grad():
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
                config = entry.spec.optimizer
                entry.master.mul_(1 - config.lr * config.weight_decay)
                entry.master.add_(update.host.tensors["direction"], alpha=-config.lr)
                for name, state in entry.optimizer_state.items():
                    state.copy_(update.host.tensors[f"state:{name}"])
                entry.optimizer_step = update.step
                entry.master_version = update.version + 1
                self.weights.prepare_publication(update.key, entry.master, entry.master_version)
            update.consumed = True
            update.host.release()
            return entry.master_version if commit else entry.version

    def stage_optimizer_bucket(self, bucket_id: str) -> OptimizerStaging:
        """Stage owner state into a reusable flat packet, preserving unit shapes."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            entries = [self.entries[key] for key in bucket.keys]
            for entry in entries:
                self._require_owner(entry)
                if entry.master_version != entry.version or entry.weight.pending_version is not None:
                    raise RuntimeError("Finish publication before staging another bucket update")
            versions = {entry.version for entry in entries}
            steps = {entry.optimizer_step for entry in entries}
            if len(versions) != 1 or len(steps) != 1:
                raise RuntimeError("Bucket members must have matching versions and optimizer steps")
            names = sorted(set().union(*(entry.optimizer_state for entry in entries)))
            template = self.bucket_gradient(bucket_id)
            host = self.pool.allocate({name: template for name in names},
                                      group="optimizer_in" if self.weights.slots_configured else None)
            for tensor in host.tensors.values():
                tensor.zero_()
            for region in bucket.regions:
                for name, state in self.entries[region.key].optimizer_state.items():
                    host.tensors[name].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(state)
            return OptimizerStaging(bucket_id, next(iter(versions)), next(iter(steps)) + 1, host)

    def load_optimizer_bucket(self, staging: OptimizerStaging, ctx: TaskContext) -> DeviceOptimizerState:
        if staging.host.released:
            raise RuntimeError("Optimizer staging has already been released")
        buffers = None
        if self.weights.device_pool is not None:
            buffers = self.weights.device_pool.allocate(staging.host.tensors, group="optimizer_in")
            states = dict(buffers.tensors)
            for name, tensor in states.items():
                tensor.copy_(staging.host.tensors[name], non_blocking=True)
        else:
            states = {name: tensor.to(self.device, non_blocking=True, copy=True)
                      for name, tensor in staging.host.tensors.items()}
        result = DeviceOptimizerState(staging.key, staging.version, staging.step, states, buffers)
        ctx.retain(staging, result)
        return result

    def compute_bucket_update(self, bucket_id: str, loaded: DeviceOptimizerState, ctx: TaskContext) -> DeviceUpdate:
        import torch

        bucket = self.buckets[bucket_id]
        if loaded.key != bucket_id:
            raise RuntimeError("Optimizer state belongs to another bucket")
        template = self.bucket_gradient(bucket_id)
        templates = {"direction": template, **{f"state:{name}": template for name in loaded.states}}
        buffers = None
        if self.weights.device_pool is not None:
            buffers = self.weights.device_pool.allocate(templates, group="optimizer_out")
            tensors = buffers.tensors
        else:
            tensors = {name: torch.empty_like(template) for name in templates}
        states = {name: tensors[f"state:{name}"] for name in loaded.states}
        # Unused fields in heterogeneous state-schema packets are deterministic.
        for tensor in states.values():
            tensor.zero_()
        for region in bucket.regions:
            entry = self.entries[region.key]
            self._require_owner(entry)
            if loaded.version != entry.version or loaded.step != entry.optimizer_step + 1:
                raise RuntimeError("Optimizer state does not match parameter/version")
            inputs = {name: loaded.states[name].narrow(0, region.offset_elements, region.numel).view(region.shape)
                      for name in entry.optimizer_state}
            # No flat-bucket Muon: every update sees its original complete shape.
            direction, new_states = update_direction(entry.gradient, inputs, entry.spec.optimizer, loaded.step)
            tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(direction)
            for name, value in new_states.items():
                states[name].narrow(0, region.offset_elements, region.numel).view(region.shape).copy_(value)
        result = DeviceUpdate(bucket_id, loaded.version, loaded.step, tensors["direction"], states, buffers)
        ctx.retain(loaded, result, template)
        return result

    def copy_bucket_update_to_cpu(self, update: DeviceUpdate, ctx: TaskContext) -> HostUpdate:
        templates = {"direction": update.direction, **{f"state:{name}": tensor for name, tensor in update.states.items()}}
        host = self.pool.allocate(templates, group="optimizer_out" if self.weights.slots_configured else None)
        for name, tensor in templates.items():
            host.tensors[name].copy_(tensor, non_blocking=True)
        result = HostUpdate(update.key, update.version, update.step, host)
        ctx.retain(update, result)
        return result

    def release_bucket_update(self, update: DeviceUpdate, loaded: DeviceOptimizerState) -> None:
        """CPU retirement after the optimizer and its output DMA have completed."""
        update.release()
        loaded.release()

    def apply_bucket_update(self, update: HostUpdate, *, commit: bool = True) -> int:
        import torch

        with self.lock, torch.no_grad():
            if update.consumed or update.host.released:
                raise RuntimeError("Bucket update has already been consumed")
            bucket = self.buckets[update.key]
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
                    config = entry.spec.optimizer
                    direction = update.host.tensors["direction"].narrow(0, region.offset_elements, region.numel).view(region.shape)
                    entry.master.mul_(1 - config.lr * config.weight_decay)
                    entry.master.add_(direction, alpha=-config.lr)
                    for name, state in entry.optimizer_state.items():
                        state.copy_(update.host.tensors[f"state:{name}"].narrow(
                            0, region.offset_elements, region.numel).view(region.shape))
                    entry.optimizer_step = update.step
                    entry.master_version = update.version + 1
                    self.weights.prepare_publication(region.key, entry.master, entry.master_version)
            update.host.release()
            update.consumed = True
            return update.version + int(commit)

    def publication_stage(self, key: str, version: int) -> PublicationStaging:
        with self.lock:
            entry = self.entries[key]
            if self.rank == entry.spec.owner_rank and entry.master_version != version:
                raise RuntimeError("Master update must precede publication")
            return self.weights.publication_stage(key, version)

    def load_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        return self.weights.load_publication(staging, ctx)

    def copy_publication_to_cpu(self, key: str, version: int, tensor: Any, ctx: TaskContext) -> HostPublication:
        return self.weights.copy_publication_to_cpu(key, version, tensor, ctx)

    def commit_publication(self, publication: HostPublication) -> int:
        with self.lock:
            entry = self.entries[publication.key]
            if self.rank == entry.spec.owner_rank and entry.master_version != publication.version:
                raise RuntimeError("Owner master and publication versions disagree")
            return self.weights.commit_publication(publication)

    def commit_local_publication(self, key: str, version: int, tensor: Any = None) -> int:
        """CPU commit for an owner with no remote parameter replicas."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if entry.master_version != version:
                raise RuntimeError("Owner master and local publication versions disagree")
            return self.weights.commit_local_publication(key, version, tensor)

    def publication_stage_bucket(self, bucket_id: str, version: int) -> PublicationStaging:
        with self.lock:
            bucket = self.buckets[bucket_id]
            for key in bucket.keys:
                entry = self.entries[key]
                if (entry.active_leases or version != entry.version + 1
                        or entry.weight.pending_version not in (None, version)):
                    raise RuntimeError("Bucket publication conflicts with readers or version ordering")
                if bucket.owner_rank == self.rank and (
                        entry.master_version != version or entry.weight.backing_version != version
                        or entry.weight.pending_version != version):
                    raise RuntimeError("Owner update must precede bucket publication")
            templates = {"payload": self._bucket_backings[bucket_id]} if bucket.owner_rank == self.rank else {}
            host = self.pool.allocate(templates, copy=True,
                                      group="publication_in" if self.weights.slots_configured and templates else None)
            for key in bucket.keys:
                self.entries[key].weight.pending_version = version
            return PublicationStaging(bucket_id, version, host)

    def load_publication_bucket(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        import torch

        with self.lock:
            bucket = self.buckets[staging.key]
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.active_leases or entry.weight.pending_version != staging.version or entry.version + 1 != staging.version:
                    raise RuntimeError("Publication staging has stale readers or versions")
            if bucket.residency == Residency.RESIDENT.value:
                # Persistent storage remains fixed; never adopt a recycled slot.
                tensor = self._bucket_residents[bucket.id]
            elif self.weights.device_pool is not None:
                if bucket.id in self._publication_buffers:
                    raise RuntimeError("A publication slot is already leased for this bucket")
                buffers = self.weights.device_pool.allocate(
                    {"payload": self._bucket_backings[bucket.id]}, group="publication")
                self._publication_buffers[bucket.id] = buffers
                tensor = buffers.tensors["payload"]
            else:
                tensor = torch.empty(bucket.numel, dtype=getattr(torch, bucket.dtype), device=self.device)
            if bucket.owner_rank == self.rank:
                tensor.copy_(staging.host.tensors["payload"], non_blocking=True)
        ctx.retain(staging, tensor)
        return tensor

    def copy_bucket_publication_to_cpu(
        self, bucket_id: str, version: int, tensor: Any, ctx: TaskContext,
    ) -> HostPublication:
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_rank == self.rank:
                raise RuntimeError("Owners already have current CPU backing; commit without D2H")
            if (tuple(tensor.shape) != (bucket.numel,) or tensor.dtype != self._bucket_backings[bucket_id].dtype
                    or tensor.device != self.device):
                raise ValueError("Bucket publication payload has the wrong shape, dtype or device")
            if bucket.residency == Residency.RESIDENT.value and tensor is not self._bucket_residents[bucket_id]:
                raise ValueError("Resident publication must use the fixed resident arena")
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.version + 1 != version or entry.weight.pending_version != version:
                    raise RuntimeError("Bucket publication has a stale version")
            host = self.pool.allocate({"payload": tensor},
                                      group="publication_out" if self.weights.slots_configured else None)
            host.tensors["payload"].copy_(tensor, non_blocking=True)
            result = HostPublication(bucket_id, version, tensor, host)
            ctx.retain(result)
            return result

    def _finish_bucket_publication(self, bucket_id: str, version: int) -> int:
        bucket = self.buckets[bucket_id]
        for key in bucket.keys:
            entry = self.entries[key]
            entry.weight.version = version
            entry.weight.backing_version = version
            entry.weight.pending_version = None
            if entry.spec.residency is Residency.RESIDENT:
                entry.weight.gpu_version = version
        buffers = self._publication_buffers.pop(bucket_id, None)
        if buffers is not None:
            buffers.release()
        return version

    def _validate_bucket_commit(self, bucket_id: str, version: int) -> None:
        for key in self.buckets[bucket_id].keys:
            entry = self.entries[key]
            if (entry.active_leases or entry.version + 1 != version
                    or entry.weight.pending_version != version):
                raise RuntimeError("Bucket commit conflicts with readers or version ordering")

    def commit_bucket_publication(self, publication: HostPublication) -> int:
        with self.lock:
            if publication.consumed or publication.host.released:
                raise RuntimeError("Bucket publication has already been consumed")
            bucket = self.buckets[publication.key]
            if bucket.owner_rank == self.rank:
                raise RuntimeError("Use the owner publication commit without D2H")
            self._validate_bucket_commit(bucket.id, publication.version)
            self._bucket_backings[bucket.id].copy_(publication.host.tensors["payload"])
            result = self._finish_bucket_publication(bucket.id, publication.version)
            publication.host.release()
            publication.tensor = None
            publication.consumed = True
            return result

    def commit_owner_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """CPU task after H2D/broadcast completion; owner backing needs no D2H."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_rank != self.rank:
                raise RuntimeError("Only the owner can commit its authoritative backing")
            self._validate_bucket_commit(bucket_id, version)
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.master_version != version or entry.weight.backing_version != version:
                    raise RuntimeError("Owner master and publication versions disagree")
            if bucket.residency == Residency.RESIDENT.value and tensor is not self._bucket_residents[bucket_id]:
                raise ValueError("Resident publication must use the fixed resident arena")
            buffers = self._publication_buffers.get(bucket_id)
            if buffers is not None and tensor is not buffers.tensors["payload"]:
                raise ValueError("Streamed publication must commit its active slot payload")
            return self._finish_bucket_publication(bucket_id, version)

    def commit_local_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """Singleton streamed buckets publish CPU backing without a device trip."""
        return self.commit_owner_bucket_publication(bucket_id, version, tensor)

    def state_dict(self) -> dict[str, Any]:
        """CPU checkpoint at a drained step boundary; no implicit CUDA sync."""
        with self.lock:
            self.weights.require_drained()
            if any(
                entry.weight.pending_version is not None
                or entry.weight.backing_version != entry.version
                or (entry.master is not None and entry.master_version != entry.version)
                for entry in self.entries.values()
            ):
                raise RuntimeError("Checkpoint cannot contain an uncommitted weight publication")
            return {
                "format_version": 1,
                "rank": self.rank,
                "parameters": {
                    key: {
                        "owner_rank": entry.spec.owner_rank,
                        "optimizer": asdict(entry.spec.optimizer),
                        "version": entry.version,
                        "optimizer_step": entry.optimizer_step,
                        "backing": entry.backing.clone(),
                        "master": entry.master.clone() if entry.master is not None else None,
                        "optimizer_state": {name: value.clone() for name, value in entry.optimizer_state.items()},
                    }
                    for key, entry in self.entries.items()
                },
            }

    def load_state_dict(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore on a drained runtime; sharding topology must match.

        This explicit initialization/checkpoint boundary may perform blocking
        CPU-to-device copies. Resharding belongs to a checkpoint adapter and is
        never guessed from rank numbers. The checkpoint schema remains v1.
        """
        import torch

        with self.lock, torch.no_grad():
            self.weights.require_drained()
            if checkpoint.get("format_version") != 1 or checkpoint.get("rank") != self.rank:
                raise ValueError("Checkpoint format or rank does not match")
            parameters = checkpoint.get("parameters", {})
            if set(parameters) != set(self.entries):
                raise ValueError("Checkpoint parameter identities do not match")
            # Validate everything before changing any authoritative state.
            for key, entry in self.entries.items():
                saved = parameters[key]
                if saved["owner_rank"] != entry.spec.owner_rank:
                    raise ValueError(f"Optimizer ownership changed for {key}")
                if saved["optimizer"] != asdict(entry.spec.optimizer):
                    raise ValueError(f"Optimizer configuration changed for {key}")
                if (isinstance(saved["version"], bool) or not isinstance(saved["version"], int)
                        or saved["version"] < 0):
                    raise ValueError("Checkpoint versions must be nonnegative integers")
                if (isinstance(saved["optimizer_step"], bool) or not isinstance(saved["optimizer_step"], int)
                        or saved["optimizer_step"] < 0):
                    raise ValueError("Optimizer steps must be nonnegative integers")
                tensors = [(saved["backing"], entry.backing)]
                if (saved["master"] is None) != (entry.master is None):
                    raise ValueError(f"Master state ownership mismatch for {key}")
                if entry.master is not None:
                    tensors.append((saved["master"], entry.master))
                if set(saved["optimizer_state"]) != set(entry.optimizer_state):
                    raise ValueError(f"Optimizer state names differ for {key}")
                tensors.extend((saved["optimizer_state"][name], tensor) for name, tensor in entry.optimizer_state.items())
                for source, target in tensors:
                    if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                            or source.shape != target.shape or source.dtype != target.dtype):
                        raise ValueError(f"Checkpoint tensor shape, dtype, or device mismatch for {key}")
            for bucket in self.buckets.values():
                versions = {parameters[key]["version"] for key in bucket.keys}
                steps = {parameters[key]["optimizer_step"] for key in bucket.keys}
                if len(versions) != 1 or len(steps) != 1:
                    raise ValueError("Checkpoint bucket members must have matching versions and optimizer steps")
            self.weights.restore_many({
                key: (saved["backing"], saved["version"]) for key, saved in parameters.items()
            })
            for key, entry in self.entries.items():
                saved = parameters[key]
                if entry.master is not None:
                    entry.master.copy_(saved["master"])
                for name, tensor in entry.optimizer_state.items():
                    tensor.copy_(saved["optimizer_state"][name])
                entry.master_version = saved["version"]
                entry.optimizer_step = saved["optimizer_step"]
                entry.gradient.zero_()

    @staticmethod
    def _require_owner(entry: ParameterEntry) -> None:
        if entry.master is None:
            raise RuntimeError(f"This rank does not own optimizer state for {entry.spec.key}")

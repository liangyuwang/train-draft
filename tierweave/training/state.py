"""Training state composed with the shared weight-transfer runtime.

Gradient buffers, owner FP32 masters, optimizer states and checkpoint semantics
live here. WeightStore owns compute-weight copies, transfer leases and published
versions; it can be used without constructing any of this training state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping

from ..core import TaskContext
from ..runtime.memory import HostBatch, PinnedPool
from ..runtime.weights import (
    DEFAULT_MAX_PINNED_BYTES, HostPublication, PublicationStaging, Residency, WeightEntry, WeightLease,
    WeightSpec, WeightStaging, WeightStore,
)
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

    def release(self) -> None:
        """CPU cleanup after the optimizer kernel no longer uses these states."""
        self.states.clear()


@dataclass
class DeviceUpdate:
    key: str
    version: int
    step: int
    direction: Any
    states: dict[str, Any]

    def release(self) -> None:
        """CPU cleanup after D2H copies finish."""
        self.direction = None
        self.states.clear()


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
            return entry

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

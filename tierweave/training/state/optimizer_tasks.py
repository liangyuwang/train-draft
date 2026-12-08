"""Complete-unit optimizer state owned by a planned compute rank.

Communication and acceptance belong to the training graph. These methods only
consume complete gradients, produce tentative directions/state, and commit
accepted state or local master shards. A compute host is a rank, not a CPU.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any

from ..optimizers import get_optimizer
from ..optimizers.runtime import resolve_optimizer_config


def _task_math_gradient(gradient: Any, task: Any) -> Any:
    """Expose all complete update units as one batch, without per-unit copies."""
    layout = task.unit_layout
    if layout is None:
        return gradient
    if layout.axis == 0:
        return gradient.reshape(task.math_shape)
    return gradient.reshape(task.shape[0], -1, layout.block_size).movedim(1, 0)


def _task_raw_direction(direction: Any, task: Any) -> Any:
    """Restore the canonical local/full parameter shape used by shard commits."""
    if task.unit_layout is None:
        return direction
    if task.unit_layout.axis == 1:
        direction = direction.movedim(0, 1)
    return direction.reshape(task.shape)


@dataclass
class OptimizerTaskState:
    task: Any
    states: dict[str, Any]
    version: int = 0
    optimizer_step: int = 0


@dataclass
class OptimizerTaskCandidate:
    task_id: str
    version: int
    step: int
    direction: Any
    states: dict[str, Any]
    consumed: bool = False
    retained: list[Any] = field(default_factory=list, repr=False)
    host_states: Any = field(default=None, repr=False)

    def release(self) -> None:
        """Retire tensor references only after compute/communication completes."""
        self.direction = None
        self.states.clear()
        self.retained.clear()
        if self.host_states is not None:
            self.host_states.release()
            self.host_states = None


class _OptimizerTasks:
    """Private methods sharing ParameterStore's authoritative state and lock."""

    def _configure_optimizer_tasks(self, plan: Any) -> None:
        """Allocate full states once, exclusively on each declared task host."""
        import torch

        self.optimizer_plan = plan
        self.optimizer_tasks = MappingProxyType({} if plan is None else dict(plan.task_by_id))
        self.optimizer_task_keys = frozenset(
            shard.key for task in self.optimizer_tasks.values() for shard in task.shards)
        self.optimizer_unit_states = {}
        self._optimizer_task_candidates = {}
        self._optimizer_task_storage = {}
        self._optimizer_task_plan_signature = None if plan is None else plan.signature
        if plan is None:
            return
        with torch.no_grad():
            for task in plan.tasks:
                if task.host_rank != self.rank:
                    continue
                algorithm = get_optimizer(task.optimizer)
                if task.unit_layout is not None and not algorithm.supports_independent_matrix_batches:
                    raise ValueError("Optimizer no longer declares independent matrix-batch semantics")
                if algorithm.plan(task.math_shape, task.optimizer).signature != task.math_plan.signature:
                    raise ValueError("Optimizer task math plan changed before state allocation")
                task.math_plan.validate_execution(self.device.type)
                device = self.device if task.state_residency == "device" else "cpu"
                states = algorithm.initial_state_for_shape(task.math_shape, task.optimizer, device=device)
                algorithm._validate_state(states, task.math_plan)
                if any(value.device != torch.device(device) for value in states.values()):
                    raise ValueError("Optimizer task initializer returned a state on the wrong device")
                self.optimizer_unit_states[task.id] = OptimizerTaskState(task, states)
                self._optimizer_task_storage[task.id] = {
                    name: self._optimizer_task_tensor_identity(value) for name, value in states.items()}

    @staticmethod
    def _optimizer_task_tensor_identity(value: Any) -> tuple[Any, ...]:
        import torch

        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            raise ValueError("Optimizer task state requires dense strided tensors")
        return (id(value), tuple(value.shape), tuple(value.stride()), value.dtype, value.device, value.data_ptr())

    def validate_optimizer_task_storage(self) -> None:
        """Reject changed plans, ownership, state geometry or backing allocations."""
        plan = getattr(self, "optimizer_plan", None)
        if plan is None and not any(getattr(self, name, ()) for name in (
                "optimizer_tasks", "optimizer_unit_states", "optimizer_task_keys", "_optimizer_task_storage")):
            return  # Legacy prepared-store adapters may initialize only local state.
        if (None if plan is None else plan.signature) != self._optimizer_task_plan_signature:
            raise ValueError("Optimizer task plan changed; rebuild the store")
        expected = {} if plan is None else plan.task_by_id
        if self.optimizer_tasks != expected:
            raise ValueError("Optimizer task metadata changed; rebuild the store")
        if set(self.optimizer_unit_states) != set(self._optimizer_task_storage):
            raise ValueError("Optimizer task host-state ownership changed")
        for task_id in self.optimizer_unit_states:
            self._validate_task_state_storage(task_id)
        for key in self.optimizer_task_keys.intersection(self.entries):
            if self.entries[key].optimizer_state:
                raise ValueError("Optimizer task parameter unexpectedly retains local optimizer state")

    def _validate_task_state_storage(self, task_id: str) -> OptimizerTaskState:
        state = self.optimizer_unit_states[task_id]
        if (state.task is not self.optimizer_tasks[task_id]
                or set(state.states) != set(self._optimizer_task_storage[task_id])):
            raise ValueError("Optimizer task state schema changed")
        if type(state.version) is not int or state.version < 0 or type(state.optimizer_step) is not int or state.optimizer_step < 0:
            raise ValueError("Optimizer task version/step is invalid")
        for name, value in state.states.items():
            if self._optimizer_task_tensor_identity(value) != self._optimizer_task_storage[task_id][name]:
                raise ValueError("Optimizer task state geometry or storage changed; rebuild the store")
        return state

    def _require_optimizer_tasks_drained(self) -> None:
        self.validate_optimizer_task_storage()
        if getattr(self, "_optimizer_task_candidates", None):
            raise RuntimeError("Optimizer task candidates must retire before this operation")

    def _require_optimizer_task_version(self, version: int) -> None:
        self._require_optimizer_tasks_drained()
        if any(state.version != version for state in getattr(self, "optimizer_unit_states", {}).values()):
            raise RuntimeError("Optimizer task states have an unpublished training version")

    def compute_task(
        self, task_id: str, full_gradient: Any, coefficient: float,
        version: int, ctx: Any,
    ) -> OptimizerTaskCandidate:
        """Create a candidate; persistent host state remains unchanged."""
        import torch

        if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError("Gradient coefficient must be finite and nonnegative")
        with self.lock, torch.no_grad():
            state = self.optimizer_unit_states.get(task_id)
            if state is None:
                raise RuntimeError("Only the declared optimizer task host may compute its update")
            self._validate_task_state_storage(task_id)
            task = state.task
            if any(self.entries[shard.key].spec.optimizer != task.optimizer
                   for shard in task.shards if shard.key in self.entries):
                raise ValueError("Optimizer task configuration changed; rebuild the plan and store")
            if state.version != version or task_id in self._optimizer_task_candidates:
                raise RuntimeError("Optimizer task has a stale version or an outstanding candidate")
            if (not isinstance(full_gradient, torch.Tensor) or full_gradient.layout != torch.strided
                    or tuple(full_gradient.shape) != task.shape or full_gradient.device != self.device
                    or not full_gradient.is_floating_point()):
                raise ValueError("Optimizer task requires its complete gradient on the compute device")
            config = resolve_optimizer_config(task.optimizer, ctx)
            algorithm = get_optimizer(config)
            if task.unit_layout is not None and not algorithm.supports_independent_matrix_batches:
                raise ValueError("Optimizer no longer declares independent matrix-batch semantics")
            if algorithm.plan(task.math_shape, config).signature != task.math_plan.signature:
                raise ValueError("Optimizer task math plan changed")
            inputs = {name: value.to(device=self.device, non_blocking=True)
                      for name, value in state.states.items()}
            gradient = _task_math_gradient(full_gradient, task)
            direction, new_states = algorithm.update_direction(
                algorithm.scale_gradient(gradient, coefficient), inputs,
                config, state.optimizer_step + 1)
            direction = _task_raw_direction(direction, task)
            # Phase implementations are pure; cloning also separates an
            # unchanged state returned by identity from persistent storage.
            new_states = {name: value.clone() if value is inputs.get(name) else value
                          for name, value in new_states.items()}
            candidate = OptimizerTaskCandidate(task_id, version, state.optimizer_step + 1,
                                               direction, new_states, retained=[full_gradient, inputs])
            self._optimizer_task_candidates[task_id] = candidate
            ctx.retain(candidate, *inputs.values())
            return candidate

    def _validate_task_commit(self, candidate: OptimizerTaskCandidate) -> OptimizerTaskState:
        state = self.optimizer_unit_states.get(candidate.task_id)
        if (state is None or candidate.consumed
                or self._optimizer_task_candidates.get(candidate.task_id) is not candidate
                or state.version != candidate.version or state.optimizer_step + 1 != candidate.step):
            raise RuntimeError("Optimizer task candidate is consumed, stale, or belongs to another store")
        get_optimizer(state.task.optimizer)._validate_state(candidate.states, state.task.math_plan)
        self._validate_task_state_storage(candidate.task_id)
        return state

    def copy_task_candidate(self, candidate: OptimizerTaskCandidate, ctx: Any) -> OptimizerTaskCandidate:
        """D2H task; CPU candidate states become readable after task completion."""
        with self.lock:
            state = self._validate_task_commit(candidate)
            if state.task.state_residency == "cpu":
                if candidate.host_states is not None:
                    raise RuntimeError("Optimizer task candidate was already copied")
                if candidate.states:
                    candidate.host_states = self.pool.allocate(candidate.states,
                        group="optimizer_task_states" if self.weights.slots_configured else None)
                    for name, value in candidate.states.items():
                        candidate.host_states.tensors[name].copy_(value, non_blocking=True)
                    candidate.retained.append(candidate.states)
                    candidate.states = dict(candidate.host_states.tensors)
            ctx.retain(candidate)
            return candidate

    def commit_task(self, candidate: OptimizerTaskCandidate) -> int:
        """Commit after graph acceptance and compute/scatter completion.

        Run on CPU for CPU state (after copy_task_candidate), or on the compute
        lane for device state. Authoritative state never migrates to shard ranks.
        """
        import torch

        with self.lock, torch.no_grad():
            state = self._validate_task_commit(candidate)
            if any(candidate.states[name].device != target.device for name, target in state.states.items()):
                raise RuntimeError("Optimizer task candidate must be copied to its state device before commit")
            for name, target in state.states.items():
                target.copy_(candidate.states[name])
            state.optimizer_step = candidate.step
            state.version = candidate.version + 1
            candidate.consumed = True
            del self._optimizer_task_candidates[candidate.task_id]
            candidate.release()
            return state.optimizer_step

    def discard_task(self, candidate: OptimizerTaskCandidate) -> None:
        """Discard a rejected candidate after its asynchronous users retire."""
        with self.lock:
            current = self._optimizer_task_candidates.get(candidate.task_id)
            if current is not None and current is not candidate:
                raise RuntimeError("Cannot discard a different optimizer task candidate")
            if current is candidate:
                del self._optimizer_task_candidates[candidate.task_id]
                candidate.consumed = True
            candidate.release()

    def apply_task_shard(self, key: str, direction: Any, version: int, ctx: Any) -> int:
        """Apply one complete local direction after acceptance and readers."""
        import torch

        with self.lock, torch.no_grad():
            if key not in self.optimizer_task_keys:
                raise ValueError("Parameter is not managed by an optimizer task")
            entry = self.entries[key]
            self._require_owner(entry)
            bucket = self.layout_plan.bucket_for_parameter(key)
            if any(task.optimizer != entry.spec.optimizer for task in self.optimizer_plan.tasks_by_key[key]):
                raise ValueError("Optimizer task configuration changed; rebuild the plan and store")
            if (entry.active_leases or entry.version != version or entry.master_version != version
                    or (entry.gpu_version if bucket.device_publication else entry.weight.backing_version) != version
                    or not 0 <= entry.weight.backing_version <= version
                    or entry.weight.pending_version is not None):
                raise RuntimeError("Optimizer task shard conflicts with readers or version ordering")
            if entry.optimizer_state:
                raise RuntimeError("Optimizer task shards must not retain local optimizer state")
            if (not isinstance(direction, torch.Tensor) or direction.layout != torch.strided
                    or tuple(direction.shape) != tuple(entry.master.shape) or direction.dtype != torch.float32):
                raise ValueError("Optimizer task direction must match the local master shape in FP32")
            if direction.device != entry.master.device:
                raise ValueError("Copy optimizer task direction to its master device before applying")
            config = resolve_optimizer_config(entry.spec.optimizer, ctx)
            get_optimizer(config).apply_master_(entry.master, direction, config)
            entry.master_version = version + 1
            entry.optimizer_step += 1
            ctx.retain(direction)
            return version + 1

    def copy_task_shard_master(self, key: str, version: int, ctx: Any) -> Any:
        """D2H task for device masters whose publication consumes a CPU copy."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if key not in self.optimizer_task_keys or entry.master_version != version:
                raise RuntimeError("Optimizer task master copy has a stale version")
            if (entry.spec.master_weight_residency == "cpu"
                    or self.layout_plan.bucket_for_parameter(key).device_publication):
                return None
            mirror = self.pool.allocate({f"backing:{key}": entry.backing},
                group="optimizer_task_masters" if self.weights.slots_configured else None)
            mirror.tensors[f"backing:{key}"].copy_(entry.master, non_blocking=True)
            ctx.retain(mirror, entry.master)
            return mirror

    def prepare_task_shard_publication(self, key: str, version: int, mirror: Any = None) -> int:
        """CPU task after master/D2H completion; reuse the existing publication path."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if (key not in self.optimizer_task_keys or entry.master_version != version
                    or entry.version + 1 != version or entry.weight.pending_version is not None):
                raise RuntimeError("Optimizer task publication has a stale version")
            if self.layout_plan.bucket_for_parameter(key).device_publication:
                if mirror is not None:
                    raise ValueError("Device publication does not require a host mirror")
                return version
            if entry.spec.master_weight_residency == "device":
                if mirror is None or mirror.released or set(mirror.tensors) != {f"backing:{key}"}:
                    raise RuntimeError("Device task master publication requires its completed mirror")
                value = mirror.tensors[f"backing:{key}"]
            else:
                if mirror is not None:
                    raise ValueError("CPU task masters do not require publication mirrors")
                value = entry.master
            if entry.spec.gradient_residency != "cpu":
                self.weights.prepare_publication(key, value, version)
                if mirror is not None:
                    mirror.release()
            elif mirror is not None:
                bucket = self.layout_plan.bucket_for_parameter(key)
                if len(bucket.keys) != 1 or bucket.id in self._cpu_publication_mirrors:
                    raise RuntimeError("Task device-master CPU publication requires an independent bucket")
                self._cpu_publication_mirrors[bucket.id] = version, mirror
            return version

    def finish_optimizer_tasks(self, version: int, *, updated: bool) -> None:
        """Retire a published training epoch, including an explicit no-update epoch."""
        with self.lock:
            self._require_optimizer_tasks_drained()
            self.weights.require_version(version)
            expected = version if updated else version - 1
            if any(state.version != expected for state in self.optimizer_unit_states.values()):
                raise RuntimeError("Optimizer task commit does not match the published training epoch")
            if not updated:
                for state in self.optimizer_unit_states.values():
                    state.version = version

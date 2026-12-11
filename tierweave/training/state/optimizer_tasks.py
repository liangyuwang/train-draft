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
from ..optimizers.eager import eager_optimizer_math
from ..optimizers.matrix_batch import can_stage_task_batch, matrix_batch_chunks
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
        self._hosted_microgroups = {} if plan is None else {
            group.id: tuple(task.id for task in group.tasks if task.host_rank == self.rank)
            for group in plan.microgroups}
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

    @staticmethod
    def _check_task_coefficient(coefficient: float) -> None:
        if (isinstance(coefficient, bool) or not isinstance(coefficient, (int, float))
                or not math.isfinite(coefficient) or coefficient < 0):
            raise ValueError("Gradient coefficient must be finite and nonnegative")

    def _stage_task_states(self, states):
        return {name: value.to(device=self.device, non_blocking=True) for name, value in states.items()}

    def _task_request(self, task_id: str, full_gradient: Any, version: int, ctx: Any, *, stage: bool = True) -> tuple:
        import torch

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
        inputs = self._stage_task_states(state.states) if stage else state.states
        return _task_math_gradient(full_gradient, task), inputs, config, state.optimizer_step + 1

    def _task_candidate(self, task_id: str, full_gradient: Any, version: int, request: tuple,
                        result: tuple) -> OptimizerTaskCandidate:
        _, inputs, _, step = request
        direction, new_states = result
        direction = _task_raw_direction(direction, self.optimizer_tasks[task_id])
        # Custom phases can return an input state by identity.
        new_states = {name: value.clone() if value is inputs.get(name) else value
                      for name, value in new_states.items()}
        return OptimizerTaskCandidate(task_id, version, step, direction, new_states, retained=[full_gradient, inputs])

    def compute_task(
        self, task_id: str, full_gradient: Any, coefficient: float,
        version: int, ctx: Any,
    ) -> OptimizerTaskCandidate:
        """Create a candidate; persistent host state remains unchanged."""
        import torch

        self._check_task_coefficient(coefficient)
        with self.lock, torch.no_grad():
            request = self._task_request(task_id, full_gradient, version, ctx)
            result, = self._optimizer_math(("task", task_id), (request,), coefficient=coefficient)
            candidate = self._task_candidate(task_id, full_gradient, version, request, result)
            self._optimizer_task_candidates[task_id] = candidate
            ctx.retain(candidate, *request[1].values())
            return candidate

    def compute_task_group(
        self, group_id: str, full_gradients: dict[str, Any], coefficient: float, version: int, ctx: Any,
    ) -> dict[str, OptimizerTaskCandidate]:
        """Consume the complete gradients already assembled for this rank's microgroup."""
        import torch

        hosted = self._hosted_microgroups.get(group_id)
        if hosted is None or (tuple(full_gradients) != hosted and full_gradients.keys() != set(hosted)):
            raise ValueError("Expected every local optimizer task gradient from one declared microgroup")
        compute_task = self.compute_task
        if getattr(compute_task, "__func__", None) is not _OptimizerTasks.compute_task:
            # An extension owns its callback's synchronization and candidates.
            return {key: compute_task(key, full_gradients[key], coefficient, version, ctx) for key in hosted}
        budget = self._optimizer_matrix_batch_bytes
        requests, targets, candidates, registered = [], [], {}, {}
        results = ()
        try:
            with self.lock, torch.no_grad():
                if (budget and len(hosted) > 1
                        and type(coefficient) in (int, float)
                        and all(key in self.optimizer_unit_states
                                and ("task", key) not in self._replicated_optimizer_boundaries for key in hosted)
                        and can_stage_task_batch((
                            (full_gradients[key], self.optimizer_unit_states[key].states,
                             self.optimizer_tasks[key].optimizer, self.optimizer_tasks[key].math_shape)
                            for key in hosted), budget)):
                    self._check_task_coefficient(coefficient)
                    compiled = self._optimizer_compile_options is not None
                    inputs = tuple(self._task_request(key, full_gradients[key], version, ctx, stage=False)
                                   for key in hosted)
                    chunks = ()
                    if compiled:
                        # A declared microgroup has a single state residency.
                        # Test its actual settings, steps and tensor geometry before H2D.
                        cpu_state = self.optimizer_tasks[hosted[0]].state_residency == "cpu"
                        chunks = matrix_batch_chunks(inputs, "update", coefficient, None, budget,
                                                     cpu_state_inputs=cpu_state)
                    if not compiled or chunks:
                        for value, state, config, step in inputs:
                            requests.append((value, self._stage_task_states(state), config, step))
                        targets = [None] * len(requests)
                        if chunks:
                            results = self._optimizer_math(("microgroup", group_id), tuple(requests),
                                coefficient=coefficient, matrix_batches=chunks, destinations=targets)
                        else:
                            results = eager_optimizer_math(tuple(requests), "update", coefficient, targets, budget)
                        for key, request, result in zip(hosted, requests, results, strict=True):
                            candidates[key] = self._task_candidate(key, full_gradients[key], version, request, result)
                        ctx.retain(*candidates.values())
                        registered = candidates
                        self._optimizer_task_candidates.update(candidates)
                        return candidates

            # Allow copy/commit on other lanes between ordinary task calls.
            for key in hosted:
                with self.lock:
                    previous = self._optimizer_task_candidates.get(key)
                    try:
                        candidates[key] = self.compute_task(key, full_gradients[key], coefficient, version, ctx)
                    finally:
                        current = self._optimizer_task_candidates.get(key)
                        if current is not None and current is not previous:
                            registered[key] = current
            return candidates
        except BaseException as error:
            with self.lock:
                # A failed stack or copy can follow outstanding H2D or device
                # math. Keep every source and private candidate alive through
                # completion; none has been committed to an optimizer state.
                complete = self.device_operations.complete_external_event
                if complete is not None:
                    sources = tuple(self.optimizer_unit_states.get(key) for key in hosted)
                    try:
                        complete(resources=(self, sources, ctx, full_gradients, requests, targets, results,
                                            candidates, registered))
                    except BaseException as completion_error:
                        raise error from completion_error
                for key, candidate in registered.items():
                    if self._optimizer_task_candidates.get(key) is candidate:
                        self.discard_task(candidate)
            raise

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

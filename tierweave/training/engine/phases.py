"""Phase registration, setup immutability and training admission.

Navigation: register_phase selects validated invocation/configuration variants;
slot_layouts and retained_memory describe admission bounds; _validate_step
rechecks mutable adapter/storage evidence before compilation or cache reuse.
These private method groups share the one TrainingEngine instance and own no
separate runtime state. They never import the concrete engine."""
from __future__ import annotations

from dataclasses import dataclass
from collections import OrderedDict
import inspect
import math
from typing import Any, Callable, Mapping, Sequence
from ..adapters.contracts import BlockPlan, Invocation
from .admission import LayoutAdmission, StorageSignatures
from ..compilation.joint import normalize_block_plans
from ..compilation.contracts import Microbatch
from ..policy.config import EngineConfig
from ..policy.step_behavior import StepBehavior
from ..compilation.validation import chunk_invocations, matches_block_plans, validate_chunk_invocations, validate_pipeline_registry, validate_precision_boundaries
from ..policy.precision import resolve_invocation_precision
from ..state.buffers import (
    BufferSlotPlan, buffer_plan_metadata, buffer_slot_bytes, plan_buffer_slots, sharded_weight_bytes,
)
from ..state.layout import DEFAULT_OPTIMIZER_GROUP_BYTES
from ..pipeline.schedules import make_interleaved_1f1b_schedule
from ...runtime.weights import Residency
from ...core.step_context import Scalar, StepContext


@dataclass(frozen=True)
class _Phase:
    invocations: tuple[Invocation, ...]
    config: EngineConfig
    block_plans: Mapping[int, tuple[BlockPlan, ...]] | None
    local_plans: tuple[BlockPlan, ...]
    activation_signature: tuple[Any, ...]
    block_signature: tuple[Any, ...]
    parameter_keys: tuple[tuple[str, ...], ...]
    behavior: StepBehavior


class _PhaseOperations:
    """Private methods sharing TrainingEngine ownership and lifecycle."""

    def _validate_parameter_replication(self, calls: Sequence[Invocation]) -> None:
        for call in calls:
            validate = getattr(call.block, "validate_parameter_replication", None)
            if callable(validate):
                validate(self._parameter_replica_specs, self.store.rank)

    def _validate_parameter_layouts(self, calls: Sequence[Invocation]) -> None:
        cache = getattr(self, "_layout_admissions", None)
        if cache is None:
            cache = self._layout_admissions = OrderedDict()
        admitted = cache.get(id(calls))
        if admitted is None or not admitted.matches(self.store, calls):
            admitted = LayoutAdmission(self.store, calls)
            cache[id(calls)] = admitted
            while len(cache) > max(8, len(getattr(self, "_phases", {})) + 1):
                cache.popitem(last=False)
        else:
            admitted.check()
            cache.move_to_end(id(calls))

    def _current_storage_signature(self) -> tuple[Any, ...]:
        # Runtime optimizer scalars (notably LR) do not change graph structure.
        # Changing the state schema or placement requires new storage.
        signatures = getattr(self, "_storage_admission", None)
        compiled = getattr(self.store, "_optimizer_compile_options", None) is not None
        if signatures is None:
            signatures = self._storage_admission = StorageSignatures(
                self.store.entries, self.buckets, self.store.rank, compiled_optimizer=compiled,
                certify_settings=(self._whole_owner_group is not None
                                  or getattr(self.store, "sliced_plan", None) is not None))
        return signatures.read(self.store.entries, optimizer_plan=getattr(self, "optimizer_plan", None),
                               compiled_optimizer=compiled)

    def _current_setup_signature(self) -> tuple[Any, ...]:
        if not isinstance(self.behavior, StepBehavior):
            raise TypeError("behavior must be a StepBehavior")
        groups = None if self.communicator is None else self.communicator.groups
        # This proxy wraps a dict owned solely by the constructor. Replacements
        # can be arbitrary mappings, so retain their explicit snapshot fallback.
        parameter_groups = (self._parameter_groups_signature
                            if self.parameter_groups is self._owned_parameter_groups
                            else tuple(self.parameter_groups.items()))
        return (self.invocations, self.config, self.block_plans, self.scheduling, self.behavior.signature,
                self.pipeline, self._pipeline_layout, self.layout_plan, self.parameter_order,
                parameter_groups, self.keys, self.retained_keys,
                tuple(sorted(getattr(self.executor, "capacities", {}).items())),
                getattr(self.executor, "max_in_flight", None),
                id(groups), getattr(groups, "mesh", None), getattr(groups, "parallel", None),
                getattr(self.communicator, "selection_signature", ()),
                self._mesh, getattr(groups, "rank", None), self._whole_owner_group,
                id(self.store), id(self.communicator), id(self.executor),
                getattr(self.store, "layout_plan", None), getattr(self.store, "sliced_plan", None),
                getattr(self, "optimizer_plan", None), getattr(self.store, "optimizer_plan", None),
                getattr(self.store, "parameter_layouts", ()),
                getattr(getattr(self.store, "weights", None), "parameter_layouts", ()))

    def register_phase(
        self, name: str, invocations: Sequence[Invocation] | None = None, *,
        config: EngineConfig | None = None,
        block_plans: Mapping[int, Sequence[BlockPlan]] | None = None,
        behavior: StepBehavior | None = None,
    ) -> None:
        """Register a local plan variant at a drained step boundary.

        Every rank registers/selects the same phase name. The first selection
        certifies their combined graphs. Parameter storage and retained weight
        membership stay fixed; transfer requirements must fit reserved slots.
        Omitted behavior inherits the default phase's declaration; a supplied
        behavior fixes this phase's structure and optimizer-update policy.
        """
        if self._running or self._failed:
            raise RuntimeError("Register phases only on a healthy, drained engine")
        if (self._current_setup_signature() != self._setup_signature
                or self._current_storage_signature() != self._storage_signature):
            raise ValueError("Engine setup changed; rebuild before registering phases")
        if not isinstance(name, str) or not name or name in self._phases:
            raise ValueError("Phase names must be nonempty and unique")
        selected_behavior = self._phases["default"].behavior if behavior is None else behavior
        if not isinstance(selected_behavior, StepBehavior):
            raise TypeError("behavior must be a StepBehavior or None")
        calls = self.invocations if invocations is None else tuple(invocations)
        if not calls or len({call.id for call in calls}) != len(calls):
            raise ValueError("Phase invocations must have unique ids and cannot be empty")
        if {key for call in calls for key in call.block.parameter_keys} != set(self.keys):
            raise ValueError("A phase must reference exactly the existing store keys")
        calls = resolve_invocation_precision(
            calls, {key: entry.spec for key, entry in self.store.entries.items()}, rank=self.store.rank,
            optimizer_shards=self._optimizer_shards,
        )
        self._validate_parameter_layouts(calls)
        self._validate_parameter_replication(calls)
        selected_config = self.config if config is None else config
        if not isinstance(selected_config, EngineConfig):
            raise TypeError("config must be an EngineConfig")
        retained = {key for call in calls if call.activation_policy == "retain"
                    for key in call.block.parameter_keys
                    if self.store.entries[key].spec.residency is Residency.STREAMED}
        if retained != set(self.retained_keys):
            raise ValueError("Phase changes retained weight storage; rebuild the store and engine")
        mesh = self._mesh
        if block_plans is not None and mesh is None:
            raise ValueError("Block communication plans require an explicit communicator mesh")
        plans = (self.block_plans if block_plans is None
                 else normalize_block_plans(mesh, block_plans))
        sharded = getattr(self.store, "weight_partition", None) == "sharded"
        local_plans = tuple(call.sharded_plan if sharded else call.plan for call in calls)
        if plans is not None and not matches_block_plans(local_plans, plans[self.store.rank]):
            raise ValueError("Phase invocations differ from the global block communication plan")
        if plans is None and any(call.communication is not None for call in calls):
            raise ValueError("Declared phase communication requires global block_plans")
        if plans is not None and any(plan.communication is not None for group in plans.values() for plan in group):
            if self.scheduling is None or self.pipeline is None:
                raise ValueError("Communicating phases require SchedulingPolicy and PipelineConfig at engine setup")
            for call in calls:
                for phase, arity in (("forward", 3), ("backward", 4)):
                    if call.plan.contract(phase) is not None:
                        try:
                            inspect.signature(getattr(call.block, phase, None)).bind(*([None] * arity), context=None)
                        except (TypeError, ValueError) as error:
                            raise TypeError(f"Communicating block {call.id!r} {phase} must accept context=") from error
        self._validate_chunk_invocations(calls, plans)
        self._validate_precision_boundaries(calls)
        self._phases[name] = _Phase(
            tuple(calls), selected_config, plans, local_plans,
            tuple((call.id, call.activation_policy, call.activation_bytes) for call in calls),
            () if plans is None else tuple((rank, tuple(plan.signature for plan in group))
                                          for rank, group in plans.items()),
            tuple(tuple(call.block.parameter_keys) for call in calls),
            selected_behavior,
        )
        try:
            if selected_config.max_sharded_weight_bytes is not None:
                self._validate_sharded_weight_budget(name, selected_config.max_sharded_weight_bytes)
            for required, reserved in zip(self.slot_layouts(phase=name), self._reserved_slots):
                for family, (sizes, count) in required.items():
                    available, slots = reserved.get(family, ({}, 0))
                    if any(size > 0 and (count > slots or size > available.get(dtype, 0))
                           for dtype, size in sizes.items()):
                        raise ValueError(f"Phase exceeds reserved {family} slots; rebuild the store and engine")
        except BaseException:
            del self._phases[name]
            getattr(self, "_slot_layout_cache", {}).pop(name, None)
            raise

    def _resolve_step_context(
        self, phase: str, controls: Mapping[str, Scalar] | None,
    ) -> StepContext:
        try:
            behavior = self._phases[phase].behavior
        except KeyError as error:
            raise ValueError(f"Unknown training phase {phase!r}") from error
        if (self.communicator is not None and self._mesh is None
                and (behavior.runtime or behavior.structural or not behavior.update_parameters)):
            raise ValueError("Declared step behavior requires an explicit communicator mesh for rank agreement")
        return behavior.resolve(controls, step_index=self.version, phase=phase)

    def slot_layouts(self, *, phase: str = "default") -> tuple[dict[str, Any], dict[str, Any]]:
        """Prepared slot capacity, returned as caller-owned mutable descriptions."""
        if hasattr(self, "_setup_signature") and self._current_setup_signature() != self._setup_signature:
            raise ValueError("Engine setup changed; rebuild before querying prepared capacity")
        selected = self._phases[phase]
        self._validate_parameter_layouts(selected.invocations)
        self._validate_phase_contracts(selected)
        if self._current_storage_signature() != self._storage_signature:
            raise ValueError("Parameter placement or optimizer state schema changed; rebuild storage and engine")
        return tuple({name: (dict(capacities), count) for name, (capacities, count) in slots.items()}
                     for slots in self._prepared_buffer_plan(phase=phase).layouts)

    def _prepared_buffer_plan(self, *, phase: str = "default") -> BufferSlotPlan:
        """Cache admitted optimizer work with its staging geometry for this phase."""
        selected = self._phases[phase]
        cache = getattr(self, "_slot_layout_cache", None)
        if cache is None:
            cache = self._slot_layout_cache = {}
        cached = cache.get(phase)
        if cached is not None and cached[0] is selected:
            return cached[1]
        result = plan_buffer_slots(
            buckets=self.buckets, rank=self.store.rank, prefetch_depth=selected.config.prefetch_depth,
            optimizer_window=selected.config.optimizer_window,
            invocation_keys=tuple(call.block.parameter_keys for call in selected.invocations),
            retained_invocations=frozenset(i for i, call in enumerate(selected.invocations)
                                           if call.activation_policy == "retain"),
            max_pinned_bytes=self.store.pool.capacity_bytes,
            installed_work=(self._prepared_buffer_plan().optimizer_work if phase != "default" else None),
            retained_keys=self.retained_keys, grad_transfer_window=selected.config.grad_transfer_window,
            optimizer_group_bytes=getattr(self.layout_plan, "optimizer_group_bytes", DEFAULT_OPTIMIZER_GROUP_BYTES),
            sliced_plan=getattr(self.store, "sliced_plan", None),
            parameter_layouts=getattr(self.store, "parameter_layouts", ()),
            **buffer_plan_metadata(self.store.entries, self.optimizer_plan,
                                   compiled_optimizer=getattr(self.store, "_optimizer_compile_options", None) is not None),
        )
        cache[phase] = (selected, result)
        return result

    def _retained_weight_bytes(self, *, phase: str = "default") -> int:
        device = self._prepared_buffer_plan(phase=phase).layouts[1]
        return buffer_slot_bytes({key: device[key] for key in ("retained_weights", "sharded_retained_weights")
                                  if key in device})

    def retained_memory(self, microbatches: int, *, phase: str = "default") -> dict[str, Any]:
        """Declared saved-forward storage plus exact cached-weight capacity.

        Saved-state bytes are caller-supplied per-invocation bounds. Unknown
        declarations remain unknown; this is not a total device-memory budget.
        """
        if hasattr(self, "_setup_signature") and self._current_setup_signature() != self._setup_signature:
            raise ValueError("Engine setup changed; rebuild before querying prepared capacity")
        selected = self._phases[phase]
        self._validate_parameter_layouts(selected.invocations)
        self._validate_phase_contracts(selected)
        if self._current_storage_signature() != self._storage_signature:
            raise ValueError("Parameter placement or optimizer state schema changed; rebuild storage and engine")
        return self._retained_memory(microbatches, phase=phase)

    def _retained_memory(self, microbatches: int, *, phase: str = "default") -> dict[str, Any]:
        if isinstance(microbatches, bool) or not isinstance(microbatches, int) or microbatches < 1:
            raise ValueError("microbatches must be a positive integer")
        selected = self._phases[phase]
        cache = getattr(self, "_retained_memory_cache", None)
        if cache is None:
            cache = self._retained_memory_cache = OrderedDict()
        key = (phase, microbatches)
        cached = cache.get(key)
        if cached is not None and cached[0] is selected:
            cache.move_to_end(key)
            return dict(cached[1])
        live = 1
        schedule = None
        if self.pipeline is not None:
            mesh = self._mesh
            stage = mesh.stage_of(self.store.rank)
            schedule = make_interleaved_1f1b_schedule(mesh.pp_degree, microbatches,
                                                     self.pipeline.virtual_chunks)
            if self.pipeline.virtual_chunks == 1:
                live = schedule.max_live_microbatches(stage)
            else:
                live = schedule.max_live_on_rank(stage)
        weights = self._retained_weight_bytes(phase=phase)
        declared = tuple(call.activation_bytes for call in selected.invocations)
        saved = None if any(value is None for value in declared) else live * sum(declared)
        if saved is not None and self.pipeline is not None and self.pipeline.virtual_chunks > 1:
            # The compiler reuses physical slots across chunks after actual CPU
            # retirement. Bound each slot by its largest possible occupant,
            # including delayed releases, using the same canonical assignment.
            chunk_bytes = {logical: sum(call.activation_bytes for call in calls)
                           for logical, calls in self._chunk_invocations(selected.invocations).items()}
            slot_bytes: dict[int, int] = {}
            for (logical, _), slot in schedule.activation_slots(stage).items():
                slot_bytes[slot] = max(slot_bytes.get(slot, 0), chunk_bytes[logical])
            saved = sum(slot_bytes.values())
        result = {
            "max_live_microbatches": live,
            "retained_weight_bytes": weights,
            "saved_activation_bytes": saved,
            "required_retained_bytes": None if saved is None else weights + saved,
            "max_retained_bytes": selected.config.max_retained_bytes,
        }
        cache[key] = (selected, result)
        while len(cache) > self.plan_cache_size:
            cache.popitem(last=False)
        return dict(result)

    def required_staging_bytes(self) -> int:
        """Reserved host slot bytes; excludes inputs, activations and workspace."""
        return buffer_slot_bytes(self.slot_layouts()[0])

    def _validate_staging_budget(self) -> None:
        needed = self.required_staging_bytes()
        if self.store.pool.capacity_bytes < needed:
            raise ValueError(f"Pinned staging budget requires at least {needed} bytes for these windows")

    def _validate_sharded_weight_budget(self, phase: str, limit: int) -> None:
        if getattr(self.store, "weight_partition", None) != "sharded":
            raise ValueError("max_sharded_weight_bytes requires weight_partition='sharded'")
        required = sharded_weight_bytes(self._prepared_buffer_plan(phase=phase).layouts[1])
        if required > limit:
            raise ValueError(f"Sharded weight views on rank {self.store.rank} require {required} bytes, "
                             f"max_sharded_weight_bytes allows {limit} bytes")

    def _validate_pipeline_registry(self) -> None:
        assert self.pipeline is not None and self.communicator is not None
        validate_pipeline_registry(
            layout=self._pipeline_layout, rank=self.store.rank, parameters=self.pipeline.parameters,
            entries=self.store.entries, parameter_groups=self.parameter_groups,
            parameter_order=self.parameter_order,
        )
        self._validate_chunk_invocations(self.invocations, self.block_plans)

    def _chunk_invocations(self, calls: Sequence[Invocation]) -> dict[int, tuple[Invocation, ...]]:
        return chunk_invocations(
            None if self.pipeline is None else self._pipeline_layout, self.store.rank, calls,
        )

    def _validate_chunk_invocations(
        self, calls: Sequence[Invocation], plans: Mapping[int, Sequence[BlockPlan]] | None,
    ) -> None:
        if self.pipeline is not None:
            validate_chunk_invocations(
                layout=self._pipeline_layout, rank=self.store.rank, calls=calls,
                parameters=self.pipeline.parameters, block_plans=plans,
            )

    def _validate_precision_boundaries(self, calls: Sequence[Invocation]) -> None:
        if self.pipeline is not None:
            validate_precision_boundaries(
                chunks=self._chunk_invocations(calls), rank=self.store.rank,
                boundaries=self.pipeline.boundaries, gradient_boundaries=self.pipeline.gradient_boundaries,
            )

    @staticmethod
    def _validate_phase_contracts(selected: _Phase) -> None:
        """Check mutable adapter acknowledgments against the admitted metadata."""
        for call, plan, activation, keys in zip(
            selected.invocations, selected.local_plans, selected.activation_signature, selected.parameter_keys,
        ):
            if (call.id != activation[0] or getattr(call.block, "activation_policy", "recompute") != activation[1]
                    or call.activation_bytes != activation[2]):
                raise ValueError("Activation policies changed; rebuild the engine and its storage collectively")
            if (call.id != plan.id or call.activation_policy != plan.activation_policy
                    or (call.communication is not plan.communication and call.communication != plan.communication)
                    or (call.precision is not plan.precision and call.precision != plan.precision)):
                raise ValueError("Block communication or precision changed; rebuild and certify the engine collectively")
            current_keys = call.block.parameter_keys
            if current_keys is not keys and tuple(current_keys) != keys:
                raise ValueError("Block parameter keys changed; register a phase or rebuild storage and engine")
        # Precision was resolved when the phase was admitted. Immutable records
        # do not need rebuilding just to check mutable adapter acknowledgment.
        for call in selected.invocations:
            acknowledged = getattr(call.block, "precision_profile", None)
            declared = call.precision.adapter
            if acknowledged is not declared and acknowledged != declared:
                raise ValueError("Block adapter precision must match block.precision_profile")
            if not callable(getattr(call.block, "check_execution_contracts", None)):
                validate = getattr(call.block, "validate_parameter_precision", None)
                if callable(validate):
                    validate(call.precision.parameters)

    def _validate_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        loss_scale: float, phase: str,
    ) -> _Phase:
        if phase not in self._phases:
            raise ValueError(f"Unknown training phase: {phase!r}")
        selected = self._phases[phase]
        self._validate_parameter_layouts(selected.invocations)
        if (not batches or isinstance(loss_scale, bool) or not isinstance(loss_scale, (int, float))
                or not math.isfinite(loss_scale) or loss_scale <= 0):
            raise ValueError("Nonempty microbatches and a positive finite loss_scale are required")
        if self._failed:
            raise RuntimeError("Engine failed; recreate it and restore a drained checkpoint")
        if self._current_setup_signature() != self._setup_signature:
            raise ValueError("Engine setup changed; register a phase or rebuild and certify collectively")
        self._validate_phase_contracts(selected)
        if self._current_storage_signature() != self._storage_signature:
            raise ValueError("Parameter placement or optimizer state schema changed; rebuild storage and engine")
        # Peers must agree on local storage failures before launching a reduction.
        validate_storage = getattr(self.store, "_validate_storage_bindings", None)
        if validate_storage is not None:
            validate_storage()
        # Keep this rank-local admission error inside distributed plan selection.
        if selected.config.max_sharded_weight_bytes is not None:
            self._validate_sharded_weight_budget(phase, selected.config.max_sharded_weight_bytes)
        memory = self._retained_memory(len(batches), phase=phase)
        if selected.config.max_retained_bytes is not None:
            required = memory["required_retained_bytes"]
            if required is None:
                raise ValueError("max_retained_bytes requires activation_bytes for every invocation")
            if required > selected.config.max_retained_bytes:
                raise ValueError(f"Saved activations and retained weights require {required} bytes; "
                                 "increase max_retained_bytes or change block policies")
        stage = 0
        stages = 1
        if self.pipeline is not None:
            mesh = self._mesh
            stage = mesh.stage_of(self.store.rank)
            stages = mesh.pp_degree
        if stage == stages - 1 and not callable(loss_fn):
            raise ValueError("The last stage requires loss_fn")
        if stage != stages - 1 and loss_fn is not None:
            raise ValueError("Only the last pipeline stage may define loss_fn")
        if stage == 0 and any(batch.input is None for batch in batches):
            raise ValueError("First-stage microbatches require inputs")
        return selected

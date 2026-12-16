"""Compile and cache unbound training templates.

Navigation: compile_step produces independent plans; _cached_step retains
structural templates and certification generations, never per-step tensor
bindings. The private method group operates on the one TrainingEngine state;
communication policy resolution is delegated through its existing hooks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any, Callable, Mapping, Sequence
from ...core.communication import SHARD_COLLECTIVES, CommunicationCall
from ...core.step_context import Scalar
from ..compilation.bindings import StepBindings, bind_step_graph
from ..compilation.contracts import CompiledStep, Microbatch
from ..compilation.step import StepCompileRequest, compile_training_step


@dataclass
class _CachedStep:
    template: CompiledStep
    signature: tuple[Any, ...]
    # A common certification generation prevents combining rank-local cache
    # entries certified as parts of different distributed plans.
    certified_version: int | None = None
    uncoalesced_template: CompiledStep | None = None
    coalescing_resolved: bool = False

    @cached_property
    def shard_collectives(self) -> tuple[CommunicationCall, ...]:
        # Neither queue negotiation nor rooted collective batching rewrites these calls.
        return tuple(call for call in self.template.manifest if call.operation in SHARD_COLLECTIVES)


def _payload_descriptor(value: Any) -> tuple[Any, ...]:
    # No data reads, tensor hashes or reference to a payload in the key.
    return (type(value).__module__, type(value).__qualname__,
            tuple(getattr(value, "shape", ())), str(getattr(value, "dtype", None)),
            str(getattr(value, "device", None)))


class _PlanOperations:
    """Private methods sharing TrainingEngine ownership and lifecycle."""

    def compile_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float = 1.0, capture_external_stream: bool = True,
        phase: str = "default",
        controls: Mapping[str, Scalar] | None = None,
    ) -> CompiledStep:
        """Compile an independent graph, without exposing the template cache.

        Metadata preview passes capture_external_stream=False to avoid touching
        a device. train_step separately caches unbound structural templates.
        The returned graph owns its resolved controls, without caching them.
        """
        step_context = self._resolve_step_context(phase, controls)
        optimizer_configs = self._optimizer_runtime.resolve(self.store.entries, self.optimizer_plan, step_context)
        batches = tuple(batches)
        plan = self._compile_step(batches, loss_fn, loss_scale=loss_scale,
                                  capture_external_stream=capture_external_stream, phase=phase)
        bindings = StepBindings(self.version, batches, loss_fn, loss_scale, step_context=step_context,
                                optimizer_configs=optimizer_configs)
        return replace(plan, graph=bind_step_graph(plan.graph, bindings))

    def _compile_step(
        self, batches: Sequence[Microbatch], loss_fn: Callable[[Any, Any], Any] | None,
        *, loss_scale: float, capture_external_stream: bool, phase: str,
        dynamic_step: bool = False, admitted: Any = None,
    ) -> CompiledStep:
        if not isinstance(capture_external_stream, bool):
            raise TypeError("capture_external_stream must be a bool")
        selected = self._validate_step(batches, loss_fn, loss_scale, phase) if admitted is None else admitted
        return compile_training_step(StepCompileRequest(
            store=self.store, invocations=selected.invocations, config=selected.config,
            batches=tuple(batches), loss_fn=loss_fn, version=self.version,
            keys=self.keys, parameter_order=self.parameter_order,
            parameter_groups=self.parameter_groups, retained_keys=self.retained_keys,
            communicator=self.communicator, topology=self._mesh, layout_plan=self.layout_plan,
            pipeline=self.pipeline, pipeline_layout=self._pipeline_layout, scheduling=self.scheduling,
            block_plans=selected.block_plans, block_signature=selected.block_signature,
            communication_concurrency=self._communication_concurrency is not False,
            loss_scale=loss_scale, capture_external_stream=capture_external_stream,
            dynamic_step=dynamic_step,
            update_parameters=selected.behavior.update_parameters,
            cpu_optimizer_work=self._prepared_buffer_plan(phase=phase).optimizer_work,
            whole_owner_group=self._whole_owner_group,
        ))

    def _cached_step(
        self, batches: tuple[Microbatch, ...], loss_fn: Callable[[Any, Any], Any] | None,
        loss_scale: float, phase: str,
    ) -> _CachedStep:
        selected = self._validate_step(batches, loss_fn, loss_scale, phase)

        # A registered phase owns its immutable behavior schema and structure.
        # Runtime control values belong solely to fresh StepBindings.
        conflicts = ()
        if selected.behavior.update_parameters and self._storage_admission.mixed_device_buckets:
            disjoint = getattr(self.store, "optimizer_branches_disjoint", None)
            conflicts = tuple(bucket.id for bucket in self._storage_admission.mixed_device_buckets
                              if disjoint is None or not disjoint(bucket))
        key = (phase, len(batches), loss_fn is not None, conflicts,
               tuple((_payload_descriptor(batch.input), _payload_descriptor(batch.target)) for batch in batches))
        cached = self._plan_cache.get(key)
        if cached is None:
            template = self._compile_step(batches, loss_fn, loss_scale=loss_scale,
                                          capture_external_stream=False, phase=phase, dynamic_step=True,
                                          admitted=selected)
            cached = _CachedStep(template, template.graph.execution_signature())
            self._plan_cache[key] = cached
            while len(self._plan_cache) > self.plan_cache_size:
                self._plan_cache.popitem(last=False)
        else:
            if cached.template.graph.execution_signature() != cached.signature:
                raise RuntimeError("Cached template structure changed; rebuild the engine")
            self._plan_cache.move_to_end(key)
        self._resolve_cached_communication(cached)
        return cached

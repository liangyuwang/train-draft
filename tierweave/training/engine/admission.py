"""Prepared training metadata and cheap guards for repeated step admission.

StorageSignatures caches optimizer structure by immutable spec identity; an
explicit spec replacement is revalidated before its signature can be reused.
LayoutAdmission binds one invocation set to one physical layout configuration.
These caches retain metadata only, never inputs, autograd leaves or transfer
slots. Dynamic tensor/lease/version checks remain with their runtime owners.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ...core.cache import VersionedDict
from ..adapters.layouts import validate_invocation_layouts
from ..optimizers import get_optimizer
from ..optimizers.registry import CPU_DIRECT_KIND, builtin_calculation, independent_optimizer_commit
from ..optimizers.runtime import logical_shape
from ..state.layout import BucketLayout
from ..state.optimizer_buckets import cpu_adamw_split
from ..state.records import ParameterSpec


class StorageSignatures:
    """Reuse immutable storage descriptions without rebuilding optimizer plans."""

    def __init__(self, entries: Mapping[str, Any], buckets: Sequence[BucketLayout], rank: int,
                 *, compiled_optimizer: bool, certify_settings: bool = False) -> None:
        self._certify_settings = certify_settings
        self._records: dict[str, tuple[Any, ...]] = {}
        self._keys: tuple[str, ...] = ()
        self._signature: tuple[Any, ...] = ()
        self._entries: Any = None
        self._entries_revision: int | None = None
        # Only split owner buckets can change dependency order when a sibling's
        # commit callback or its underlying storage changes.
        mixed = []
        if not compiled_optimizer:
            for bucket in buckets:
                if (len(bucket.keys) < 2 or rank not in bucket.owner_ranks
                        or bucket.effective_gradient_reduction_device != "device"):
                    continue
                adamw, sibling = cpu_adamw_split(bucket, lambda key: entries[key].spec.optimizer)
                if adamw is None or sibling is None:
                    continue
                if all(builtin_calculation(entries[key].spec.optimizer.kind, commit=True) is not None
                       for key in sibling.keys):
                    mixed.append(bucket)
        self.mixed_device_buckets = tuple(mixed)
        self._mixed_device_keys = frozenset(key for bucket in mixed for key in bucket.keys)

    def read(self, entries: Mapping[str, Any], *, optimizer_plan: Any = None,
             compiled_optimizer: bool = False) -> tuple[Any, ...]:
        revision = entries.revision if isinstance(entries, VersionedDict) else None
        changed = ((entries is not self._entries or revision != self._entries_revision)
                   if revision is not None else entries.keys() != self._records.keys())
        if changed:
            self._keys = tuple(sorted(entries))
            self._records = {key: value for key, value in self._records.items() if key in entries}
        self._entries, self._entries_revision = entries, revision
        algorithm_guards: dict[tuple[str, bool], tuple[Any, ...]] = {}
        for key in self._keys:
            entry = entries[key]
            shape = logical_shape(entry)
            previous = self._records.get(key)
            algorithm = previous[4] if previous is not None and entry.spec is previous[0] else get_optimizer(entry.spec.optimizer)
            spec = entry.spec
            cpu_route = (not compiled_optimizer
                         and (spec.optimizer.kind == CPU_DIRECT_KIND or spec.gradient_residency == "cpu"
                              or getattr(spec, "host_gradient_reduction", False) or key in self._mixed_device_keys)
                         and getattr(spec, "master_weight_residency", "cpu") == "cpu"
                         and getattr(spec, "optimizer_state_residency", "cpu") == "cpu"
                         and (optimizer_plan is None or key not in optimizer_plan.tasks_by_key))
            guard_key = (spec.optimizer.kind, cpu_route)
            guard = algorithm_guards.get(guard_key)
            if guard is None:
                # This choice changes the host/device transfer slots as well as
                # the graph. Check once per algorithm before reusing storage.
                native = cpu_route and independent_optimizer_commit(spec.optimizer.kind)
                guard = (native, algorithm.recipe, algorithm.plan_generation,
                         algorithm.supports_independent_matrix_batches, algorithm.runtime_fields,
                         *(getattr(method, "__func__", method) for method in (
                             algorithm.plan_cache_key, algorithm.state_specs, algorithm.phases,
                             algorithm.cpu_offload_boundary, algorithm.workspace_bytes)))
                algorithm_guards[guard_key] = guard
            if (previous is not None and type(entry.spec) is ParameterSpec
                    and entry.spec is previous[0] and shape == previous[1]
                    and entry.optimizer_state.keys() == previous[2]
                    and previous[6] and guard == previous[5]):
                continue
            tasks = () if optimizer_plan is None else optimizer_plan.tasks_by_key.get(key, ())
            if tasks and any(task.optimizer != spec.optimizer for task in tasks):
                raise ValueError("Distributed optimizer configuration changed; rebuild its task plan and engine")
            if tasks and tasks[0].unit_layout is not None and not algorithm.supports_independent_matrix_batches:
                raise ValueError("Optimizer no longer declares independent matrix-batch semantics")
            math_shape = tasks[0].math_shape if tasks else shape
            plan = algorithm.plan(math_shape, spec.optimizer)
            if tasks and plan.signature != tasks[0].math_plan.signature:
                raise ValueError("Distributed optimizer mathematics changed; rebuild its task plan and storage")
            names = frozenset(entry.optimizer_state)
            descriptor = (
                key, shape, spec.dtype, spec.owner_rank, spec.residency.value,
                spec.gradient_residency, getattr(spec, "host_gradient_reduction", False), spec.optimizer.kind,
                getattr(spec.optimizer, "bindings", ()),
                getattr(spec, "master_weight_residency", "cpu"),
                getattr(spec, "optimizer_state_residency", "cpu"),
                getattr(spec, "grad_storage_dtype", "float32"),
                plan.signature,
                tuple(entry.optimizer_state),
                guard[0],
            )
            if self._certify_settings:
                # An agreed recipe may only vary through its per-step control bindings.
                descriptor += (spec.optimizer,)
            changed = changed or previous is None or descriptor != previous[3]
            cacheable = algorithm.plan_cache_key(spec.optimizer) is not None
            self._records[key] = (spec, shape, names, descriptor, algorithm, guard, cacheable)
        if changed:
            self._signature = tuple(self._records[key][3] for key in self._keys)
        return self._signature


class LayoutAdmission:
    """Validate storage interpretation once; call adapter guards on warm use."""

    def __init__(self, store: Any, calls: Sequence[Any]) -> None:
        self.calls = calls
        self.layouts = getattr(store, "parameter_layouts", ())
        self.weights = getattr(store, "weights", None)
        self.weight_layouts = getattr(self.weights, "parameter_layouts", ())
        self.plan = getattr(store, "layout_plan", None)
        self.keys = frozenset(store.entries)
        self.entries = store.entries
        self.entries_revision = (self.entries.revision if isinstance(self.entries, VersionedDict) else None)
        if self.layouts != self.weight_layouts:
            raise ValueError("Weight and gradient physical layout declarations differ")
        if self.plan is not None:
            local = tuple(layout for layout in self.plan.parameter_layouts
                          if set(layout.keys).issubset(store.entries))
            if local != self.layouts:
                raise ValueError("Runtime physical layouts differ from the allocated plan")
        validate_invocation_layouts(calls, self.layouts)
        self.blocks = tuple({id(call.block): call.block for call in calls}.values())
        self.declarations = tuple(getattr(block, "parameter_layouts", ()) for block in self.blocks)

    def matches(self, store: Any, calls: Sequence[Any]) -> bool:
        return (calls is self.calls and getattr(store, "parameter_layouts", ()) is self.layouts
                and getattr(store, "weights", None) is self.weights
                and getattr(self.weights, "parameter_layouts", ()) is self.weight_layouts
                and getattr(store, "layout_plan", None) is self.plan
                and ((store.entries is self.entries and store.entries.revision == self.entries_revision)
                     if self.entries_revision is not None else store.entries.keys() == self.keys))

    def check(self) -> None:
        for block, declared in zip(self.blocks, self.declarations):
            guard = getattr(block, "check_execution_contracts", None)
            if callable(guard):
                guard()
            else:
                # Unknown adapters retain their explicit validation behavior.
                validate = getattr(block, "validate_parameter_layouts", None)
                if callable(validate):
                    validate()
            current = getattr(block, "parameter_layouts", ())
            if current is not declared and current != declared:
                raise RuntimeError("Parameter layout declarations changed; rebuild the adapter and storage plan")


__all__ = ("LayoutAdmission", "StorageSignatures")

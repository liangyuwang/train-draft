"""Prepared training module topology and effect guards.

ModuleSchema discovers names and aliases once. Its guards inspect cached
owners and dictionaries without recursive discovery or descriptor rebuilding.
Parameter injection is shared through runtime.backends.module.
"""
from __future__ import annotations

from typing import Any

from ...core.module_effects import ForwardCallGuard, configuration_matches, get_forward_rng_contract


_ABSENT = object()
_FIELDS = ("_tierweave_component_info", "_tierweave_component_binding", "_tierweave_contracts_unknown",
           "parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter",
           "parallel_communication", "parallel_routing",
           "_tierweave_forward_rng", "_tierweave_parameter_sharding_contract")


class ModuleSchema:
    """Cached topology, schema and explicit metadata; never cached tensor data."""

    def __init__(self, module: Any, *, freeze_call: bool = False, recompute: bool = False) -> None:
        self.module = module
        named_modules = getattr(module, "named_modules", None)
        self.nodes = tuple(named_modules()) if callable(named_modules) else (("", module),)
        self.modules = tuple(child for _, child in self.nodes)
        self._standard = all(isinstance(getattr(child, "_modules", None), dict)
                             and isinstance(getattr(child, "_parameters", None), dict)
                             and isinstance(getattr(child, "_buffers", None), dict) for child in self.modules)
        self._topology = tuple((child, tuple(child._modules.items()), frozenset(child._parameters),
                                frozenset(child._buffers)) for child in self.modules) if self._standard else ()
        self._metadata = tuple((child, tuple(getattr(child, field, _ABSENT) for field in _FIELDS))
                               for child in self.modules)
        self._rng_guards = tuple(
            (child.get_submodule(path) if path else child, name, value)
            for child in self.modules for contract in (get_forward_rng_contract(child),)
            if contract is not None for path, name, value in contract.attributes
        )
        self._effect_hooks = ()
        self._effect_forwards = ()
        self.replay_rng = True
        contract = get_forward_rng_contract(module)
        rng_free = contract is not None and not contract.uses_rng
        declared = getattr(module, "_tierweave_forward_rng", None)
        calls = contract.call_guard if contract is not None else None
        if calls is None and (freeze_call or (recompute and declared is not None and not declared.uses_rng)):
            calls = ForwardCallGuard.capture(self.modules)
        self._frozen_calls = calls if freeze_call else None
        self._recompute_calls = (calls if recompute and not freeze_call
                                 and declared is not None and not declared.uses_rng else None)
        self._call_guards = tuple(
            (child, type(child), field, getattr(type(child), field, _ABSENT), child.__dict__.get(field, _ABSENT))
            for child in self.modules for field in (
                "__call__", "_call_impl", "_wrapped_call_impl", "_compiled_call_impl",
                "__getattr__", "__getattribute__", "__setattr__",
            )
        ) if freeze_call and self._frozen_calls is None else ()
        if freeze_call or rng_free:
            import torch.nn.modules.module as module_runtime

            hook_names = ("_forward_pre_hooks", "_forward_hooks")
            global_names = ("_global_forward_pre_hooks", "_global_forward_hooks")
            if freeze_call:
                hook_names += ("_forward_pre_hooks_with_kwargs", "_forward_hooks_with_kwargs",
                               "_forward_hooks_always_called", "_backward_pre_hooks", "_backward_hooks")
                global_names += tuple(name for name in (
                    "_global_forward_hooks_always_called", "_global_forward_hooks_with_kwargs",
                    "_global_forward_pre_hooks_with_kwargs", "_global_backward_pre_hooks", "_global_backward_hooks",
                ) if hasattr(module_runtime, name))
            if all(hasattr(module_runtime, name) for name in global_names):
                self._effect_hooks = tuple(
                    (child, name, tuple(getattr(child, name).items()))
                    for child in self.modules for name in hook_names
                ) + tuple((module_runtime, name, tuple(getattr(module_runtime, name).items()))
                          for name in global_names)
                self.replay_rng = not rng_free or any(entries for _, _, entries in self._effect_hooks)
                if self._frozen_calls is None:
                    self._effect_forwards = tuple(
                        (child, getattr(type(child), "forward", _ABSENT), child.__dict__.get("forward", _ABSENT))
                        for child in self.modules
                    )

    def recompute_calls(self) -> ForwardCallGuard | None:
        """Share call evidence across records while it describes the actual forward."""
        calls = self._recompute_calls
        if calls is not None and not calls.matches():
            # The declaration belonged to the previous implementation. Snapshot
            # RNG from this invocation onward, preserving older records' guards.
            calls = ForwardCallGuard.capture(self.modules)
            if calls is None:
                raise RuntimeError("Forward call changed to an opaque implementation; rebuild the adapter")
            self.replay_rng = True
            self._recompute_calls = calls
        return self._recompute_calls

    def check_topology(self) -> None:
        if not self._standard:
            named_modules = getattr(self.module, "named_modules", None)
            current = tuple(named_modules()) if callable(named_modules) else (("", self.module),)
            if len(current) != len(self.nodes) or any(
                path != old_path or child is not old_child
                for (path, child), (old_path, old_child) in zip(current, self.nodes)
            ):
                raise RuntimeError("Module topology or parameter layout declarations changed; rebuild the adapter")
            return
        for child, children, parameters, buffers in self._topology:
            actual = child._modules
            if (len(actual) != len(children) or any(
                    name != old_name or value is not old_value
                    for (name, value), (old_name, old_value) in zip(actual.items(), children))
                    or child._parameters.keys() != parameters or child._buffers.keys() != buffers
                    or any(value is not None for value in child._buffers.values())):
                raise RuntimeError("Module topology or parameter layout declarations changed; rebuild the adapter")

    def check_metadata(self) -> None:
        for child, values in self._metadata:
            for field, original in zip(_FIELDS, values):
                current = getattr(child, field, _ABSENT)
                if field == "_tierweave_forward_rng" and current is not original:
                    raise RuntimeError("Forward RNG declaration changed; rebuild the adapter")
                if current is not original and current != original:
                    if field == "_tierweave_parameter_sharding_contract":
                        raise RuntimeError("Parameter sharding declarations changed; rebuild the adapter")
                    if field == "parallel_process_group":
                        import torch.distributed as dist

                        before = dist.group.WORLD if original is None else original
                        after = dist.group.WORLD if current is None else current
                        if before is after:
                            continue
                        raise ValueError("Parallel module process-group handle differs from the declared binding")
                    raise RuntimeError("Component bindings changed or parallel module declarations changed; rebuild the adapter")
        for owner, field, original in self._rng_guards:
            if not configuration_matches(getattr(owner, field, _ABSENT), original):
                raise RuntimeError("Forward RNG attribute changed; rebuild the adapter")
        for owner, field, original in self._effect_hooks:
            current = getattr(owner, field)
            if len(current) != len(original) or any(
                    key != old_key or value is not old_value
                    for (key, value), (old_key, old_value) in zip(current.items(), original)):
                raise RuntimeError("Forward hook inventory changed; rebuild the adapter")
        for child, class_forward, instance_forward in self._effect_forwards:
            if (getattr(type(child), "forward", _ABSENT) is not class_forward
                    or child.__dict__.get("forward", _ABSENT) is not instance_forward):
                raise RuntimeError("Forward implementation changed; rebuild the adapter")
        for child, owner_type, field, class_value, instance_value in self._call_guards:
            if (type(child) is not owner_type or getattr(owner_type, field, _ABSENT) is not class_value
                    or child.__dict__.get(field, _ABSENT) is not instance_value):
                raise RuntimeError("Module call implementation changed; rebuild the adapter")
        if self._frozen_calls is not None and not self._frozen_calls.matches():
            raise RuntimeError("Module call implementation changed; rebuild the adapter")

    def training(self) -> tuple[bool, ...]:
        return tuple(child.training for child in self.modules)


__all__ = ("ModuleSchema",)

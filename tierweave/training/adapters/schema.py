"""Prepared training module topology and effect guards.

ModuleSchema discovers names and aliases once. Its guards inspect cached
owners and dictionaries without recursive discovery or descriptor rebuilding.
Parameter injection is shared through runtime.backends.module.
"""
from __future__ import annotations

from typing import Any

from ...core.module_effects import get_forward_rng_contract


_ABSENT = object()
_FIELDS = ("_tierweave_component_info", "_tierweave_component_binding", "_tierweave_contracts_unknown",
           "parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter",
           "parallel_communication", "parallel_routing",
           "_tierweave_forward_rng", "_tierweave_parameter_sharding_contract")


class ModuleSchema:
    """Cached topology, schema and explicit metadata; never cached tensor data."""

    def __init__(self, module: Any) -> None:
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
        if contract is not None and not contract.uses_rng:
            import torch.nn.modules.module as module_runtime

            global_names = ("_global_forward_pre_hooks", "_global_forward_hooks")
            if all(hasattr(module_runtime, name) for name in global_names):
                self._effect_hooks = tuple(
                    (child, name, tuple(getattr(child, name).items()))
                    for child in self.modules for name in ("_forward_pre_hooks", "_forward_hooks")
                ) + tuple((module_runtime, name, tuple(getattr(module_runtime, name).items()))
                          for name in global_names)
                self.replay_rng = any(entries for _, _, entries in self._effect_hooks)
                self._effect_forwards = tuple(
                    (child, getattr(type(child), "forward", _ABSENT), child.__dict__.get("forward", _ABSENT))
                    for child in self.modules
                )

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
            if getattr(owner, field, _ABSENT) != original:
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

    def training(self) -> tuple[bool, ...]:
        return tuple(child.training for child in self.modules)


__all__ = ("ModuleSchema",)

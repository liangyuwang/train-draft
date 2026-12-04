"""Prepared module topology and parameter injection for functional adapters.

ModuleSchema discovers names and aliases once. Its guards inspect cached
owners and dictionaries without recursive discovery or descriptor rebuilding.
ParameterInjection reuses owner/attribute paths, but saves/restores fresh tensor
references for each call; hooks and the module's ordinary __call__ stay active.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping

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


class ParameterInjection:
    """Pre-resolved ordinary registered parameters, with a generic fallback.

    This preserves the existing buffer-free, pure-module adapter contract.
    Owners may be parametrization submodules. Alias names resolve to one slot;
    all tensor/autograd values still belong to the current invocation.
    """

    def __init__(self, module: Any, names: Mapping[str, str], *, modules: tuple[Any, ...] = ()) -> None:
        self.module = module
        self.names = frozenset(names)
        self.slots: tuple[tuple[Any, str, str], ...] | None = None
        self._shapes = ()
        self._identities = ()
        self._alias_pattern = ()
        slots, owners = [], set()
        get_submodule = getattr(module, "get_submodule", None)
        if not callable(get_submodule) or not isinstance(getattr(module, "_parameters", None), dict):
            return
        from torch import nn

        if any(not isinstance(child, nn.Module)
               or type(child).__getattr__ is not nn.Module.__getattr__
               or type(child).__setattr__ is not nn.Module.__setattr__
               or type(child).__getattribute__ is not nn.Module.__getattribute__
               for child in modules or (module,)):
            # Dynamic attribute semantics may change path resolution across
            # calls. Keep PyTorch's full access/reparametrization protocol.
            return
        for name in names:
            path, _, attribute = name.rpartition(".")
            owner = get_submodule(path) if path else module
            if attribute not in getattr(owner, "_parameters", {}):
                return
            identity = (id(owner), attribute)
            if identity not in owners:
                slots.append((owner, attribute, name))
                owners.add(identity)
        self.slots = tuple(slots)
        self._shapes = tuple(tuple(owner._parameters[attribute].shape) for owner, attribute, _ in slots)
        self._identities = tuple(id(owner._parameters[attribute]) for owner, attribute, _ in slots)
        self._alias_pattern = self._aliases(self._identities)

    @staticmethod
    def _aliases(identities: tuple[int, ...]) -> tuple[int, ...]:
        seen = {}
        return tuple(seen.setdefault(identity, len(seen)) for identity in identities)

    def check_schema(self) -> None:
        """Permit placeholder movement/replacement while preserving shape and ties."""
        if self.slots is None:
            return
        changed = False
        for (owner, attribute, _), shape, identity in zip(self.slots, self._shapes, self._identities):
            parameter = owner._parameters.get(attribute)
            if parameter is None or tuple(parameter.shape) != shape:
                raise RuntimeError("Parameter schema or layout declarations changed; rebuild the adapter")
            changed |= id(parameter) != identity
        if changed:
            identities = tuple(id(owner._parameters[attribute]) for owner, attribute, _ in self.slots)
            if self._aliases(identities) != self._alias_pattern:
                raise RuntimeError("Parameter aliases changed; rebuild the adapter")
            self._identities = identities

    def __call__(self, parameters: Mapping[str, Any], input: Any) -> Any:
        if self.slots is None:
            import torch

            return torch.func.functional_call(self.module, parameters, (input,), tie_weights=True, strict=True)
        # Names are emitted by the prepared adapter, not arbitrary external input.
        # Keep the cheap key guard for callers of this internal protocol.
        if parameters.keys() != self.names:
            raise ValueError("Injected parameter names differ from the prepared module schema")
        with self._installed(parameters):
            return self.module(input)

    @contextmanager
    def _installed(self, parameters: Mapping[str, Any]) -> Iterator[None]:
        originals = []
        try:
            for owner, attribute, name in self.slots or ():
                originals.append((owner, attribute, owner._parameters[attribute]))
                owner._parameters[attribute] = parameters[name]
            yield
        finally:
            for owner, attribute, original in reversed(originals):
                owner._parameters[attribute] = original


__all__ = ("ModuleSchema", "ParameterInjection")

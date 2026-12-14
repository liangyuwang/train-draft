"""Prepared model snapshots and bounded live checks for inference adapters.

The guard owns model references and immutable configuration/layout evidence.
It never owns invocation tensors, injected parameters or backend resources.
Attribute access is prepared once; custom descriptors/providers keep their
normal validation path instead of being treated as static metadata.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import fields, is_dataclass
from inspect import getattr_static
import sys
from types import FunctionType, GetSetDescriptorType, MethodType
from typing import Any, Mapping, Sequence

from ...core.module_effects import ForwardRNGContract, binding_matches, module_binding
from ...core.parameter_layout import get_parameter_layout_contract, validate_parameter_layout_contract


_ABSENT = object()
_DYNAMIC = object()
_PLAIN_TYPES = (str, int, float, bool, type(None), tuple, frozenset, bytes)
_METADATA = ("_tierweave_component_info", "_tierweave_component_binding", "_tierweave_contracts_unknown",
             "_tierweave_parameter_sharding_contract", "parallel_group", "parallel_process_group",
             "parallel_signature", "parallel_adapter", "parallel_communication", "parallel_routing",
             "_tierweave_forward_rng", "cache_backend", "cache_specs", "cache_spec", "projection_backend", "moe_backend",
             "pipeline_layout", "paged_decode_graph", "_check_cache_blocks", "_check_cache_declaration")
_HOOKS = ("_forward_pre_hooks", "_forward_hooks", "_forward_hooks_with_kwargs",
          "_forward_pre_hooks_with_kwargs", "_forward_hooks_always_called",
          "_backward_pre_hooks", "_backward_hooks")
_STATE_CONFIGURATION = ("cache_key", "cache_spec_static", "cache_specs_static")
_LAYOUT_ATTRIBUTES = ("parameter_layout_contract", "_tierweave_parameter_layout_contract")
_PREPARED_ATTRIBUTES = ("forward", *_METADATA, *_LAYOUT_ATTRIBUTES)


def _configuration_value(value: Any) -> bool:
    return (type(value) in (str, int, float, bool, type(None))
            or isinstance(value, tuple) and all(_configuration_value(item) for item in value)
            or is_dataclass(value) and not isinstance(value, type)
            and getattr(type(value).__dataclass_params__, "frozen", False)
            and all(_configuration_value(getattr(value, field.name)) for field in fields(value)))


def _class_fields(namespace, names):
    absent = frozenset(names).difference(namespace)
    present = tuple((name, namespace[name]) for name in names if name not in absent)
    return namespace, absent, present


def _classes_current(mros, declarations):
    for kind, mro in mros.items():
        if kind.__mro__ is not mro:
            return False
    for namespace, absent, present in declarations:
        if not namespace.keys().isdisjoint(absent):
            return False
        for name, value in present:
            if namespace.get(name, _ABSENT) is not value:
                return False
    return True


class _DecodeModelGuard:
    """Recheck ordinary model bindings using observable dictionary revisions.

    Only a fully checked, hook-free model with ordinary attribute lookup can
    use this proof. Dictionary revisions certify references, never tensor
    geometry. Parameter shapes keep their separate injection-schema check.
    """

    @classmethod
    def prepare(cls, guards, revision):
        from torch import nn

        original_getattr = getattr(sys.modules.get("torch.fx._symbolic_trace"), "_orig_module_getattr", None)
        if (original_getattr is None or getattr_static(nn.Module, "__getattr__") is not original_getattr
                or guards.has_hooks):
            return None
        fields = {"training", "_modules", "_parameters", "_buffers", *_HOOKS, *_PREPARED_ATTRIBUTES}
        owners = {id(module) for _, module in guards.nodes}
        for owner, name, original, identity in guards._configuration_guards.values():
            # An equal replacement can contain mutable values, e.g. a scalar
            # Tensor comparing equal to an integer inside a tuple. Fall back
            # unless lookup still returns the original immutable binding.
            if (id(owner) not in owners or getattr_static(owner, name, _ABSENT) is not original
                    or not identity and type(original) not in (str, int, float, bool, type(None), tuple)):
                return None
            fields.add(name)
        plan = cls()
        plan.revision = revision
        plan.objects, plan.namespaces, plan.registries, plan.empty = [], [], [], []
        plan.classes, plan.bases = {}, {}
        records = {}
        for (module, kind, _, _, _, metadata), layout in zip(guards._modules, guards.layouts):
            if (type(module) is not kind or not plan._class(kind, fields, original_getattr)
                    or type(module.__dict__) is not dict or module.__dict__.get("training") is not False
                    or getattr_static(module, "parameter_layout_contract", None) is not None
                    or getattr_static(module, "_tierweave_parameter_layout_contract", None) is not layout[3]):
                return None
            namespace = module.__dict__
            plan.objects.append((module, kind, namespace))
            plan.namespaces.append(namespace)
            for name in ("_modules", "_parameters", "_buffers"):
                registry = namespace.get(name)
                if type(registry) is not dict or not registry.keys().isdisjoint(fields):
                    return None
                plan.registries.append(registry)
            for name in _HOOKS:
                hooks = namespace.get(name)
                if type(hooks) not in (dict, OrderedDict) or hooks:
                    return None
                plan.empty.append(hooks)
            for name, _, _, original, _ in metadata:
                value = namespace.get(name, _ABSENT)
                if value is _ABSENT or (type(type(value)) is type and type(value) in (*_PLAIN_TYPES, MethodType)):
                    continue
                # Bound class methods have an immutable __func__. An instance
                # record can gain its own __func__, changing its binding.
                if value is not original:
                    return None
                records[id(value)] = value
        for value in records.values():
            kind = type(value)
            if (not plan._class(kind, {"__func__"}, _ABSENT)
                    or getattr_static(value, "__func__", _ABSENT) is not _ABSENT):
                return None
            namespace = getattr(value, "__dict__", None)
            if namespace is not None:
                if type(namespace) is not dict:
                    return None
                plan.namespaces.append(namespace)
            plan.objects.append((value, kind, namespace))
        plan.global_hooks = tuple((owner, name, getattr(owner, name)) for owner, name, _ in guards._hooks
                                  if name.startswith("_global"))
        if any(type(mapping) not in (dict, OrderedDict) for _, _, mapping in plan.global_hooks):
            return None
        # Some CPython/Torch watchers ignore CLONED when an empty target
        # updates from another dict. Test empty mappings directly. A nonempty
        # target must first be cleared (a version change) before such a clone.
        plan.empty.extend(mapping for mapping in (*plan.namespaces, *plan.registries) if not mapping)
        plan.namespaces = tuple(mapping for mapping in plan.namespaces if mapping)
        plan.registries = tuple(mapping for mapping in plan.registries if mapping)
        plan.namespace_versions = plan.versions(plan.namespaces)
        plan.registry_versions = plan.versions(plan.registries)
        if plan.namespace_versions is None or plan.registry_versions is None:
            return None
        plan.class_fields = tuple(_class_fields(ns, names) for ns, names in plan.bases.values())
        del plan.bases
        return plan

    def _class(self, kind, fields, missing):
        if type(kind) is not type or getattr_static(kind, "__getattr__", _ABSENT) is not missing:
            return False
        if kind in self.classes:
            return True
        lookup = getattr_static(kind, "__getattribute__")
        if lookup is not object.__getattribute__ and lookup is not tuple.__getattribute__:
            return False
        names = fields | {"__getattribute__", "__getattr__", "__dict__"}
        for base in kind.__mro__:
            namespace = vars(base)
            if "__dict__" in namespace and type(namespace["__dict__"]) is not GetSetDescriptorType:
                return False
            for name in fields.intersection(namespace):
                value_type = type(namespace[name])
                if type(value_type) is not type or value_type not in (*_PLAIN_TYPES, FunctionType):
                    return False
            tracked = self.bases.setdefault(base, (namespace, set()))[1]
            tracked.update(names)
        self.classes[kind] = kind.__mro__
        return True

    def versions(self, mappings):
        try:
            return tuple(map(self.revision, mappings))
        except (RuntimeError, SystemError, TypeError, ValueError):
            # Dictionary watchers are optional on some Torch/Python builds.
            return None

    def bindings_current(self):
        if not _classes_current(self.classes, self.class_fields):
            return False
        for obj, kind, namespace in self.objects:
            if type(obj) is not kind or (namespace is not None and obj.__dict__ is not namespace):
                return False
        return (self.versions(self.namespaces) == self.namespace_versions and not any(self.empty)
                and all(getattr(owner, name) is mapping and not mapping
                        for owner, name, mapping in self.global_hooks))


class PreparedModelGuards:
    """One adapter's model snapshot and prepared attribute comparison plan.

    ``nodes`` is the adapter's already discovered module tree. Layout records
    retain that path, module, class, validated contract and two prepared lookup
    defaults; parameter-pack preparation consumes the same validated contracts.
    Model-family adapters may add their explicit configuration requirements
    before execution through ``add_attributes``.
    """

    def __init__(self, module: Any, nodes: tuple[tuple[str, Any], ...], *,
                 guard_attributes: Sequence[tuple[str, str]] = ()) -> None:
        import torch
        import torch.nn.modules.module as module_runtime

        self.module, self.nodes = module, nodes
        self._decode_revision = self._decode_guard = None
        modules = tuple(child for _, child in nodes)
        self._attribute_defaults = {}
        self._class_mros = {}
        self._class_attributes = {}
        access = {id(child): self._prepare_attribute_access(child) for child in modules}
        self._modules = tuple(
            (child, type(child), tuple(child._modules.items()), tuple(child._parameters.items()), tuple(child._buffers.items()),
             tuple((name, *module_binding(getattr(child, name, _ABSENT)), access[id(child)][name])
                   for name in ("forward", *_METADATA)))
            for child in modules)
        self._configuration_guards: dict[tuple[int, str], tuple[Any, str, Any, bool]] = {}
        # Exact known implementations have explicit computation requirements.
        # Custom subclasses supply their own declarations; unrelated fields are
        # never inferred from __dict__, scalar types or dataclass types.
        torch_configuration = {
            torch.nn.Embedding: ("padding_idx", "max_norm", "norm_type"),
            torch.nn.Dropout: ("p", "inplace"),
            torch.nn.RMSNorm: ("eps", "normalized_shape"),
            torch.nn.LayerNorm: ("eps", "normalized_shape"),
            torch.nn.GELU: ("approximate",),
        }
        for child in modules:
            self.add_attributes(child, torch_configuration.get(type(child), ()))
            self.add_attributes(child, tuple(name for name in _STATE_CONFIGURATION if hasattr(child, name)))
            contract = getattr(child, "_tierweave_forward_rng", None)
            if contract is not None:
                if not isinstance(contract, ForwardRNGContract):
                    raise TypeError("Forward RNG declaration must be a ForwardRNGContract or None")
                # Reuse only the explicit attribute list, not the RNG proof.
                # Capture current configuration even if declaration-time values
                # changed before this adapter was constructed.
                for path, name, _ in contract.attributes:
                    owner = child.get_submodule(path) if path else child
                    self.add_attributes(owner, (name,))
        for declaration in guard_attributes:
            if (not isinstance(declaration, tuple) or len(declaration) != 2
                    or any(not isinstance(item, str) for item in declaration)):
                raise TypeError("guard_attributes requires (module path, attribute name) pairs")
            path, name = declaration
            self.add_attributes(module.get_submodule(path) if path else module, (name,))
        self._hooks = tuple((child, name, tuple(getattr(child, name).items()))
                            for child in modules for name in _HOOKS if hasattr(child, name))
        self._hooks += tuple((module_runtime, name, tuple(getattr(module_runtime, name).items()))
                             for name in ("_global_forward_pre_hooks", "_global_forward_hooks")
                             if hasattr(module_runtime, name))
        layouts = []
        for path, child in nodes:
            contract = validate_parameter_layout_contract(child)
            layouts.append((path, child, type(child), contract,
                            *(access[id(child)][name] for name in _LAYOUT_ATTRIBUTES)))
        self.layouts = tuple(layouts)

    @property
    def has_hooks(self) -> bool:
        """Whether the admitted module tree or its global dispatch has hooks."""
        return any(callbacks for _, _, callbacks in self._hooks)

    def _prepare_attribute_access(self, module: Any) -> Mapping[str, Any]:
        """Cache ordinary Python lookup without changing module dictionaries.

        Relevant class slots are shared guards. Descriptors, custom attribute
        handlers and registered tensor/child names keep normal getattr semantics.
        A changed class only invalidates this shortcut, not the expected values.
        """
        from torch import nn

        cls = type(module)
        defaults = self._attribute_defaults.get(cls)
        if defaults is None:
            defaults = dict.fromkeys(_PREPARED_ATTRIBUTES, _DYNAMIC)
            mro = cls.__mro__
            dictionary = next((vars(base)["__dict__"] for base in mro if "__dict__" in vars(base)), None)
            if (type(cls) is type and cls.__getattribute__ is nn.Module.__getattribute__
                    and cls.__getattr__ is nn.Module.__getattr__
                    and type(dictionary) is GetSetDescriptorType):
                self._class_mros[cls] = mro
                names = (*_PREPARED_ATTRIBUTES, "__getattribute__", "__getattr__", "__dict__")
                for base in mro:
                    if base not in self._class_attributes:
                        namespace = vars(base)
                        self._class_attributes[base] = _class_fields(namespace, names)
                for name in _PREPARED_ATTRIBUTES:
                    value = next((vars(base)[name] for base in mro if name in vars(base)), _ABSENT)
                    if value is _ABSENT or type(value) in (*_PLAIN_TYPES, FunctionType):
                        defaults[name] = value
            self._attribute_defaults[cls] = defaults
        return {name: (_DYNAMIC if any(name in registry for registry in
                                      (module._parameters, module._buffers, module._modules)) else value)
                for name, value in defaults.items()}

    def _attribute_classes_current(self) -> bool:
        return _classes_current(self._class_mros, self._class_attributes.values())

    def add_attributes(self, owner: Any, names: Sequence[str]) -> None:
        """Resolve an adapter's explicit configuration requirements at setup."""
        for name in names:
            if not name:
                raise ValueError("Configuration guard attribute names must be nonempty")
            value = getattr(owner, name)
            if not _configuration_value(value):
                raise TypeError("Guarded configuration must contain immutable scalar, tuple or frozen-dataclass values")
            self._configuration_guards[id(owner), name] = (owner, name, value, is_dataclass(value))
        self._decode_guard = None

    def enable_decode_guard(self):
        """Enable optional revision checks only after local model graph preparation."""
        import torch

        native = getattr(getattr(getattr(torch, "_C", None), "_dynamo", None), "guards", None)
        revision = getattr(native, "dict_version", None)
        if sys.implementation.name == "cpython" and callable(revision):
            probe = {"field": False}
            try:
                before = revision(probe)
                probe["field"] = True
                if type(before) is not int or revision(probe) == before:
                    return
            except (RuntimeError, SystemError, TypeError, ValueError):
                return
            self._decode_revision = revision
            self.check(dynamic_topology=False)

    def release_decode_guard(self):
        self._decode_guard = self._decode_revision = None

    def check(self, *, dynamic_topology: bool) -> None:
        guard = self._decode_guard
        same_bindings = guard is not None and not dynamic_topology and guard.bindings_current()
        versions = guard.versions(guard.registries) if same_bindings else None
        if versions is not None and versions == guard.registry_versions:
            return
        # Collect fresh evidence *before* full validation. A dynamic provider
        # that writes during validation must never certify its resulting state.
        candidate = None
        if not same_bindings and not dynamic_topology and self._decode_revision is not None:
            candidate = _DecodeModelGuard.prepare(self, self._decode_revision)
        if dynamic_topology:
            current = tuple(self.module.named_modules())
            if len(current) != len(self.nodes) or any(
                    path != old_path or child is not old for (path, child), (old_path, old) in zip(current, self.nodes)):
                raise RuntimeError("Model topology changed; rebuild the inference adapter")
        classes_current = self._attribute_classes_current()
        for child, cls, children, parameters, buffers, metadata in self._modules:
            if child.training:
                raise RuntimeError("Model mode or implementation changed; rebuild the inference adapter")
            for current, previous in ((child._modules, children), (child._parameters, parameters), (child._buffers, buffers)):
                if len(current) != len(previous):
                    raise RuntimeError("Model structure changed; rebuild the inference adapter")
                if previous:
                    for (name, value), (old_name, old) in zip(current.items(), previous):
                        if name != old_name or value is not old:
                            raise RuntimeError("Model structure changed; rebuild the inference adapter")
            direct = classes_current and type(child) is cls and cls in self._class_mros
            namespace = child.__dict__ if direct else None
            direct = direct and type(namespace) is dict
            for name, implementation, receiver, original, default in metadata:
                if direct and default is not _DYNAMIC:
                    current = namespace.get(name, default)
                    if current is _ABSENT and original is _ABSENT:
                        continue
                    # Only functions read through the class bind to the child.
                    if type(current) is FunctionType and name not in namespace:
                        if current is implementation and receiver is child and original is None:
                            continue
                    elif type(current) in _PLAIN_TYPES and current is original and receiver is None:
                        continue
                if not binding_matches(getattr(child, name, _ABSENT), implementation, receiver, original):
                    kind = "mode or implementation" if name == "forward" else "metadata"
                    raise RuntimeError(f"Model {kind} changed; rebuild the inference adapter")
        for owner, name, original, identity in self._configuration_guards.values():
            current = getattr(owner, name, _ABSENT)
            changed = (current is not original if identity
                       else type(current) is not type(original) or current != original)
            if changed:
                raise RuntimeError(f"Model configuration attribute {name!r} changed; rebuild the inference adapter")
        for owner, name, original in self._hooks:
            current = getattr(owner, name)
            if len(current) != len(original):
                raise RuntimeError("Model hooks changed; rebuild the inference adapter")
            if original:
                for (key, callback), (previous, old) in zip(current.items(), original):
                    if key != previous or callback is not old:
                        raise RuntimeError("Model hooks changed; rebuild the inference adapter")
        for _, module, cls, original, provider, declaration in self.layouts:
            if (classes_current and type(module) is cls
                    and provider is not _DYNAMIC and declaration is not _DYNAMIC):
                namespace = module.__dict__
                if type(namespace) is dict:
                    current_provider = namespace.get("parameter_layout_contract", provider)
                    current = namespace.get("_tierweave_parameter_layout_contract", declaration)
                    if ((current_provider is _ABSENT or current_provider is None)
                            and (current is original or current is _ABSENT and original is None)):
                        continue
            current = get_parameter_layout_contract(module)
            if current is not original and current != original:
                raise RuntimeError("Parameter layout declarations changed; rebuild the inference adapter")
        if same_bindings and versions is not None:
            # Ordinary parameter injection restores the original slots after
            # prefill, but its temporary writes advance registry revisions.
            guard.registry_versions = versions
        elif self._decode_revision is not None and not dynamic_topology:
            self._decode_guard = candidate
            if candidate is None:
                self._decode_revision = None

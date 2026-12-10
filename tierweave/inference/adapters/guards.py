"""Prepared model snapshots and bounded live checks for inference adapters.

The guard owns model references and immutable configuration/layout evidence.
It never owns invocation tensors, injected parameters or backend resources.
Attribute access is prepared once; custom descriptors/providers keep their
normal validation path instead of being treated as static metadata.
"""
from __future__ import annotations

from dataclasses import fields, is_dataclass
from types import FunctionType, GetSetDescriptorType, MethodType
from typing import Any, Mapping, Sequence

from ...core.module_effects import ForwardRNGContract
from ...core.parameter_layout import get_parameter_layout_contract, validate_parameter_layout_contract


_ABSENT = object()
_DYNAMIC = object()
_PLAIN_TYPES = (str, int, float, bool, type(None), tuple, frozenset, bytes)
_IDENTITY_TYPES = (*_PLAIN_TYPES, FunctionType, MethodType)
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


def _identity(value: Any) -> Any:
    return getattr(value, "__func__", value)


def _configuration_value(value: Any) -> bool:
    return (type(value) in (str, int, float, bool, type(None))
            or isinstance(value, tuple) and all(_configuration_value(item) for item in value)
            or is_dataclass(value) and not isinstance(value, type)
            and getattr(type(value).__dataclass_params__, "frozen", False)
            and all(_configuration_value(getattr(value, field.name)) for field in fields(value)))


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
        modules = tuple(child for _, child in nodes)
        self._attribute_defaults = {}
        self._class_mros = {}
        self._class_attributes = {}
        access = {id(child): self._prepare_attribute_access(child) for child in modules}
        self._modules = tuple(
            (child, type(child), tuple(child._modules.items()), tuple(child._parameters.items()), tuple(child._buffers.items()),
             tuple((name, _identity(getattr(child, name, _ABSENT)), access[id(child)][name])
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
                        absent = frozenset(name for name in names if name not in namespace)
                        present = tuple((name, namespace[name]) for name in names if name in namespace)
                        self._class_attributes[base] = namespace, absent, present
                for name in _PREPARED_ATTRIBUTES:
                    value = next((vars(base)[name] for base in mro if name in vars(base)), _ABSENT)
                    if value is _ABSENT or type(value) in (*_PLAIN_TYPES, FunctionType):
                        defaults[name] = value
            self._attribute_defaults[cls] = defaults
        return {name: (_DYNAMIC if any(name in registry for registry in
                                      (module._parameters, module._buffers, module._modules)) else value)
                for name, value in defaults.items()}

    def _attribute_classes_current(self) -> bool:
        for cls, mro in self._class_mros.items():
            if cls.__mro__ is not mro:
                return False
        for namespace, absent, present in self._class_attributes.values():
            # A class namespace is a live mapping proxy, including new descriptors.
            if not namespace.keys().isdisjoint(absent):
                return False
            for name, original in present:
                if namespace.get(name, _ABSENT) is not original:
                    return False
        return True

    def add_attributes(self, owner: Any, names: Sequence[str]) -> None:
        """Resolve an adapter's explicit configuration requirements at setup."""
        for name in names:
            if not name:
                raise ValueError("Configuration guard attribute names must be nonempty")
            value = getattr(owner, name)
            if not _configuration_value(value):
                raise TypeError("Guarded configuration must contain immutable scalar, tuple or frozen-dataclass values")
            self._configuration_guards[id(owner), name] = (owner, name, value, is_dataclass(value))

    def check(self, *, dynamic_topology: bool) -> None:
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
            for name, original, default in metadata:
                if direct and default is not _DYNAMIC:
                    current = namespace.get(name, default)
                    if current is _ABSENT and original is _ABSENT:
                        continue
                    if type(current) in _IDENTITY_TYPES and _identity(current) is original:
                        continue
                if _identity(getattr(child, name, _ABSENT)) is not original:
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

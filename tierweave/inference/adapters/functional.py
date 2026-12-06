"""Prepared Torch computation binding, independent of a particular model family."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import fields, is_dataclass
from types import FunctionType, GetSetDescriptorType, MappingProxyType, MethodType
from typing import Any, Callable, Mapping, Sequence

from ...core.model_state import KVCacheSpec
from ...core.weights import WEIGHT_STORAGE_DTYPES
from ...core.module_effects import ForwardRNGContract
from ...core.parameter_execution import ParameterCheckPlan, bind_parameter_checks
from ...core.parameter_layout import bind_parameter_views, get_parameter_layout_contract, validate_parameter_layout_contract
from ...runtime.backends.module import ParameterInjection
from ...runtime.parameter_layout import packed_view
from ..contracts import ModelLimits, TensorParallelExecution


_ABSENT = object()
_DYNAMIC = object()
_PLAIN_TYPES = (str, int, float, bool, type(None), tuple, frozenset, bytes)
_IDENTITY_TYPES = (*_PLAIN_TYPES, FunctionType, MethodType)
_METADATA = ("_tierweave_component_info", "_tierweave_component_binding", "_tierweave_contracts_unknown",
             "_tierweave_parameter_sharding_contract", "parallel_group", "parallel_process_group",
             "parallel_signature", "parallel_adapter", "parallel_communication", "parallel_routing",
             "_tierweave_forward_rng", "cache_backend", "cache_specs", "cache_spec", "projection_backend", "moe_backend")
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


def _cached_kwargs(positions: Any, cache: Mapping[str, Any]) -> Mapping[str, Any]:
    return {"positions": positions, "cache": cache}


class TorchModelAdapter:
    """Adapt an eval Torch module using explicit limits, state and call mapping.

    No ``model.config`` or ``model.cache_specs`` method is required. ``call_kwargs``
    translates explicit positions/cache to the module's keyword arguments.
    Registered buffers are frozen computation inputs, copied once at prepare;
    mutation during forward is rejected. Models must not mutate parameters or
    unguarded computation settings. Diagnostic counters are not computation
    settings. ``guard_attributes`` names additional (module path, attribute)
    pairs whose immutable configuration values must remain fixed. One prepared
    adapter belongs to one engine. ``prepare_compute`` may create an owned
    resource exposing bind(lease), nbytes and close; it is bound only during
    forward and retired after runtime completion, independently of KV backends.

    ``parameter_dtypes`` overrides individual canonical parameter names. The
    optional ``dtype`` only supplies the default for ordinary floating weights;
    otherwise each physical parameter keeps its own dtype. ``output_dtype`` and
    ``cache_dtype`` are independent; a unique ordinary parameter dtype can supply
    their defaults. Floating scales require explicit overrides when using a
    dense default. Buffers preserve their source dtype unless ``buffer_dtypes``
    explicitly names a canonical buffer. Tied aliases share one declaration.

    Prepared descriptions retain module references, names, layouts and guards.
    They never retain invocation tensors or leases. Kernel backends and copied
    buffers are bounded by the fixed model and counted in ``nbytes``; close clears
    them only after the engine has observed completion.
    """

    def __init__(self, module: Any, *, limits: ModelLimits, cache_specs: Sequence[KVCacheSpec],
                 dtype: Any = None, parameter_names: Mapping[str, str] | None = None,
                 parameter_dtypes: Mapping[str, Any] | None = None,
                 output_dtype: Any = None, cache_dtype: Any = None,
                 buffer_dtypes: Mapping[str, Any] | None = None,
                 call_kwargs: Callable[[Any, Mapping[str, Any]], Mapping[str, Any]] = _cached_kwargs,
                 prepare_backends: Callable[[Any], Mapping[str, Any]] | None = None,
                 prepare_compute: Callable[[Any], Any] | None = None,
                 parallel: TensorParallelExecution | None = None,
                 guard_attributes: Sequence[tuple[str, str]] = ()) -> None:
        import torch
        import torch.nn.modules.module as module_runtime

        if not isinstance(limits, ModelLimits):
            raise TypeError("limits must be explicit ModelLimits")
        if parallel is not None and not isinstance(parallel, TensorParallelExecution):
            raise TypeError("parallel must be a prepared TensorParallelExecution")
        self.parallel = parallel
        specs = tuple(cache_specs)
        if not specs or any(not isinstance(spec, KVCacheSpec) for spec in specs):
            raise TypeError("cache_specs must explicitly declare KVCacheSpec values")
        if len({spec.key for spec in specs}) != len(specs):
            raise ValueError("Cache state identities must be unique")
        if (not callable(call_kwargs) or prepare_backends is not None and not callable(prepare_backends)
                or prepare_compute is not None and not callable(prepare_compute)):
            raise TypeError("Call mapping and backend preparation must be callable")
        self.module, self.limits, self.cache_specs = module, limits, specs
        self._nodes = tuple(module.named_modules())
        modules = tuple(child for _, child in self._nodes)
        if any(child.training for child in modules):
            raise ValueError("Inference requires an eval model; call model.eval() before adapting it")
        parameters = dict(module.named_parameters())
        if not parameters:
            raise ValueError("Inference requires model parameters")
        dense_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        if dtype is not None and dtype not in dense_dtypes:
            raise ValueError("Default dense parameter dtype must be float16, bfloat16 or float32")
        if parameter_dtypes is not None and not isinstance(parameter_dtypes, Mapping):
            raise TypeError("parameter_dtypes must map canonical parameter names to torch dtypes")
        requested_dtypes = {} if parameter_dtypes is None else dict(parameter_dtypes)
        if requested_dtypes.keys() - parameters.keys():
            raise ValueError("parameter_dtypes must name canonical model parameters")
        resolved_dtypes = {
            name: requested_dtypes.get(name, dtype if dtype is not None and value.dtype in dense_dtypes else value.dtype)
            for name, value in parameters.items()
        }
        if any(not isinstance(value, torch.dtype) or str(value).removeprefix("torch.") not in WEIGHT_STORAGE_DTYPES
               for value in resolved_dtypes.values()):
            raise ValueError("Unsupported parameter storage dtype")
        self.parameter_dtypes = MappingProxyType(resolved_dtypes)
        ordinary = {value for value in resolved_dtypes.values() if value in dense_dtypes}
        inferred = next(iter(ordinary)) if len(ordinary) == 1 else None
        self.output_dtype = inferred if output_dtype is None else output_dtype
        self.cache_dtype = inferred if cache_dtype is None else cache_dtype
        if self.output_dtype not in dense_dtypes or self.cache_dtype not in dense_dtypes:
            raise ValueError("output_dtype and cache_dtype require explicit float16, bfloat16 or float32 "
                             "when parameter dtypes are mixed or contain no ordinary floating dtype")
        names = dict(parameter_names) if parameter_names is not None else {name: name for name in parameters}
        if (set(names) != set(parameters) or any(type(name) is not str or not name or name.strip() != name
                                               for name in names.values())
                or len(set(names.values())) != len(names)):
            raise ValueError("parameter_names must map every unique parameter to a distinct nonempty weight key")
        self.parameters = MappingProxyType(parameters)
        self.parameter_names = MappingProxyType(names)
        self.parameter_keys = tuple(names.values())
        canonical = {id(value): name for name, value in parameters.items()}
        self._aliases = {name: names[canonical[id(value)]]
                         for name, value in module.named_parameters(remove_duplicate=False)}
        self._original_buffers = dict(module.named_buffers(remove_duplicate=False))
        buffers = dict(module.named_buffers())
        if buffer_dtypes is not None and not isinstance(buffer_dtypes, Mapping):
            raise TypeError("buffer_dtypes must map canonical buffer names to torch dtypes")
        requested_buffers = {} if buffer_dtypes is None else dict(buffer_dtypes)
        if requested_buffers.keys() - buffers.keys():
            raise ValueError("buffer_dtypes must name canonical model buffers")
        resolved_buffers = {name: requested_buffers.get(name, value.dtype) for name, value in buffers.items()}
        if any(not isinstance(value, torch.dtype) for value in resolved_buffers.values()):
            raise ValueError("Buffer dtypes must be torch dtype values")
        self.buffer_dtypes = MappingProxyType(resolved_buffers)
        self._buffer_dtypes = {id(value): resolved_buffers[name] for name, value in buffers.items()}
        self._injection = ParameterInjection(module, self._aliases, modules=modules,
                                             buffer_names=tuple(self._original_buffers))
        self._call_kwargs = call_kwargs
        self._prepare_backends = prepare_backends
        self._prepare_compute = prepare_compute
        self._compute = None
        self._buffers: dict[str, Any] = {}
        self._buffer_versions: tuple[Any, ...] = ()
        self.cache_backends: Mapping[str, Any] = MappingProxyType({})
        self._device = None
        self._closed = False
        self._attribute_defaults = {}
        self._class_mros = {}
        self._class_attributes = {}
        access = {id(child): self._prepare_attribute_access(child) for child in modules}
        self._guards = tuple(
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
            self._guard_attributes(child, torch_configuration.get(type(child), ()))
            self._guard_attributes(child, tuple(name for name in _STATE_CONFIGURATION if hasattr(child, name)))
            contract = getattr(child, "_tierweave_forward_rng", None)
            if contract is not None:
                if not isinstance(contract, ForwardRNGContract):
                    raise TypeError("Forward RNG declaration must be a ForwardRNGContract or None")
                # Reuse only the explicit attribute list, not the RNG proof.
                # Capture current configuration even if declaration-time values
                # changed before this adapter was constructed.
                for path, name, _ in contract.attributes:
                    owner = child.get_submodule(path) if path else child
                    self._guard_attributes(owner, (name,))
        for declaration in guard_attributes:
            if (not isinstance(declaration, tuple) or len(declaration) != 2
                    or any(not isinstance(item, str) for item in declaration)):
                raise TypeError("guard_attributes requires (module path, attribute name) pairs")
            path, name = declaration
            self._guard_attributes(module.get_submodule(path) if path else module, (name,))
        self._hooks = tuple((child, name, tuple(getattr(child, name).items()))
                            for child in modules for name in _HOOKS if hasattr(child, name))
        self._hooks += tuple((module_runtime, name, tuple(getattr(module_runtime, name).items()))
                             for name in ("_global_forward_pre_hooks", "_global_forward_hooks")
                             if hasattr(module_runtime, name))
        self._layouts, self._packs, checks, occupied = [], [], {}, set()
        for path, child in self._nodes:
            contract = validate_parameter_layout_contract(child)
            self._layouts.append((child, type(child), contract,
                                  *(access[id(child)][name] for name in _LAYOUT_ATTRIBUTES)))
            if contract is None:
                continue
            prefix = path + "." if path else ""
            checks[id(child)] = ParameterCheckPlan(tuple(prefix + item.key for item in contract.direct),
                tuple((pack.name, tuple(prefix + key for key in pack.keys)) for pack in contract.packs))
            for pack in contract.packs:
                binding = {key: self._aliases[prefix + key] for key in pack.keys}
                if occupied.intersection(binding.values()):
                    raise ValueError("Physical packs cannot overlap or duplicate tied parameter regions")
                occupied.update(binding.values())
                self._packs.append((id(child), pack.name, pack.bind(binding, name=prefix + pack.name)))
        self._parameter_checks = MappingProxyType(checks)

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
                        self._class_attributes[base] = tuple((name, namespace.get(name, _ABSENT)) for name in names)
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
        for cls, attributes in self._class_attributes.items():
            namespace = vars(cls)
            for name, original in attributes:
                if namespace.get(name, _ABSENT) is not original:
                    return False
        return True

    def _guard_attributes(self, owner: Any, names: Sequence[str]) -> None:
        """Resolve an adapter's explicit configuration requirements at setup."""
        for name in names:
            if not name:
                raise ValueError("Configuration guard attribute names must be nonempty")
            value = getattr(owner, name)
            if not _configuration_value(value):
                raise TypeError("Guarded configuration must contain immutable scalar, tuple or frozen-dataclass values")
            self._configuration_guards[id(owner), name] = (owner, name, value, is_dataclass(value))

    @property
    def nbytes(self) -> int:
        buffers = {id(value): value for value in self._buffers.values()}
        backends = {id(value): value for value in self.cache_backends.values() if value is not None}
        return (sum(value.numel() * value.element_size() for value in buffers.values())
                + sum(value.nbytes for value in backends.values())
                + (0 if self._compute is None else self._compute.nbytes))

    def prepare(self, device_operations: Any) -> None:
        import torch

        if self._closed or self._device is not None:
            raise RuntimeError("An adapter can be prepared for only one engine; create another adapter")
        self.check()
        self._device = device_operations.device
        by_identity = {}
        try:
            # Frozen computation buffers need version counters even if the
            # caller constructs its engine under an outer inference_mode scope.
            with torch.inference_mode(False), torch.no_grad():
                for name, value in self._original_buffers.items():
                    if id(value) not in by_identity:
                        by_identity[id(value)] = value.detach().to(
                            self._device, dtype=self._buffer_dtypes[id(value)], copy=True)
                    self._buffers[name] = by_identity[id(value)]
            self._buffer_versions = tuple((value, value._version) for value in by_identity.values())
            backends = {} if self._prepare_backends is None else dict(self._prepare_backends(device_operations))
            self.cache_backends = MappingProxyType(backends)
            if not set(backends).issubset(spec.key for spec in self.cache_specs):
                raise ValueError("Backend state identities must belong to the adapter's declared cache")
            if self._prepare_compute is not None:
                self._compute = self._prepare_compute(device_operations)
        except BaseException:
            self.close()
            raise

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("Inference adapter is closed")
        if self._injection.slots is None:
            current = tuple(self.module.named_modules())
            if len(current) != len(self._nodes) or any(
                    path != old_path or child is not old for (path, child), (old_path, old) in zip(current, self._nodes)):
                raise RuntimeError("Model topology changed; rebuild the inference adapter")
        classes_current = self._attribute_classes_current()
        for child, cls, children, parameters, buffers, metadata in self._guards:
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
        for module, cls, original, provider, declaration in self._layouts:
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
        self._injection.check_schema()

    def forward(self, tokens: Any, lease: Any, *, positions: Any, cache: Mapping[str, Any]) -> Any:
        import torch

        if self._closed or self._device is None:
            raise RuntimeError("Prepare the inference adapter before execution")
        if lease.released:
            raise RuntimeError("Inference requires a live weight lease")
        parameters = {name: lease.tensors[key] for name, key in self._aliases.items()}
        views = {(identifier, name): value for identifier, name, layout in self._packs
                 if (value := packed_view(lease.tensors, layout, strict=False)) is not None}
        compute = nullcontext() if self._compute is None else self._compute.bind(lease)
        with torch.inference_mode(), compute, bind_parameter_views(views), \
                bind_parameter_checks(self._parameter_checks, parameters, views):
            result = self._injection(parameters, tokens, buffers=self._buffers,
                                     kwargs=self._call_kwargs(positions, cache))
        if any(value._version != version for value, version in self._buffer_versions):
            raise RuntimeError("Inference model mutated a frozen computation buffer")
        if (not isinstance(result, torch.Tensor) or result.shape != (*tokens.shape, self.limits.vocab_size)
                or result.dtype != self.output_dtype or result.device != self._device):
            raise ValueError("Adapted model must return logits matching batch/query, vocabulary, dtype and device")
        return result

    def close(self) -> None:
        if self._closed:
            return
        for backend in {id(value): value for value in self.cache_backends.values() if value is not None}.values():
            backend.close()
        if self._compute is not None:
            self._compute.close()
            self._compute = None
        self.cache_backends = MappingProxyType({})
        self._buffers.clear()
        self._buffer_versions = ()
        self._prepare_backends = None
        self._prepare_compute = None
        self._closed = True


__all__ = ("TorchModelAdapter",)

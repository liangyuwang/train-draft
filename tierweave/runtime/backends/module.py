"""Prepared Torch parameter/buffer injection shared by execution adapters.

Only registered tensor substitution lives here. Training/inference own mode,
state mutation, precision, effect and completion policies. Warm ordinary modules
use resolved slots; custom attribute semantics retain strict functional_call.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator, Mapping, Sequence


class ParameterInjection:
    """Pre-resolved registered tensor slots with an ordinary Torch fallback.

    Names must cover the adapter's complete parameter schema, including aliases.
    Tensor values are fresh invocation inputs, never retained in this description.
    Hooks and ordinary module __call__ remain active, including on the fast path.
    """

    def __init__(self, module: Any, names: Mapping[str, str], *, modules: tuple[Any, ...] = (),
                 buffer_names: Sequence[str] = ()) -> None:
        self.module = module
        self._call = module
        self.names = frozenset(names)
        self.buffer_names = frozenset(buffer_names)
        self.slots: tuple[tuple[Any, str, str], ...] | None = None
        self.buffer_slots: tuple[tuple[Any, str, str], ...] = ()
        self._shapes = ()
        self._identities = ()
        self._alias_pattern = ()
        get_submodule = getattr(module, "get_submodule", None)
        if not callable(get_submodule) or not isinstance(getattr(module, "_parameters", None), dict):
            return
        from torch import nn

        if any(not isinstance(child, nn.Module)
               or type(child).__getattr__ is not nn.Module.__getattr__
               or type(child).__setattr__ is not nn.Module.__setattr__
               or type(child).__getattribute__ is not nn.Module.__getattribute__
               for child in modules or (module,)):
            return
        prepared = []
        for selected, registry in ((names, "_parameters"), (buffer_names, "_buffers")):
            slots, owners = [], set()
            for name in selected:
                path, _, attribute = name.rpartition(".")
                owner = get_submodule(path) if path else module
                if attribute not in getattr(owner, registry, {}):
                    return
                identity = (id(owner), attribute)
                if identity not in owners:
                    slots.append((owner, attribute, name))
                    owners.add(identity)
            prepared.append(tuple(slots))
        self.slots, self.buffer_slots = prepared
        self._shapes = tuple(tuple(owner._parameters[attribute].shape) for owner, attribute, _ in self.slots)
        self._identities = tuple(id(owner._parameters[attribute]) for owner, attribute, _ in self.slots)
        self._alias_pattern = self._aliases(self._identities)

    def compile(self, options: Mapping[str, Any]) -> None:
        """Prepare only the module call; installation and restoration stay eager.

        Compile caches belong to PyTorch and guard current tensor arguments.
        They must not freeze weights or capture lease storage in CUDA graphs.
        The adapter owns when this preparation is selected and its schema guards.
        """
        import torch

        if self.slots is None:
            raise ValueError("Compiled injection requires ordinary registered tensor slots")
        if not isinstance(options, Mapping):
            raise TypeError("compile_options must be a mapping or None")
        settings = dict(options)
        unknown = settings.keys() - {"backend", "fullgraph", "dynamic", "options"}
        if unknown:
            raise ValueError(f"Unsupported compile_options: {sorted(unknown)}")
        settings.setdefault("fullgraph", True)
        if type(settings["fullgraph"]) is not bool:
            raise TypeError("compile fullgraph must be bool")
        if settings.get("dynamic") is not None and type(settings["dynamic"]) is not bool:
            raise TypeError("compile dynamic must be bool or None")
        backend = settings.get("backend", "inductor")
        if not isinstance(backend, str) and not callable(backend):
            raise TypeError("compile backend must be a name or callable")
        if backend == "cudagraphs":
            raise ValueError("Compiled injection does not own CUDA graph storage lifetimes")
        if settings.get("options") is not None:
            if not isinstance(settings["options"], Mapping):
                raise TypeError("compile backend options must be a mapping")
            settings["options"] = dict(settings["options"])
        if backend == "inductor":
            native = dict(settings.get("options") or {})
            # Fresh inputs may reference recycled runtime slots. Keep parameters
            # dynamic and preserve the caller's ordinary generator operations.
            required = {"triton.cudagraphs": False, "freezing": False, "fallback_random": True}
            for name, value in required.items():
                if name in native and native[name] is not value:
                    raise ValueError(f"Compiled injection requires {name}={value}")
                native[name] = value
            settings["options"] = native
        module = self.module

        def calculate(input: Any, **kwargs: Any) -> Any:
            return module(input, **kwargs)

        # Dynamo caches per code object. Factories may create a distinct module
        # class for every layer, exhausting a shared forward's specialization
        # limit. Give each prepared region its own bounded cache without changing
        # module methods, aliases, effect declarations or global compiler limits.
        calculate.__code__ = calculate.__code__.replace()
        self._call = torch.compile(calculate, **settings)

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

    def __call__(self, parameters: Mapping[str, Any], input: Any, *,
                 buffers: Mapping[str, Any] | None = None,
                 kwargs: Mapping[str, Any] | None = None) -> Any:
        if self.slots is None:
            import torch

            values = parameters if buffers is None else (parameters, buffers)
            return torch.func.functional_call(self.module, values, (input,), kwargs,
                                              tie_weights=True, strict=True)
        if parameters.keys() != self.names:
            raise ValueError("Injected parameter names differ from the prepared module schema")
        if ({} if buffers is None else buffers).keys() != self.buffer_names:
            raise ValueError("Injected buffer names differ from the prepared module schema")
        with self._installed(parameters, buffers):
            return self._call(input, **({} if kwargs is None else kwargs))

    @contextmanager
    def _installed(self, parameters: Mapping[str, Any], buffers: Mapping[str, Any] | None) -> Iterator[None]:
        originals = []
        try:
            for slots, registry_name, tensors in ((self.slots, "_parameters", parameters),
                                                  (self.buffer_slots, "_buffers", buffers)):
                for owner, attribute, name in slots or ():
                    registry = getattr(owner, registry_name)
                    originals.append((registry, attribute, registry[attribute]))
                    registry[attribute] = tensors[name]
            yield
        finally:
            for registry, attribute, original in reversed(originals):
                registry[attribute] = original


__all__ = ("ParameterInjection",)

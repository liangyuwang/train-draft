"""Prepared Torch parameter/buffer injection shared by model adapters.

Callers own admission, mode and state policy. This mechanism installs current
tensors and restores the module on exit; native compilation lives separately.
"""
from __future__ import annotations

from contextlib import contextmanager
import sys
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
        from .compilation import compile_callable

        if self.slots is None:
            raise ValueError("Compiled injection requires ordinary registered tensor slots")
        self._call = compile_callable(self.module, options)

    def has_compiled_call(self, modules: Sequence[Any] = ()) -> bool:
        """Inspect native compilation at an adapter's preparation boundary.

        Adapters supply their already discovered module tree and decide which
        execution combinations to admit. This does not run on ordinary calls.
        """
        if self._call is not self.module:
            return True
        # Constructing OptimizedModule already loads Dynamo. Importing it just
        # to inspect eager models would also start optional kernel discovery.
        optimized = getattr(sys.modules.get("torch._dynamo"), "OptimizedModule", ())
        return any(isinstance(child, optimized)
                   or getattr(child, "_compiled_call_impl", None) is not None
                   or getattr(getattr(child, "forward", None), "_torchdynamo_orig_callable", None) is not None
                   for child in modules or (self.module,))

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

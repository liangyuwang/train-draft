"""Small construction API for component, block and whole-model factories.

Factories may return modules from external libraries. This module neither
imports those libraries nor decides their forward signatures or data flow.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence
from weakref import WeakValueDictionary

from .config import ComponentFactory, GPTComponents, GPTConfig
from .components import get_component_info, resolve_components
from ...core.parameter_layout import validate_parameter_layout_contract


BlockFactory = Callable[["GPTBuilder", int], Any]
ModelFactory = Callable[["GPTBuilder"], Any]


@dataclass(frozen=True)
class ExecutionPart:
    """An explicitly composed execution view with original parameter paths.

    ``module`` is an ordinary module whose registered children include all
    dependencies used by its forward. ``parameter_paths`` maps every local
    parameter name (including aliases) to its path in the declaring model or
    block. Views may register the original children without being registered
    back into that model, keeping checkpoint names and parameter identity.

    A sequence of parts must reproduce the declaring forward. The declaration
    does not infer residual connections, communication groups or state flow.
    Stateful views require their own adapter; the functional adapter supports
    pure views and permits shared parameter-free, buffer-free children only
    between explicitly declared parts.
    """

    id: str
    module: Any
    parameter_paths: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id or self.id.strip() != self.id:
            raise ValueError("Execution part ids must be nonempty trimmed strings")
        if not isinstance(self.parameter_paths, Mapping):
            raise TypeError("Execution part parameter_paths must be a mapping")
        paths = dict(self.parameter_paths)
        if any(not isinstance(path, str) or not path or path.strip() != path
               for pair in paths.items() for path in pair):
            raise ValueError("Execution part parameter paths must be nonempty trimmed strings")
        object.__setattr__(self, "parameter_paths", MappingProxyType(paths))


class GPTBuilder:
    """Construction-only context passed to block and model factories.

    ``component`` constructs a fresh module using global or per-layer choices.
    ``block`` delegates composition to the supplied block factory. A model
    factory owns its modules, forward inputs, intermediate state and data flow;
    the builder is not a runtime context or a mutable cache.
    """

    def __init__(
        self, config: GPTConfig, components: GPTComponents, block_factory: BlockFactory,
        *, layer_components: Sequence[GPTComponents] | None = None,
    ) -> None:
        if not isinstance(config, GPTConfig):
            raise TypeError("config must be a GPTConfig")
        if not isinstance(components, GPTComponents):
            raise TypeError("components must be GPTComponents")
        if not callable(block_factory):
            raise TypeError("block_factory must be callable")
        choices = ((components,) * config.num_layers if layer_components is None
                   else tuple(layer_components))
        if len(choices) != config.num_layers:
            raise ValueError("layer_components must contain one selection per layer")
        if any(not isinstance(choice, GPTComponents) for choice in choices):
            raise TypeError("layer_components must contain GPTComponents values")
        self.config = config
        self.components = components
        self.layer_components = choices
        self._factories = resolve_components(components)
        self._layer_factories = tuple(resolve_components(choice) for choice in choices)
        self._block_factory = block_factory
        self._component_modules: WeakValueDictionary[int, Any] = WeakValueDictionary()
        self._block_modules: WeakValueDictionary[int, Any] = WeakValueDictionary()

    def _with_components(self, overrides: Mapping[str, str | ComponentFactory]) -> GPTBuilder:
        # A view keeps factory-specific builder state and shares the freshness
        # trackers, so nested scopes cannot accidentally reuse live modules.
        scoped = copy(self)
        scoped.components = replace(self.components, **overrides)
        scoped.layer_components = tuple(replace(choice, **overrides) for choice in self.layer_components)
        scoped._factories = resolve_components(scoped.components)
        scoped._layer_factories = tuple(resolve_components(choice) for choice in scoped.layer_components)
        return scoped

    def _check_index(self, index: int) -> None:
        if type(index) is not int or not 0 <= index < self.config.num_layers:
            raise ValueError("layer_index must be an integer within the configured layers")

    @staticmethod
    def _modules(module: Any, kind: str) -> tuple[Any, ...]:
        from torch import nn

        if not isinstance(module, nn.Module):
            raise TypeError(f"GPT {kind} factory must return an nn.Module")
        return tuple(module.modules())

    def component(self, kind: str, *, layer_index: int | None = None) -> Any:
        factories = self._factories
        choices = self.components
        if layer_index is not None:
            self._check_index(layer_index)
            factories = self._layer_factories[layer_index]
            choices = self.layer_components[layer_index]
        if kind not in factories:
            raise ValueError(f"Unknown GPT component kind: {kind!r}")
        info = get_component_info(kind, getattr(choices, kind))
        module = factories[kind](self.config)
        children = self._modules(module, kind)
        layout = validate_parameter_layout_contract(module)
        if info is not None and info.parameter_layout_kind != "unknown":
            if layout is None:
                explicit_unknown = (hasattr(module, "_tierweave_parameter_layout_contract")
                                    or callable(getattr(module, "parameter_layout_contract", None)))
                if not explicit_unknown:
                    raise ValueError("A registered parameter layout requires an explicit instance contract")
            elif (layout.kind != info.parameter_layout_kind
                  or layout.recipe != info.parameter_layout_recipe):
                raise ValueError("Module parameter layout differs from its registered kind or recipe")
        if any(id(child) in self._component_modules for child in children):
            raise ValueError("GPT factories must return fresh modules for every component")
        self._component_modules.update((id(child), child) for child in children)
        if info is not None:
            module._tierweave_component_info = info
        return module

    def block(self, layer_index: int) -> Any:
        self._check_index(layer_index)
        module = self._block_factory(self, layer_index)
        children = self._modules(module, "block")
        if any(id(child) in self._block_modules for child in children):
            raise ValueError("GPT block factories must return fresh modules; share explicitly in the model")
        self._block_modules.update((id(child), child) for child in children)
        return module


__all__ = ("GPTBuilder", "BlockFactory", "ModelFactory", "ExecutionPart")

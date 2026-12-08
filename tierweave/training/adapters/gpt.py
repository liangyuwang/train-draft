"""Adapt explicitly declared model boundaries to the existing training path."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from ...modeling.gpt.components.registry import ComponentInfo
from ...modeling.gpt.composition import ExecutionPart
from .contracts import Invocation
from .functional import FunctionalBlock


def _functional_invocation(
    id: str, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
    compile_options: Mapping[str, Any] | None = None,
) -> Invocation:
    return Invocation(id, FunctionalBlock(module, parameter_names, activation_policy=activation_policy,
                                         compile_options=compile_options))


def _validate_training_components(module: Any, *, allow_parallel: bool) -> None:
    for _, child in module.named_modules():
        info = getattr(child, "_tierweave_component_info", None)
        if info is not None:
            if not isinstance(info, ComponentInfo):
                raise TypeError("Component capabilities must be ComponentInfo")
            if not info.supports("training"):
                raise ValueError(f"Component {info.kind}/{info.name} does not support training")
        if not allow_parallel and any(hasattr(child, marker) for marker in (
            "parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter",
        )):
            raise ValueError(
                "Communicating modules require make_parallel_invocation_factory() "
                "or a custom invocation_factory; the default FunctionalBlock cannot hide collectives"
            )


def gpt_invocations(
    model: Any, *, activation_policy: str = "recompute",
    invocation_factory: Callable[..., Invocation] | None = None,
    parameter_names: Mapping[str, str] | None = None,
    compile_options: Mapping[str, Any] | None = None,
) -> tuple[Invocation, ...]:
    """Adapt a model's declared Tensor chain, or its entire forward as one unit.

    ``execution_blocks()`` returns ordered ``(submodule_path, module)`` pairs or
    explicit ``ExecutionPart`` views whose composition must equal the model's
    forward. A view registers its actual dependencies as children and maps all
    local parameter names to original model paths. Pure, parameter-free and
    buffer-free children may be shared between explicit views (for example a
    residual Dropout); shared parameters cannot cross execution boundaries.
    Without this declaration,
    the whole model becomes one invocation named ``model``. Store keys always
    default to the model's full parameter paths, including in the whole-model
    case. ``parameter_names`` may explicitly map every model parameter path to
    a store key, for example to distinguish complementary TP shards. It must
    cover all names including aliases, map tied aliases to one key, and never
    map distinct parameters to the same key. This mapping does not determine
    replica groups or change a shard's mathematical optimizer requirements.
    The default adapter requires pure, buffer-free, single-Tensor boundaries
    and rejects communication declarations. Use the parallel invocation factory
    or a dedicated custom adapter for components with declared collectives.
    Registered component capabilities attached by GPTBuilder must include
    training, including when a custom invocation factory is supplied. Directly
    constructed and unregistered modules retain the caller's adapter contract.

    A custom ``invocation_factory(id, module, parameter_names,
    activation_policy=...)`` can supply another adapter and its communication
    contracts. It owns state, replay, gradient and asynchronous completion
    semantics, including any registered buffers; no distributed protocol is
    inferred from a component name. Parameters must remain trainable and untied
    between execution units. This helper never allocates or moves weights.

    ``compile_options`` selects optional calculation compilation in each existing
    execution unit. None preserves eager execution; a mapping is passed to the
    invocation factory, which must accept and honor it. Built-in factories use
    FunctionalBlock's compiled path without changing communication contracts.
    Execution declarations, not a fixed Transformer class, choose the region.
    """
    if activation_policy not in {"recompute", "retain"}:
        raise ValueError("Activation policy must be 'recompute' or 'retain'")
    if invocation_factory is not None and not callable(invocation_factory):
        raise TypeError("invocation_factory must be callable")
    if compile_options is not None and not isinstance(compile_options, Mapping):
        raise TypeError("compile_options must be a mapping or None")
    _validate_training_components(model, allow_parallel=invocation_factory is not None)
    declaration = getattr(model, "execution_blocks", None)
    if declaration is not None and not callable(declaration):
        raise TypeError("execution_blocks must be callable")
    parts = (("", model),) if declaration is None else tuple(declaration())
    if not parts:
        raise ValueError("execution_blocks must declare at least one execution unit")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if parameter_names is None:
        mapped_names = dict.fromkeys(parameters)
        aliases = {}
        for name, parameter in parameters.items():
            mapped_names[name] = aliases.setdefault(id(parameter), name)
    else:
        if not isinstance(parameter_names, Mapping):
            raise TypeError("parameter_names must map every model parameter path to a store key")
        mapped_names = dict(parameter_names)
        if set(mapped_names) != set(parameters):
            raise ValueError("parameter_names must cover all model parameter paths, including aliases")
        aliases, keys = {}, {}
        for name, key in mapped_names.items():
            if not isinstance(key, str) or not key or key.strip() != key:
                raise ValueError("Mapped parameter store keys must be nonempty trimmed strings")
            identity = id(parameters[name])
            if aliases.setdefault(identity, key) != key:
                raise ValueError("Tied parameter aliases must map to the same store key")
            if keys.setdefault(key, identity) != identity:
                raise ValueError("Distinct parameters cannot map to the same store key")
    if any(not parameter.requires_grad for parameter in parameters.values()):
        raise ValueError("gpt_invocations requires all model parameters to be trainable")
    if invocation_factory is None and list(model.named_buffers()):
        raise ValueError("gpt_invocations requires a buffer-free model")

    identities: dict[int, tuple[str, str]] = {}
    covered = set()
    paths = set()
    modules = {}
    specifications = []
    for part in parts:
        explicit = isinstance(part, ExecutionPart)
        if explicit:
            prefix, module = part.id, part.module
            from torch import nn

            if not isinstance(module, nn.Module):
                raise TypeError("ExecutionPart.module must be an nn.Module")
            _validate_training_components(module, allow_parallel=invocation_factory is not None)
            local_parameters = dict(module.named_parameters(remove_duplicate=False))
            if set(part.parameter_paths) != set(local_parameters):
                raise ValueError("ExecutionPart must map every local parameter path, including aliases")
            original_paths = part.parameter_paths
        else:
            if not isinstance(part, (tuple, list)) or len(part) != 2:
                raise ValueError("execution_blocks entries must be (submodule_path, module) pairs or ExecutionPart")
            prefix, module = part
            if not isinstance(prefix, str) or prefix.strip() != prefix:
                raise ValueError("Execution paths must be strings without surrounding whitespace")
            try:
                actual = model.get_submodule(prefix) if prefix else model
            except AttributeError as error:
                raise ValueError(f"Unknown execution submodule path: {prefix!r}") from error
            if actual is not module:
                raise ValueError("Execution paths must resolve to their declared model submodules")
            local_parameters = dict(module.named_parameters(remove_duplicate=False))
            original_paths = {name: f"{prefix}.{name}" if prefix else name for name in local_parameters}
        if prefix in paths or (not prefix and len(parts) != 1):
            raise ValueError("Execution paths must be unique; the root must be the only unit")
        paths.add(prefix)
        for child in module.modules():
            if id(child) in modules and not (
                explicit and modules[id(child)] and not tuple(child.parameters()) and not tuple(child.buffers())
            ):
                raise ValueError("Execution units must not contain overlapping modules with parameters or buffers")
            modules[id(child)] = explicit
        names = {}
        for name, parameter in local_parameters.items():
            key = original_paths[name]
            if key not in parameters or parameters[key] is not parameter:
                raise ValueError("GPT execution blocks must use their original model parameter paths")
            covered.add(key)
            identity = id(parameter)
            previous_prefix, canonical_key = identities.setdefault(identity, (prefix, mapped_names[key]))
            if previous_prefix != prefix:
                raise ValueError("gpt_invocations does not support parameters tied across execution blocks")
            names[name] = canonical_key
        specifications.append((prefix or "model", module, names))
    if covered != set(parameters):
        raise ValueError("Execution units must cover every model parameter")

    factory = _functional_invocation if invocation_factory is None else invocation_factory
    calls = []
    for invocation_id, module, names in specifications:
        expected_keys = set(names.values())
        options = {} if compile_options is None else {"compile_options": dict(compile_options)}
        call = factory(invocation_id, module, dict(names), activation_policy=activation_policy, **options)
        if not isinstance(call, Invocation):
            raise TypeError("invocation_factory must return an Invocation")
        if call.id != invocation_id or call.activation_policy != activation_policy:
            raise ValueError("Invocation factory must preserve the requested id and activation policy")
        keys = tuple(call.block.parameter_keys)
        if len(keys) != len(set(keys)) or set(keys) != expected_keys:
            raise ValueError("Invocation factory must preserve the mapped parameter keys")
        calls.append(call)
    return tuple(calls)


__all__ = ("gpt_invocations",)

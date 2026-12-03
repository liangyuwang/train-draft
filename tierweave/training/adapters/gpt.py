"""Adapt explicitly declared model boundaries to the existing training path."""
from __future__ import annotations

from typing import Any, Callable, Mapping

from ...modeling.gpt.components.registry import ComponentInfo
from ..block_contracts import Invocation
from .functional import FunctionalBlock


def _functional_invocation(
    id: str, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
) -> Invocation:
    return Invocation(id, FunctionalBlock(module, parameter_names, activation_policy=activation_policy))


def gpt_invocations(
    model: Any, *, activation_policy: str = "recompute",
    invocation_factory: Callable[..., Invocation] | None = None,
) -> tuple[Invocation, ...]:
    """Adapt a model's declared Tensor chain, or its entire forward as one unit.

    ``execution_blocks()`` returns ordered ``(submodule_path, module)`` pairs
    whose composition must equal the model's forward. Without this declaration,
    the whole model becomes one invocation named ``model``. Store keys always
    remain the model's full parameter paths, including in the whole-model case.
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
    """
    if activation_policy not in {"recompute", "retain"}:
        raise ValueError("Activation policy must be 'recompute' or 'retain'")
    if invocation_factory is not None and not callable(invocation_factory):
        raise TypeError("invocation_factory must be callable")
    for _, child in model.named_modules():
        info = getattr(child, "_tierweave_component_info", None)
        if info is not None:
            if not isinstance(info, ComponentInfo):
                raise TypeError("Component capabilities must be ComponentInfo")
            if not info.supports("training"):
                raise ValueError(f"Component {info.kind}/{info.name} does not support training")
        if invocation_factory is None:
            if any(hasattr(child, marker) for marker in (
                "parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter",
            )):
                raise ValueError(
                    "Communicating modules require make_parallel_invocation_factory() "
                    "or a custom invocation_factory; the default FunctionalBlock cannot hide collectives"
                )
    declaration = getattr(model, "execution_blocks", None)
    if declaration is not None and not callable(declaration):
        raise TypeError("execution_blocks must be callable")
    parts = (("", model),) if declaration is None else tuple(declaration())
    if not parts:
        raise ValueError("execution_blocks must declare at least one execution unit")
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if any(not parameter.requires_grad for parameter in parameters.values()):
        raise ValueError("gpt_invocations requires all model parameters to be trainable")
    if invocation_factory is None and list(model.named_buffers()):
        raise ValueError("gpt_invocations requires a buffer-free model")

    identities: dict[int, tuple[str, str]] = {}
    covered = set()
    paths = set()
    modules = set()
    specifications = []
    for part in parts:
        if not isinstance(part, (tuple, list)) or len(part) != 2:
            raise ValueError("execution_blocks entries must be (submodule_path, module) pairs")
        prefix, module = part
        if not isinstance(prefix, str) or prefix.strip() != prefix:
            raise ValueError("Execution paths must be strings without surrounding whitespace")
        if prefix in paths or (not prefix and len(parts) != 1):
            raise ValueError("Execution paths must be unique; the root must be the only unit")
        try:
            actual = model.get_submodule(prefix) if prefix else model
        except AttributeError as error:
            raise ValueError(f"Unknown execution submodule path: {prefix!r}") from error
        if actual is not module:
            raise ValueError("Execution paths must resolve to their declared model submodules")
        paths.add(prefix)
        children = {id(child) for child in module.modules()}
        if modules & children:
            raise ValueError("Execution units must not contain overlapping modules")
        modules.update(children)
        names = {}
        for name, parameter in module.named_parameters(remove_duplicate=False):
            key = f"{prefix}.{name}" if prefix else name
            if key not in parameters or parameters[key] is not parameter:
                raise ValueError("GPT execution blocks must use their original model parameter paths")
            covered.add(key)
            identity = id(parameter)
            previous_prefix, canonical_key = identities.setdefault(identity, (prefix, key))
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
        call = factory(invocation_id, module, dict(names), activation_policy=activation_policy)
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

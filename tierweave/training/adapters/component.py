"""Bridge explicitly selected component recipes to training precision profiles.

Symbol index:
    ComponentBindings    Immutable selection snapshot and runtime validation.
    collect_bindings     Outermost selections; unselected recipes stay unknown.

Composite modules expose namespaced component facts, not guessed activation
dataflow. Store keys are validated locally and never enter shared recipe IDs:
expert-parallel ranks can own different global expert parameter names.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from types import MappingProxyType
from typing import Any, Mapping

from ...core.precision import AdapterComputePrecision, AdapterPhasePrecision
from ...modeling.gpt.components.contracts import BoundComponentContract
from ...modeling.gpt.components.registry import get_component_binding
from ..precision_contracts import AdapterPrecisionProfile


def collect_bindings(module: Any) -> tuple[tuple[str, Any, BoundComponentContract], ...]:
    named_modules = getattr(module, "named_modules", None)
    if not callable(named_modules):
        return ()
    selected = []
    for path, child in named_modules():
        if any(not parent or path.startswith(parent + ".") for parent, _, _ in selected):
            continue
        binding = get_component_binding(child)
        if binding is None:
            continue
        selected.append((path, child, binding))
    return tuple(selected)


def _dtype(tensor: Any) -> str:
    return str(getattr(tensor, "dtype", None)).removeprefix("torch.")


def _check_dtype(tensor: Any, expected: str | None, port: str) -> None:
    if expected is not None and _dtype(tensor) != expected:
        raise ValueError(f"Component {port} dtype {_dtype(tensor)!r} disagrees with bound {expected!r}")


@dataclass(frozen=True)
class ComponentBindings:
    """A training adapter's explicit component selections, without tensor casts."""

    selections: tuple[tuple[str, Any, BoundComponentContract], ...]
    weights: Mapping[str, str]
    gradients: Mapping[str, str]
    profile: AdapterPrecisionProfile

    @classmethod
    def from_module(
        cls, module: Any, parameter_names: Mapping[str, str], *,
        supported_adapters: tuple[str, ...] = (), group: Any = None,
        protocols: tuple[str, ...] = (),
    ) -> ComponentBindings | None:
        selections = collect_bindings(module)
        if not selections:
            return None
        parameters = dict(module.named_parameters(remove_duplicate=False))
        keys_by_identity: dict[int, set[str]] = {}
        for name, parameter in parameters.items():
            keys_by_identity.setdefault(id(parameter), set()).add(parameter_names[name])
        weights, gradients = {}, {}
        for path, child, binding in selections:
            if binding.mode != "training" or binding.contract.backward is None:
                raise ValueError("Training adapters require component bindings in training mode")
            child_parameters = dict(child.named_parameters(remove_duplicate=False))
            for compute in (binding.contract.forward, binding.contract.backward):
                for ports, prefix in ((compute.inputs, "weight:"), (compute.outputs, "weight_gradient:")):
                    if any(name.startswith(prefix) and name[len(prefix):] not in child_parameters for name in ports):
                        raise ValueError("Component contract refers to an unknown parameter port")
            for communication in binding.contract.communication:
                if communication.adapter not in supported_adapters:
                    raise ValueError(f"Component {path or '<root>'} requires its dedicated "
                                     f"{communication.adapter!r} communication adapter")
                actual_group = binding.groups[communication.group]
                if getattr(child, "parallel_group", None) != actual_group:
                    raise ValueError("Component bound group disagrees with its parallel_group")
                if getattr(child, "parallel_adapter", "native") != communication.adapter:
                    raise ValueError("Component communication adapter disagrees with its module")
                if group is None:
                    group = actual_group
                if actual_group != group:
                    raise ValueError("One atomic invocation must use one declared parallel group")
                # Dedicated adapters can also contain native subcomponents.
                if communication.adapter != "native" or supported_adapters == ("native",):
                    expected = (communication.forward_protocol, communication.backward_protocol)
                    if tuple(protocols) != expected:
                        raise ValueError("Component communication protocols disagree with its adapter")
            for local_name, parameter in child_parameters.items():
                for key in keys_by_identity.get(id(parameter), ()):
                    for phase, compute in (("forward", binding.contract.forward),
                                           ("backward", binding.contract.backward)):
                        dtype = compute.inputs.get(f"weight:{local_name}", compute.inputs.get("weight"))
                        if dtype is not None:
                            if key in weights and weights[key] != dtype:
                                raise ValueError("Shared component parameter has conflicting weight precision")
                            weights[key] = dtype
                        if phase == "backward":
                            dtype = compute.outputs.get(f"weight_gradient:{local_name}",
                                                        compute.outputs.get("weight_gradient"))
                            if dtype is not None:
                                if key in gradients and gradients[key] != dtype:
                                    raise ValueError("Shared component parameter has conflicting gradient precision")
                                gradients[key] = dtype
        identity = json.dumps([(path, bound.to_dict()) for path, _, bound in selections],
                              sort_keys=True, separators=(",", ":"))
        digest = sha256(identity.encode()).hexdigest()
        root = len(selections) == 1 and selections[0][0] == ""
        phases = {}
        for phase in ("forward", "backward"):
            inputs, outputs, guarantees, payloads = {}, {}, {}, []
            for path, _, binding in selections:
                compute = getattr(binding.contract, phase)
                prefix = "" if root else f"component:{path}:"
                for target, source in ((inputs, compute.inputs), (outputs, compute.outputs),
                                       (guarantees, compute.guarantees)):
                    target.update({prefix + name: dtype for name, dtype in source.items()
                                   if not name.startswith(("weight:", "weight_gradient:"))})
                for communication in binding.contract.communication:
                    payloads.extend(replace(payload, name=f"{path or 'root'}:{communication.group}:{payload.name}")
                                    for payload in getattr(communication, phase))
            all_keys = set(parameter_names.values())
            if all_keys and set(weights) == all_keys and len(set(weights.values())) == 1:
                inputs["weight"] = next(iter(weights.values()))
            if phase == "backward" and all_keys and set(gradients) == all_keys and len(set(gradients.values())) == 1:
                outputs["weight_gradient"] = next(iter(gradients.values()))
            compute = AdapterComputePrecision(f"tierweave.components.{digest}.{phase}.v1",
                                              inputs, outputs, guarantees)
            phases[phase] = AdapterPhasePrecision({"local": compute}, tuple(payloads))
        profile = AdapterPrecisionProfile(phases, {} if group is None else {rank: "local" for rank in group.ranks})
        return cls(selections, MappingProxyType(weights), MappingProxyType(gradients), profile)

    def validate_selection(self, module: Any) -> None:
        current = collect_bindings(module)
        if len(current) != len(self.selections) or any(
            path != old_path or child is not old_child or binding.signature != old_binding.signature
            for (path, child, binding), (old_path, old_child, old_binding) in zip(current, self.selections)
        ):
            raise RuntimeError("Component bindings changed after adapter construction; rebuild the adapter and plan")
        for _, child, binding in current:
            for communication in binding.contract.communication:
                if (getattr(child, "parallel_group", None) != binding.groups[communication.group]
                        or getattr(child, "parallel_adapter", "native") != communication.adapter):
                    raise RuntimeError("Component communication binding changed after adapter construction")

    def validate_parameters(self, module: Any, parameters: Any) -> None:
        self.validate_selection(module)
        for parameter in parameters:
            expected = self.weights.get(parameter.key)
            if expected is not None and expected != parameter.weight_dtype:
                raise ValueError(f"Component input weight for {parameter.key!r} disagrees with storage")
            gradient = self.gradients.get(parameter.key)
            supported = ({parameter.weight_dtype, "float32"} if parameter.gradient_residency == "cpu"
                         else {"float16", "bfloat16", "float32"})
            if gradient is not None and gradient not in supported:
                raise ValueError(f"Component weight_gradient for {parameter.key!r} is unsupported by its sink")

    def validate_runtime(self, module: Any, lease: Any, input: Any, *, phase: str, grad_output: Any = None) -> None:
        import torch

        self.validate_selection(module)
        for key, expected in self.weights.items():
            if key not in lease.tensors:
                raise ValueError(f"Component is missing parameter weight {key!r}")
            _check_dtype(lease.tensors[key], expected, f"weight {key!r}")
        enabled = torch.is_autocast_enabled(input.device.type)
        for _, _, binding in self.selections:
            autocast = binding.contract.autocast
            if autocast == "disabled" and enabled:
                raise ValueError("Component bound recipe requires autocast disabled")
            if autocast != "disabled" and (not enabled or str(torch.get_autocast_dtype(input.device.type)).removeprefix("torch.") != autocast):
                raise ValueError("Component bound recipe requires its declared autocast dtype")
        if len(self.selections) == 1 and self.selections[0][0] == "":
            compute = getattr(self.selections[0][2].contract, phase)
            _check_dtype(input, compute.inputs.get("activation"), "activation input")
            if phase == "backward":
                _check_dtype(grad_output, compute.inputs.get("output_gradient"), "output gradient")

    def validate_output(self, output: Any, *, phase: str) -> None:
        if len(self.selections) == 1 and self.selections[0][0] == "":
            compute = getattr(self.selections[0][2].contract, phase)
            port = "activation" if phase == "forward" else "input_gradient"
            _check_dtype(output, compute.outputs.get(port), port)

    def validate_gradient(self, key: str, gradient: Any) -> None:
        if gradient is not None:
            _check_dtype(gradient, self.gradients.get(key), f"weight gradient {key!r}")

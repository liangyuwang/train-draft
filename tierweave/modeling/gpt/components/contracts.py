"""Dependency-free component precision and communication contracts.

Symbol index:
    ComponentContract         One valid mode/input/compute/output combination.
    ComponentCommunication    Logical group requirement and phase payloads.
    BoundComponentContract    Explicit recipe selection and actual GroupSpecs.

Compute and payload descriptions reuse core.precision. These records contain
no tensors, process-group handles or dynamic quantization scales. They describe
an implementation; selecting one does not cast tensors or configure kernels.
Actual availability and numerical validation are separate from declarations.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from ....core.communication import GroupSpec
from ....core.precision import (
    AdapterCommunicationPrecision, AdapterComputePrecision,
    _PrecisionMetadata, _text, _versioned,
)


COMPONENT_MODES = ("training", "prefill", "decode")


def _texts(values, field_name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a sequence of strings")
    values = tuple(values)
    for value in values:
        _text(value, field_name)
    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates")
    return values


def _payloads(values, field_name: str) -> tuple[AdapterCommunicationPrecision, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{field_name} must be a sequence of payload declarations")
    values = tuple(values)
    if any(not isinstance(item, AdapterCommunicationPrecision) for item in values):
        raise TypeError(f"{field_name} requires AdapterCommunicationPrecision entries")
    if len({item.name for item in values}) != len(values):
        raise ValueError(f"{field_name} payload names must be unique")
    return tuple(sorted(values, key=lambda item: item.name))


@dataclass(frozen=True)
class ComponentCommunication(_PrecisionMetadata):
    """A logical module-internal group slot, independent of parameter replicas.

    ``group`` names the slot (e.g. ep or cp), not a particular communicator or
    rank set. Forward/backward protocols are the adapter's whole-phase protocol
    IDs. Payloads describe semantic data; constraints document opaque internal
    library control encodings. No group is created from this declaration.
    ``implementation`` names the operation owner, and ``operations`` lists its
    possible communication operations. An ``opaque`` owner executes the whole
    fused/distributed component; its internals are not selectable collectives.
    Native selected implementations live in the constructed module's immutable
    parallel_communication binding and enter its execution signature.
    """

    group: str
    adapter: str
    forward_protocol: str
    backward_protocol: str | None = None
    backends: tuple[str, ...] = ("gloo", "nccl")
    forward: tuple[AdapterCommunicationPrecision, ...] = ()
    backward: tuple[AdapterCommunicationPrecision, ...] = ()
    constraints: tuple[str, ...] = ()
    implementation: str | None = None
    operations: tuple[str, ...] = ()
    opaque: bool = False

    def __post_init__(self) -> None:
        _text(self.group, "communication group slot")
        _text(self.adapter, "communication adapter")
        _versioned(self.forward_protocol, "forward protocol")
        if self.backward_protocol is not None:
            _versioned(self.backward_protocol, "backward protocol")
        object.__setattr__(self, "backends", _texts(self.backends, "communication backends"))
        if not self.backends:
            raise ValueError("Communication backends must be explicit and nonempty")
        object.__setattr__(self, "constraints", _texts(self.constraints, "communication constraints"))
        if self.implementation is not None:
            _text(self.implementation, "communication implementation")
        object.__setattr__(self, "operations", _texts(self.operations, "communication operations"))
        if type(self.opaque) is not bool:
            raise TypeError("Communication opaque must be a bool")
        if self.opaque and self.implementation is None:
            raise ValueError("Opaque communication must name its whole-operation implementation")
        for phase in ("forward", "backward"):
            object.__setattr__(self, phase, _payloads(getattr(self, phase), phase))
        if self.backward and self.backward_protocol is None:
            raise ValueError("Backward payloads require a backward protocol")

    def to_dict(self) -> dict:
        return {"group": self.group, "adapter": self.adapter,
                "forward_protocol": self.forward_protocol, "backward_protocol": self.backward_protocol,
                "backends": list(self.backends), "forward": [item.to_dict() for item in self.forward],
                "backward": [item.to_dict() for item in self.backward], "constraints": list(self.constraints),
                "implementation": self.implementation, "operations": list(self.operations), "opaque": self.opaque}


@dataclass(frozen=True)
class ComponentContract(_PrecisionMetadata):
    """One supported precision combination, not independent dtype choice lists.

    Canonical ports are activation/weight in forward, output_gradient in
    backward, and input_gradient/weight_gradient in backward outputs. Additional
    state ports can be described explicitly. Integer inputs have no implicit
    gradient port. Missing arithmetic guarantees mean unknown, not FP32.
    ``communication=()`` explicitly means this recipe performs no communication.
    Contracts may share a recipe across modes; training always has a backward.
    ``native_graph_backends`` declares preparation candidates for the complete recipe,
    including backward for training. It does not certify a composed call or its
    live storage. An empty tuple declares no native graph execution support.
    A declared recipe must not require per-call host state effects or device-to-
    host synchronization. Mathematics consumes current tensor inputs and guarded
    configuration; dynamic controls cannot hide in StepContext or mutable
    closures. Explicit device output/state writes may be captured when their
    owner declares the write and its lifetime. Execution adapters may admit a
    narrower subset than this capability declaration.
    """

    name: str
    modes: tuple[str, ...]
    forward: AdapterComputePrecision
    backward: AdapterComputePrecision | None = None
    communication: tuple[ComponentCommunication, ...] = ()
    constraints: tuple[str, ...] = ()
    autocast: str = "disabled"
    native_graph_backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text(self.name, "component contract name")
        modes = _texts(self.modes, "contract modes")
        if not modes or any(mode not in COMPONENT_MODES for mode in modes):
            raise ValueError("Contract modes must be training, prefill or decode")
        object.__setattr__(self, "modes", tuple(mode for mode in COMPONENT_MODES if mode in modes))
        if not isinstance(self.forward, AdapterComputePrecision):
            raise TypeError("Contract forward requires AdapterComputePrecision")
        if self.backward is not None and not isinstance(self.backward, AdapterComputePrecision):
            raise TypeError("Contract backward requires AdapterComputePrecision")
        if "training" in modes and self.backward is None:
            raise ValueError("A training contract requires backward precision")
        if self.autocast not in ("disabled", "float16", "bfloat16"):
            raise ValueError("autocast must be disabled, float16 or bfloat16")
        if isinstance(self.communication, (str, bytes)):
            raise TypeError("communication must be a sequence of ComponentCommunication")
        communication = tuple(self.communication)
        if any(not isinstance(item, ComponentCommunication) for item in communication):
            raise TypeError("communication requires ComponentCommunication entries")
        if len({item.group for item in communication}) != len(communication):
            raise ValueError("Communication group slots must be unique")
        if "training" in modes and any(item.backward_protocol is None for item in communication):
            raise ValueError("Training communication requires a backward protocol")
        object.__setattr__(self, "communication", tuple(sorted(communication, key=lambda item: item.group)))
        object.__setattr__(self, "constraints", _texts(self.constraints, "contract constraints"))
        object.__setattr__(self, "native_graph_backends", _texts(self.native_graph_backends, "native graph backends"))

    def to_dict(self) -> dict:
        return {"name": self.name, "modes": list(self.modes), "autocast": self.autocast,
                "forward": self.forward.to_dict(),
                "backward": None if self.backward is None else self.backward.to_dict(),
                "communication": [item.to_dict() for item in self.communication],
                "constraints": list(self.constraints), "native_graph_backends": list(self.native_graph_backends)}


@dataclass(frozen=True)
class BoundComponentContract(_PrecisionMetadata):
    """A selected mode/recipe and logical-slot to GroupSpec bindings.

    Live native handles stay on the module and are checked by its execution
    adapter. This serializable declaration does not extend the runtime's
    supported single-group invocation boundary or allocate external resources.
    """

    contract: ComponentContract
    mode: str
    groups: Mapping[str, GroupSpec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.contract, ComponentContract):
            raise TypeError("Binding requires a ComponentContract")
        if self.mode not in self.contract.modes:
            raise ValueError("Selected mode is not supported by the contract")
        if not isinstance(self.groups, Mapping):
            raise TypeError("Bound groups must map logical slots to GroupSpec")
        groups = dict(self.groups)
        if any(not isinstance(value, GroupSpec) for value in groups.values()):
            raise TypeError("Bound groups must contain GroupSpec, not native handles")
        if set(groups) != {item.group for item in self.contract.communication}:
            raise ValueError("Bound groups must cover exactly the declared communication group slots")
        object.__setattr__(self, "groups", MappingProxyType(dict(sorted(groups.items()))))

    def to_dict(self) -> dict:
        return {"mode": self.mode, "contract": self.contract.to_dict(),
                "groups": {slot: {"name": group.name, "kind": group.kind, "ranks": list(group.ranks)}
                           for slot, group in self.groups.items()}}


__all__ = ("COMPONENT_MODES", "ComponentCommunication", "ComponentContract", "BoundComponentContract")

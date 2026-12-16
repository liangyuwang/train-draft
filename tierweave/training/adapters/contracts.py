"""Training block phases, saved-state lifetimes and gradient contributions.

These contracts describe training behavior over shared runtime weight views.
They are not required by forward-only users of the execution runtime.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from types import MappingProxyType
from typing import Any, Mapping, Protocol

from ...core.fused import FusedOpContract
from ...core.weights import WeightView
from ..policy.contracts import ResolvedBlockPrecision


@dataclass(frozen=True)
class BlockCommunication:
    """External contracts for a block's whole forward and backward actions.

    A backward action includes any activation replay. It is one self-contained
    protocol, not a list of hidden collectives. The adapter receives the task
    context and must join all its internal work through the registered backend.
    Each phase has one participant group; a multi-group algorithm must expose a
    self-contained protocol over a group containing all of its participants.
    This communication group need not be a parameter's replica group. The
    adapter owns internal reduction semantics and must submit each parameter
    contribution exactly once under the GradientSink contract. Finalization
    orders task completion; reads within the action need their own dependencies.
    """

    forward: FusedOpContract | None = None
    backward: FusedOpContract | None = None
    forward_resources: Mapping[str, int] = field(default_factory=dict)
    backward_resources: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.forward is None and self.backward is None:
            raise ValueError("Block communication needs at least one phase contract")
        for phase in ("forward", "backward"):
            contract = getattr(self, phase)
            if contract is not None and not isinstance(contract, FusedOpContract):
                raise TypeError("Block phase contracts must be FusedOpContract values")
            resources = getattr(self, f"{phase}_resources")
            if not isinstance(resources, Mapping):
                raise TypeError("Block phase resources must be a mapping")
            resources = dict(resources)
            if resources and contract is None:
                raise ValueError("Block phase resources require a communication contract")
            for name, amount in resources.items():
                if (not isinstance(name, str) or not name or isinstance(amount, bool)
                        or not isinstance(amount, int) or amount <= 0):
                    raise ValueError("Block resources require names and positive integers")
            object.__setattr__(self, f"{phase}_resources", MappingProxyType(resources))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Control-plane object exchange must reconstruct and freeze the maps.
        return type(self), (self.forward, self.backward, dict(self.forward_resources),
                            dict(self.backward_resources))

    @property
    def signature(self) -> tuple[Any, ...]:
        """Plain immutable metadata, safe for a control-plane object exchange."""
        return (self.forward, self.backward, tuple(sorted(self.forward_resources.items())),
                tuple(sorted(self.backward_resources.items())))


@dataclass(frozen=True)
class BlockPlan:
    """One rank's invocation metadata. Sharded uses include ordered physical weight keys."""

    id: str
    activation_policy: str = "recompute"
    communication: BlockCommunication | None = None
    precision: ResolvedBlockPrecision | None = None
    parameter_keys: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Block plan id must be a nonempty string")
        keys = self.parameter_keys
        if keys is not None and (not isinstance(keys, tuple) or any(not isinstance(key, str) or not key for key in keys)
                                 or len(set(keys)) != len(keys)):
            raise ValueError("Block plan parameter_keys must be an ordered tuple of unique physical keys")
        if self.activation_policy not in ("recompute", "retain"):
            raise ValueError("Activation policy must be 'recompute' or 'retain'")
        communication = self.communication
        if communication is not None and not isinstance(communication, BlockCommunication):
            raise TypeError("Block communication must be a BlockCommunication value")
        if self.precision is not None:
            if not isinstance(self.precision, ResolvedBlockPrecision):
                raise TypeError("Block precision must be a ResolvedBlockPrecision value")
            if self.precision.adapter is not None:
                for phase, description in self.precision.adapter.phases.items():
                    if description.communication and (communication is None or getattr(communication, phase) is None):
                        raise ValueError(f"Adapter {phase} communication precision requires its BlockCommunication contract")
        if (communication is not None and self.activation_policy == "recompute"
                and communication.forward is not None):
            if communication.backward is None:
                raise ValueError("Recomputed forward communication needs a whole-backward contract including replay")
            if communication.backward.group != communication.forward.group:
                raise ValueError("Recomputed forward and whole-backward contracts must use the same participant group")

    def contract(self, phase: str) -> FusedOpContract | None:
        """Bind invocation/phase identity and replay policy to the wire signature."""
        if phase not in ("forward", "backward"):
            raise ValueError("Block phase must be forward or backward")
        contract = None if self.communication is None else getattr(self.communication, phase)
        if contract is None:
            return None
        signature = (self.id, phase, self.activation_policy if phase == "backward" else None,
                     contract.signature)
        if self.precision is not None and self.precision.adapter is not None:
            adapter_signature = self.precision.adapter.phase_signature(
                phase, replay=phase == "backward" and self.activation_policy == "recompute")
            if adapter_signature is not None:
                signature += (adapter_signature,)
        return replace(contract, signature=repr(signature))

    @property
    def signature(self) -> tuple[Any, ...]:
        base = (self.id, self.activation_policy,
                None if self.communication is None else self.communication.signature,
                None if self.precision is None else self.precision.signature)
        return base if self.parameter_keys is None else (*base, self.parameter_keys)


class GradientSink(Protocol):
    """Version checks and local contributions for the declared parameter key.

    Each non-None contribution must have that optimization unit's shape and
    device. The training engine later SUMs contributions over the parameter's
    replica group; it does not detect already-reduced or duplicated gradients.
    If an adapter has already reduced across replicas, it must arrange exactly
    one contribution per covered set, for example with a canonical contributor.
    None denotes no local contribution, not a request to skip the group's update.

    A device sink may enqueue its read immediately on the current task stream.
    Join asynchronous producers into that stream BEFORE calling accumulate;
    joining only in the phase finalizer cannot order an earlier read. Submitted
    storage must not be mutated or recycled by the adapter: an offloaded sink
    may retain it after backward returns for D2H. Submit an independent tensor
    when the producing workspace will be reused.

    Contribution dtype and accumulator storage dtype are separate contracts.
    Neither specifies activation/input-gradient dtype or collective arithmetic.

    Sinks may additionally implement accumulate_packed(ParameterPack, gradient)
    for one canonical physical contribution. Logical members are submitted
    exactly once, through either that method or accumulate, never both. The
    optional method retains the same dtype, readiness and lifetime rules.
    """

    def parameter_version(self, key: str) -> int: ...

    def accumulate(self, key: str, gradient: Any) -> None: ...


class ForwardState(Protocol):
    """Saved values whose lifetime extends through a backward invocation."""

    @property
    def input(self) -> Any: ...

    @property
    def output(self) -> Any: ...

    @property
    def version(self) -> int: ...

    def release(self) -> None: ...


class Block(Protocol):
    """One callable unit; several invocations may share its parameter keys.

    A phase with an Invocation communication contract additionally accepts
    keyword ``context=TaskContext`` and honors its registered backend protocol.
    Pure adapters keep the original signatures below.
    """

    @property
    def parameter_keys(self) -> tuple[str, ...]: ...

    def forward(self, input: Any, lease: WeightView, version: int) -> ForwardState: ...

    def backward(
        self, record: Any, grad_output: Any, lease: WeightView, store: GradientSink,
    ) -> Any: ...


@dataclass(frozen=True)
class Invocation:
    """One execution site and its declared activation-storage upper bound.

    ``activation_bytes`` counts forward state retained per microbatch: inputs,
    outputs and saved intermediates, excluding weights. Shared storage may be
    counted conservatively; None means unknown, never an implicit zero.
    Legacy blocks without activation_policy retain the recompute contract.
    """

    id: str
    block: Block
    forward_seconds: float = 0.0
    backward_seconds: float = 0.0
    activation_bytes: int | None = None
    activation_policy: str = field(init=False)
    communication: BlockCommunication | None = None
    precision: ResolvedBlockPrecision | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("Invocation id must be a nonempty string")
        policy = getattr(self.block, "activation_policy", "recompute")
        if policy not in ("recompute", "retain"):
            raise ValueError("Activation policy must be 'recompute' or 'retain'")
        object.__setattr__(self, "activation_policy", policy)
        # Reuse the inert registry validation, including replay obligations.
        self.plan
        if self.activation_bytes is not None and (
            isinstance(self.activation_bytes, bool) or not isinstance(self.activation_bytes, int)
            or self.activation_bytes < 0
        ):
            raise ValueError("activation_bytes must be a nonnegative integer or None")
        for value in (self.forward_seconds, self.backward_seconds):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError("Invocation costs must be finite nonnegative seconds")

    @property
    def plan(self) -> BlockPlan:
        return BlockPlan(self.id, self.activation_policy, self.communication, self.precision)

    @property
    def sharded_plan(self) -> BlockPlan:
        """Include this rank's exact gather and reduction order in the global registry."""
        return BlockPlan(self.id, self.activation_policy, self.communication, self.precision,
                         tuple(self.block.parameter_keys))


__all__ = ('BlockCommunication', 'BlockPlan', 'GradientSink', 'ForwardState', 'Block', 'Invocation')

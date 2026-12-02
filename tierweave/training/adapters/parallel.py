"""Bind native PyTorch parallel modules to declared whole-block protocols.

This adapter supports the synchronous/current-stream collectives used by the
bundled parallel modules. External asynchronous libraries need their own
adapter and completion implementation; these registrations do not cover them.
"""
from __future__ import annotations

from ast import literal_eval
from typing import Any, Callable, Mapping

from ...core.fused import FusedOpContract
from ...core.graph import Lane, TaskContext
from ...modeling.communication import ParallelGroup
from ...runtime.fused import FusedImplementation
from ..block_contracts import BlockCommunication, GradientSink, Invocation
from .functional import ForwardRecord, FunctionalBlock


_FORWARD = "tierweave.parallel.forward.v1"
_BACKWARD = "tierweave.parallel.backward.v1"
_UNDECLARED = object()


def _describe(
    module: Any, group: ParallelGroup | None = None,
) -> tuple[ParallelGroup | None, tuple[tuple[str, str], ...]]:
    descriptions = []
    for path, child in module.named_modules():
        binding = getattr(child, "parallel_group", _UNDECLARED)
        signature = getattr(child, "parallel_signature", _UNDECLARED)
        if binding is _UNDECLARED and signature is _UNDECLARED:
            continue
        if not isinstance(binding, ParallelGroup):
            raise TypeError("Parallel module markers require a ParallelGroup")
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("Parallel module markers require a nonempty parallel_signature")
        if group is None:
            group = binding
        if binding.spec != group.spec:
            raise ValueError(
                "One atomic invocation must use one declared parallel group; "
                "split execution units or supply a custom multi-group adapter"
            )
        binding.validate()
        group.validate()
        import torch.distributed as dist

        actual = dist.group.WORLD if binding.process_group is None else binding.process_group
        expected = dist.group.WORLD if group.process_group is None else group.process_group
        if actual is not expected:
            raise ValueError("Parallel module process-group handle differs from the declared binding")
        descriptions.append((path, signature))
    return group, tuple(descriptions)


class _ParallelFunctionalBlock(FunctionalBlock):
    def __init__(
        self, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
        invocation_id: str, group: ParallelGroup, descriptions: tuple[tuple[str, str], ...],
    ) -> None:
        super().__init__(module, parameter_names, activation_policy=activation_policy)
        self._invocation_id = invocation_id
        self._group = group
        self._descriptions = descriptions
        self._signature = repr(descriptions)

    def _validate_context(self, context: TaskContext, phase: str) -> None:
        protocol = _FORWARD if phase == "forward" else _BACKWARD
        contract = context.fused
        if (context.lane is not Lane.COMPUTE or context.communication_order is None
                or contract is None or contract.protocol != protocol
                or contract.group != self._group.spec.name or contract.ordering != "completion"):
            raise ValueError("Parallel adapter requires its declared compute-phase communication context")
        expected = (self._invocation_id, phase,
                    self.activation_policy if phase == "backward" else None, self._signature)
        try:
            bound = literal_eval(contract.signature)
        except (ValueError, SyntaxError) as error:
            raise ValueError("Parallel adapter received an invalid bound protocol signature") from error
        # BlockPlan may append its resolved precision declaration to these
        # four fields; it must not change the invocation or module protocol.
        if not isinstance(bound, tuple) or len(bound) not in (4, 5) or bound[:4] != expected:
            raise ValueError("Parallel adapter protocol signature differs from its bound invocation")
        _, descriptions = _describe(self.module, self._group)
        if descriptions != self._descriptions:
            raise RuntimeError("Parallel module declarations changed after invocation construction")
        context.retain(self.module, self._group)

    def forward(self, input: Any, lease: Any, version: int, *, context: TaskContext) -> ForwardRecord:
        self._validate_context(context, "forward")
        return super().forward(input, lease, version)

    def backward(
        self, record: ForwardRecord, grad_output: Any, lease: Any, store: GradientSink,
        *, context: TaskContext,
    ) -> Any:
        self._validate_context(context, "backward")
        return super().backward(record, grad_output, lease, store)


def make_parallel_invocation_factory(group: ParallelGroup | None = None) -> Callable[..., Invocation]:
    """Return a factory accepted by ``gpt_invocations(invocation_factory=...)``.

    Pure execution units retain the ordinary FunctionalBlock path. Units with
    ``parallel_group``/``parallel_signature`` markers declare one complete
    forward and replay-plus-backward protocol over their declared native group.
    With no group argument, each invocation resolves its own explicit nested
    declarations; distinct execution units may use different groups. Supplying
    a group additionally requires every communicating unit to match it. Mixed
    groups inside one atomic unit require a dedicated multi-group adapter.
    Discovery binds declarations, not algorithm names or undeclared collectives.
    The caller still supplies parameter replica groups, global block plans,
    scheduling and backend registrations to TrainingEngine.
    """
    if group is not None and not isinstance(group, ParallelGroup):
        raise TypeError("group must be a ParallelGroup or None")

    def factory(
        id: str, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
    ) -> Invocation:
        selected_group, descriptions = _describe(module, group)
        if not descriptions:
            return Invocation(id, FunctionalBlock(module, parameter_names, activation_policy=activation_policy))
        block = _ParallelFunctionalBlock(
            module, parameter_names, activation_policy=activation_policy,
            invocation_id=id, group=selected_group, descriptions=descriptions,
        )
        signature = repr(descriptions)
        communication = BlockCommunication(
            forward=FusedOpContract(_FORWARD, selected_group.spec.name, signature),
            backward=FusedOpContract(_BACKWARD, selected_group.spec.name, signature),
        )
        return Invocation(id, block, communication=communication)

    return factory


def _finish_current_stream(context: TaskContext) -> None:
    """Native synchronous calls are already joined to the current task stream.

    TorchBackend records completion after this point and joins any tracked Work.
    No background stream, launch overlap or external library is certified here.
    """


def parallel_fused_implementations() -> tuple[FusedImplementation, ...]:
    """Register completion-only implementations for the bundled adapter."""
    return tuple(FusedImplementation(protocol, _finish_current_stream, lanes=(Lane.COMPUTE,))
                 for protocol in (_FORWARD, _BACKWARD))


__all__ = ("make_parallel_invocation_factory", "parallel_fused_implementations")

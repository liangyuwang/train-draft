"""Bind native PyTorch parallel modules to declared whole-block protocols.

This adapter supports the synchronous/current-stream collectives used by the
bundled parallel modules. External asynchronous libraries need their own
adapter and completion implementation; these registrations do not cover them.
"""
from __future__ import annotations

from ast import literal_eval
from typing import Any, Callable, Mapping

from ...core.communication import GroupSpec
from ...core.fused import FusedOpContract
from ...core.graph import Lane, TaskContext
from ...communication.backends.torch_distributed import describe_group_backend
from ...runtime.fused import FusedImplementation
from ...modeling.gpt.components.registry import get_component_binding
from .contracts import BlockCommunication, GradientSink, Invocation
from .functional import ForwardRecord, FunctionalBlock


_FORWARD = "tierweave.parallel.forward.v1"
_BACKWARD = "tierweave.parallel.backward.v1"
_UNDECLARED = object()


def _validate_process_group(group: GroupSpec, process_group: Any) -> Any:
    """Resolve explicit WORLD and validate the native binding at each use."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before binding parallel invocations")
    handle = dist.group.WORLD if process_group is None else process_group
    if handle is dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError("This rank is not a member of the module group")
    members = tuple(dist.get_process_group_ranks(handle))
    if members != group.ranks or dist.get_rank() not in members:
        raise ValueError("Native process-group membership/order must match the declared GroupSpec")
    describe_group_backend(dist.get_backend(handle))
    return handle


def _describe(
    module: Any, group: GroupSpec | None = None, process_group: Any = _UNDECLARED, *,
    supported_adapters: tuple[str, ...] = ("native",),
) -> tuple[GroupSpec | None, Any, tuple[tuple[str, str], ...]]:
    descriptions = []
    for path, child in module.named_modules():
        binding = getattr(child, "parallel_group", _UNDECLARED)
        handle = getattr(child, "parallel_process_group", _UNDECLARED)
        signature = getattr(child, "parallel_signature", _UNDECLARED)
        adapter = getattr(child, "parallel_adapter", _UNDECLARED)
        if (binding is _UNDECLARED and handle is _UNDECLARED
                and signature is _UNDECLARED and adapter is _UNDECLARED):
            continue
        if not isinstance(binding, GroupSpec):
            raise TypeError("Parallel module markers require a GroupSpec")
        if handle is _UNDECLARED:
            raise ValueError("Parallel module markers require an explicit parallel_process_group")
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("Parallel module markers require a nonempty parallel_signature")
        adapter = "native" if adapter is _UNDECLARED else adapter
        if not isinstance(adapter, str) or not adapter.strip():
            raise ValueError("parallel_adapter must be a nonempty adapter name")
        if adapter not in supported_adapters:
            if adapter == "transformer_engine":
                raise ValueError(
                    "Transformer Engine communication requires "
                    "make_transformer_engine_invocation_factory() and its fused implementations"
                )
            raise ValueError(f"Unsupported parallel_adapter {adapter!r}; use its dedicated adapter")
        if group is None:
            group = binding
        if binding != group:
            raise ValueError(
                "One atomic invocation must use one declared parallel group; "
                "split execution units or supply a custom multi-group adapter"
            )
        actual = _validate_process_group(binding, handle)
        component = get_component_binding(child)
        if component is not None:
            import torch.distributed as dist

            backend = dist.get_backend(actual)
            if any(backend not in item.backends for item in component.contract.communication):
                raise ValueError("Native process-group backend is unsupported by the bound component contract")
        if process_group is None:
            import torch.distributed as dist

            process_group = dist.group.WORLD
        if process_group is not _UNDECLARED and actual is not process_group:
            raise ValueError("Parallel module process-group handle differs from the declared binding")
        process_group = actual
        # Preserve native signatures while binding an external implementation's
        # completion capability as part of its protocol declaration.
        descriptions.append((path, signature if adapter == "native" else repr((adapter, signature))))
    return group, process_group, tuple(descriptions)


class _ParallelFunctionalBlock(FunctionalBlock):
    protocols = (_FORWARD, _BACKWARD)
    supported_adapters = ("native",)

    def __init__(
        self, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
        invocation_id: str, group: GroupSpec, process_group: Any,
        descriptions: tuple[tuple[str, str], ...],
        compile_options: Mapping[str, Any] | None = None,
    ) -> None:
        self._group = group
        super().__init__(module, parameter_names, activation_policy=activation_policy,
                         compile_options=compile_options)
        self._invocation_id = invocation_id
        self._process_group = process_group
        self._descriptions = descriptions
        self._signature = repr(descriptions)
        self._context_signatures: dict[str, str] = {}
        import torch.distributed as dist

        self._world_handle = dist.group.WORLD
        native_type = getattr(dist, "ProcessGroup", None)
        self._native_group = isinstance(native_type, type) and isinstance(process_group, native_type)

    def _validate_context(self, context: TaskContext, phase: str) -> None:
        protocol = self.protocols[0 if phase == "forward" else 1]
        contract = context.fused
        if (context.lane is not Lane.COMPUTE or context.communication_order is None
                or contract is None or contract.protocol != protocol
                or contract.group != self._group.name or contract.ordering != "completion"):
            raise ValueError("Parallel adapter requires its declared compute-phase communication context")
        expected = (self._invocation_id, phase,
                    self.activation_policy if phase == "backward" else None, self._signature)
        if self._context_signatures.get(phase) != contract.signature:
            try:
                bound = literal_eval(contract.signature)
            except (ValueError, SyntaxError) as error:
                raise ValueError("Parallel adapter received an invalid bound protocol signature") from error
            # BlockPlan may append its resolved precision declaration to these
            # fields. A newly bound phase is parsed once, never every microbatch.
            if not isinstance(bound, tuple) or len(bound) not in (4, 5) or bound[:4] != expected:
                raise ValueError("Parallel adapter protocol signature differs from its bound invocation")
            self._context_signatures[phase] = contract.signature
        self._schema.check_topology()
        self._schema.check_metadata()
        if self._native_group:
            import torch.distributed as dist

            # A native ProcessGroup's membership is immutable. Check its live
            # registration and WORLD generation without rebuilding rank lists.
            if not dist.is_initialized() or dist.group.WORLD is not self._world_handle:
                raise RuntimeError("Parallel process-group lifecycle changed; rebuild the adapter")
            if dist.get_rank(self._process_group) < 0:
                raise ValueError("This rank is no longer a member of the bound process group")
        else:
            # Custom group adapters may expose mutable membership and must
            # retain their full protocol validation until they supply a guard.
            _validate_process_group(self._group, self._process_group)
        context.retain(self.module, self._group, self._process_group)

    def forward(self, input: Any, lease: Any, version: int, *, context: TaskContext) -> ForwardRecord:
        self._validate_context(context, "forward")
        return super().forward(input, lease, version)

    def backward(
        self, record: ForwardRecord, grad_output: Any, lease: Any, store: GradientSink,
        *, context: TaskContext,
    ) -> Any:
        self._validate_context(context, "backward")
        return super().backward(record, grad_output, lease, store)


def make_parallel_invocation_factory(
    group: GroupSpec | None = None, process_group: Any = _UNDECLARED,
) -> Callable[..., Invocation]:
    """Return a factory accepted by ``gpt_invocations(invocation_factory=...)``.

    Pure execution units retain the ordinary FunctionalBlock path. Units with
    ``parallel_group``/``parallel_process_group``/``parallel_signature`` markers
    declare one complete forward and replay-plus-backward protocol over their
    declared native group.
    With no group argument, each invocation resolves its own explicit nested
    declarations; distinct execution units may use different groups. Supplying
    a GroupSpec requires every communicating unit to match it. Supplying a
    process_group additionally constrains its native handle; explicit None
    means the initialized WORLD group, while omission discovers the handle.
    ``make_parallel_invocation_factory(*process_groups.resolve(name))`` binds
    both. Mixed groups inside one atomic unit require a dedicated multi-group adapter.
    Discovery binds declarations, not algorithm names or undeclared collectives.
    The caller still supplies parameter replica groups, global block plans,
    scheduling and backend registrations to TrainingEngine.
    """
    return _make_parallel_invocation_factory(group, process_group, _ParallelFunctionalBlock)


def _make_parallel_invocation_factory(
    group: GroupSpec | None, process_group: Any, block_type: type[_ParallelFunctionalBlock],
) -> Callable[..., Invocation]:
    """Share declaration binding without widening native completion guarantees."""
    if group is not None and not isinstance(group, GroupSpec):
        raise TypeError("group must be a GroupSpec or None")

    def factory(
        id: str, module: Any, parameter_names: Mapping[str, str], *, activation_policy: str,
        compile_options: Mapping[str, Any] | None = None,
    ) -> Invocation:
        selected_group, selected_handle, descriptions = _describe(
            module, group, process_group, supported_adapters=block_type.supported_adapters,
        )
        if not descriptions:
            return Invocation(id, FunctionalBlock(module, parameter_names, activation_policy=activation_policy,
                                                 compile_options=compile_options))
        block = block_type(
            module, parameter_names, activation_policy=activation_policy,
            invocation_id=id, group=selected_group, process_group=selected_handle, descriptions=descriptions,
            compile_options=compile_options,
        )
        signature = repr(descriptions)
        communication = BlockCommunication(
            forward=FusedOpContract(block_type.protocols[0], selected_group.name, signature),
            backward=FusedOpContract(block_type.protocols[1], selected_group.name, signature),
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

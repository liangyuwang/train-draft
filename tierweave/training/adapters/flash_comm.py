"""Completion binding for the bundled FlashComm MoE training component.

FlashComm's fused forward runs on the calling stream, including its post-push
barrier and local reduction. The component's reference backward uses joined
native collectives. Caller-owned symmetric memory remains live through phase
completion; failure drains CUDA before retained objects may be released.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ...core.communication import GroupSpec
from ...core.graph import Lane, TaskContext
from ...runtime.fused import FusedImplementation
from .contracts import Invocation
from .functional import FunctionalBlock
from .parallel import _ParallelFunctionalBlock, _UNDECLARED, _make_parallel_invocation_factory


_PROTOCOLS = ("tierweave.flash_comm.forward.v1", "tierweave.flash_comm.backward.v1")


def _bindings(module: Any) -> tuple[tuple[str, Any, Any], ...]:
    result = []
    for path, child in module.named_modules():
        if getattr(child, "parallel_adapter", None) != "flash_comm":
            continue
        kernels = getattr(child, "parallel_buffer", None)
        if not callable(getattr(kernels, "dispatch_group_gemm", None)) or not callable(
            getattr(kernels, "group_gemm_combine", None)
        ):
            raise TypeError("FlashComm parallel_buffer must be an EPOverlapKernels context")
        context = getattr(kernels, "overlap_context", None)
        if context is None or getattr(kernels, "_finalized", True):
            raise RuntimeError("FlashComm context is uninitialized or finalized")
        handle = child.parallel_process_group
        if handle is None:
            import torch.distributed as dist

            handle = dist.group.WORLD
        if getattr(kernels, "ep_group", None) is not handle:
            raise ValueError("FlashComm context group differs from the module binding")
        result.append((path, kernels, context))
    return tuple(result)


@dataclass
class _FlashCommCompletion:
    bindings: tuple[tuple[str, Any, Any], ...]
    failed: bool = False


class _FlashCommFunctionalBlock(_ParallelFunctionalBlock):
    protocols = _PROTOCOLS
    supported_adapters = ("native", "flash_comm")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._bindings = _bindings(self.module)
        children = dict(self._schema.nodes)
        self._binding_owners = tuple((children[path], kernels, overlap) for path, kernels, overlap in self._bindings)
        self._device = None
        if self._bindings:
            import torch
            import torch.distributed as dist

            if dist.get_backend(self._process_group) != "nccl":
                raise ValueError("FlashComm invocations require NCCL")
            self._device = torch.device("cuda", torch.cuda.current_device())

    def _prepare(self, context: TaskContext, phase: str) -> _FlashCommCompletion:
        self._validate_context(context, phase)
        for child, kernels, overlap in self._binding_owners:
            if (getattr(child, "parallel_buffer", None) is not kernels
                    or getattr(kernels, "overlap_context", None) is not overlap):
                raise RuntimeError("FlashComm contexts changed after invocation construction")
            if getattr(kernels, "_finalized", True):
                raise RuntimeError("FlashComm context is uninitialized or finalized")
            if getattr(kernels, "ep_group", None) is not self._process_group:
                raise ValueError("FlashComm context group differs from the module binding")
            if (not callable(getattr(kernels, "dispatch_group_gemm", None))
                    or not callable(getattr(kernels, "group_gemm_combine", None))):
                raise TypeError("FlashComm parallel_buffer must be an EPOverlapKernels context")
        if self._bindings and getattr(context.backend, "device", None) != self._device:
            raise ValueError("FlashComm context must use the bound CUDA task backend device")
        completion = _FlashCommCompletion(self._bindings)
        context.retain(completion)
        return completion

    def forward(self, input: Any, lease: Any, version: int, *, context: TaskContext) -> Any:
        completion = self._prepare(context, "forward")
        try:
            return FunctionalBlock.forward(self, input, lease, version)
        except BaseException:
            completion.failed = True
            raise

    def backward(self, record: Any, grad_output: Any, lease: Any, store: Any,
                 *, context: TaskContext) -> Any:
        completion = self._prepare(context, "backward")
        try:
            return FunctionalBlock.backward(self, record, grad_output, lease, store)
        except BaseException:
            completion.failed = True
            raise


def _finish_flash_comm(context: TaskContext) -> None:
    completions = [value for value in context.retained if isinstance(value, _FlashCommCompletion)]
    if len(completions) != 1:
        raise RuntimeError("FlashComm finalization requires its bound phase completion record")
    if completions[0].failed and completions[0].bindings:
        import torch

        torch.cuda.synchronize(context.backend.device)


def make_flash_comm_invocation_factory(
    group: GroupSpec | None = None, process_group: Any = _UNDECLARED,
) -> Callable[..., Invocation]:
    """Bind bundled FlashComm/native units with completion-ordered protocols.

    Register flash_comm_fused_implementations() with the backend. The caller
    creates and collectively finalizes EPOverlapKernels only after all work is
    drained. Recompute repeats the fused forward using fresh injected weights;
    retain saves private inputs/weights for the native reference backward.
    Buffers must not be shared across concurrently scheduled calls or engines.
    """
    return _make_parallel_invocation_factory(group, process_group, _FlashCommFunctionalBlock)


def flash_comm_fused_implementations() -> tuple[FusedImplementation, ...]:
    """Register current-stream completion and fail-stop cleanup."""
    return tuple(FusedImplementation(protocol, _finish_flash_comm, lanes=(Lane.COMPUTE,))
                 for protocol in _PROTOCOLS)


__all__ = ("make_flash_comm_invocation_factory", "flash_comm_fused_implementations")

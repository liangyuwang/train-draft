"""Completion adapter for the bundled synchronous DeepEP v2 MoE component.

The component calls dispatch/combine with async_with_compute_stream=False.
DeepEP joins its communication stream to the calling CUDA stream before each
successful return, including before autograd consumes a received tensor. The
adapter keeps the caller-owned buffer alive through task completion and drains
the device after an exception that may have bypassed DeepEP's stream epilogue.
Buffer creation/destruction belongs to explicit, drained application setup and
teardown; this adapter never destroys a buffer or initializes distributed state.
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


_PROTOCOLS = ("tierweave.deep_ep.forward.v1", "tierweave.deep_ep.backward.v1")


def _buffers(module: Any) -> tuple[tuple[str, Any, Any], ...]:
    bindings = []
    for path, child in module.named_modules():
        if getattr(child, "parallel_adapter", None) != "deep_ep":
            continue
        buffer = getattr(child, "parallel_buffer", None)
        if (buffer is None or not callable(getattr(buffer, "dispatch", None))
                or not callable(getattr(buffer, "combine", None))):
            raise TypeError("DeepEP parallel_buffer must expose dispatch and combine")
        runtime = getattr(buffer, "runtime", None)
        if runtime is None:
            raise RuntimeError("DeepEP parallel_buffer is uninitialized or destroyed")
        handle = child.parallel_process_group
        if handle is None:
            import torch.distributed as dist

            handle = dist.group.WORLD
        if getattr(buffer, "group", None) is not handle:
            raise ValueError("DeepEP buffer group differs from the module process-group binding")
        bindings.append((path, buffer, runtime))
    return tuple(bindings)


@dataclass
class _DeepEPCompletion:
    buffers: tuple[Any, ...]
    runtimes: tuple[Any, ...]
    failed: bool = False


class _DeepEPFunctionalBlock(_ParallelFunctionalBlock):
    protocols = _PROTOCOLS
    supported_adapters = ("native", "deep_ep")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._buffers = _buffers(self.module)
        children = dict(self._schema.nodes)
        self._buffer_owners = tuple((children[path], buffer, runtime) for path, buffer, runtime in self._buffers)
        unique = {id(buffer): (buffer, runtime) for _, buffer, runtime in self._buffers}
        self._unique_buffers = tuple(pair[0] for pair in unique.values())
        self._unique_runtimes = tuple(pair[1] for pair in unique.values())
        self._device = None
        if self._buffers:
            import torch
            import torch.distributed as dist

            if dist.get_backend(self._process_group) != "nccl":
                raise ValueError("DeepEP invocations require an NCCL process group")
            self._device = torch.device("cuda", torch.cuda.current_device())

    def _prepare_completion(self, context: TaskContext, phase: str) -> _DeepEPCompletion:
        self._validate_context(context, phase)
        if any(getattr(child, "parallel_buffer", None) is not buffer
               or getattr(buffer, "runtime", None) is not runtime
               or getattr(buffer, "group", None) is not self._process_group
               or not callable(getattr(buffer, "dispatch", None))
               or not callable(getattr(buffer, "combine", None))
               for child, buffer, runtime in self._buffer_owners):
            raise RuntimeError("DeepEP buffers changed after invocation construction")
        if self._buffers and getattr(context.backend, "device", None) != self._device:
            raise ValueError("DeepEP buffer must use the bound CUDA task backend device")
        completion = _DeepEPCompletion(self._unique_buffers, self._unique_runtimes)
        context.retain(completion)
        return completion

    def forward(self, input: Any, lease: Any, version: int, *, context: TaskContext) -> Any:
        completion = self._prepare_completion(context, "forward")
        try:
            return FunctionalBlock.forward(self, input, lease, version)
        except BaseException:
            completion.failed = True
            raise

    def backward(
        self, record: Any, grad_output: Any, lease: Any, store: Any, *, context: TaskContext,
    ) -> Any:
        completion = self._prepare_completion(context, "backward")
        try:
            return FunctionalBlock.backward(self, record, grad_output, lease, store)
        except BaseException:
            completion.failed = True
            raise


def _finish_deep_ep(context: TaskContext) -> None:
    completions = [item for item in context.retained if isinstance(item, _DeepEPCompletion)]
    if len(completions) != 1:
        raise RuntimeError("DeepEP finalization requires its bound phase completion record")
    completion = completions[0]
    if completion.failed and completion.buffers:
        import torch

        # A failed external call may not have joined its unexposed comm stream.
        # This is fail-stop cleanup, not distributed failure recovery.
        torch.cuda.synchronize(context.backend.device)


def make_deep_ep_invocation_factory(
    group: GroupSpec | None = None, process_group: Any = _UNDECLARED,
) -> Callable[..., Invocation]:
    """Bind bundled synchronous DeepEP and native modules to whole-block protocols.

    Pure modules retain the ordinary FunctionalBlock path. DeepEP units declare
    parallel_adapter='deep_ep' and a stable caller-owned parallel_buffer. The
    buffer must remain live until all forward/backward work and saved handles
    retire; destroy it only after the engine/backend have drained. Retain and
    recompute use per-invocation routing handles, never a cached weight binding.
    Register deep_ep_fused_implementations() on the CUDA backend. The protocols
    cover completion order only, not asynchronous or launch-overlapped variants.
    """
    return _make_parallel_invocation_factory(group, process_group, _DeepEPFunctionalBlock)


def deep_ep_fused_implementations() -> tuple[FusedImplementation, ...]:
    """Register current-stream completion and failure cleanup for DeepEP phases."""
    return tuple(FusedImplementation(protocol, _finish_deep_ep, lanes=(Lane.COMPUTE,))
                 for protocol in _PROTOCOLS)


__all__ = ("make_deep_ep_invocation_factory", "deep_ep_fused_implementations")

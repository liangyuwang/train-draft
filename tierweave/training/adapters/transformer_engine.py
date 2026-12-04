"""Completion adapter for the bundled Transformer Engine context attention.

The supported TE implementation joins its internal work before exposing outputs
and gradients. This adapter additionally joins its declared auxiliary streams
before the runtime's completion event. A failed phase drains the device because
upstream may raise before waiting on internal, unexposed NCCL Work objects.
This is cleanup, not recovery from a failed distributed operation.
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


_PROTOCOLS = ("tierweave.transformer_engine.cp.forward.v1", "tierweave.transformer_engine.cp.backward.v1")


def _streams(module: Any) -> tuple[tuple[str, Any], ...]:
    streams = []
    for path, child in module.named_modules():
        if getattr(child, "parallel_adapter", None) == "transformer_engine":
            import torch

            stream = getattr(child, "parallel_stream", None)
            if not isinstance(stream, torch.cuda.Stream):
                raise TypeError("Transformer Engine parallel_stream must be an explicit CUDA stream")
            streams.append((path, stream))
    return tuple(streams)


@dataclass
class _TECompletion:
    streams: tuple[Any, ...]
    failed: bool = False


class _TransformerEngineFunctionalBlock(_ParallelFunctionalBlock):
    protocols = _PROTOCOLS
    supported_adapters = ("native", "transformer_engine")

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._streams = _streams(self.module)
        children = dict(self._schema.nodes)
        self._stream_owners = tuple((children[path], stream) for path, stream in self._streams)
        self._unique_streams = tuple({id(stream): stream for _, stream in self._streams}.values())

    def _prepare_completion(self, context: TaskContext, phase: str) -> _TECompletion:
        self._validate_context(context, phase)
        if any(getattr(child, "parallel_stream", None) is not stream for child, stream in self._stream_owners):
            raise RuntimeError("Transformer Engine parallel streams changed after invocation construction")
        device = getattr(context.backend, "device", None)
        if self._streams and (getattr(device, "type", None) != "cuda"
                              or any(stream.device != device for stream in self._unique_streams)):
            raise ValueError("Transformer Engine streams must use the CUDA task backend's device")
        # Shared streams are joined once, while child paths still participate in
        # the binding check above. A new record belongs to each scheduled phase.
        completion = _TECompletion(self._unique_streams)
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


def _finish_transformer_engine(context: TaskContext) -> None:
    completions = [item for item in context.retained if isinstance(item, _TECompletion)]
    if len(completions) != 1:
        raise RuntimeError("Transformer Engine finalization requires its bound phase completion record")
    completion = completions[0]
    if not completion.streams:
        return
    import torch

    # The phase validator restricts all streams to the backend's one device.
    if completion.failed:
        torch.cuda.synchronize(context.backend.device)
    else:
        current = torch.cuda.current_stream(context.backend.device)
        for stream in completion.streams:
            current.wait_stream(stream)


def make_transformer_engine_invocation_factory(
    group: GroupSpec | None = None, process_group: Any = _UNDECLARED,
) -> Callable[..., Invocation]:
    """Bind bundled TE CP and native modules to completion-ordered invocations.

    Each atomic unit still uses one declared group. Pure units use ordinary
    FunctionalBlock; native-only units need no CUDA streams. TE units require
    a CUDA backend on the declared streams' device. The bundled non-quantized,
    zero-dropout TE attention supports retain and recompute. This adapter does
    not certify arbitrary external asynchronous kernels or launch overlap.
    Omitted bindings are discovered per unit; explicit GroupSpec and native
    handle constrain declarations. An explicit None handle denotes WORLD.
    Register ``transformer_engine_fused_implementations()`` with the backend.
    """
    return _make_parallel_invocation_factory(group, process_group, _TransformerEngineFunctionalBlock)


def transformer_engine_fused_implementations() -> tuple[FusedImplementation, ...]:
    """Register stream completion and failure cleanup for the TE CP adapter."""
    return tuple(FusedImplementation(protocol, _finish_transformer_engine, lanes=(Lane.COMPUTE,))
                 for protocol in _PROTOCOLS)


__all__ = ("make_transformer_engine_invocation_factory", "transformer_engine_fused_implementations")

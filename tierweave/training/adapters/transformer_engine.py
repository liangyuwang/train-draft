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
from ...runtime.backends.streams import (
    drain_failed_device, join_streams, require_external_stream, validate_stream_devices,
)
from ...runtime.fused import FusedImplementation
from .contracts import Invocation
from .functional import FunctionalBlock
from .parallel import _ParallelFunctionalBlock, _UNDECLARED, _make_parallel_invocation_factory


_PROTOCOLS = ("tierweave.transformer_engine.cp.forward.v1", "tierweave.transformer_engine.cp.backward.v1")


def _streams(module: Any) -> tuple[tuple[str, Any], ...]:
    streams = []
    for path, child in module.named_modules():
        if getattr(child, "parallel_adapter", None) == "transformer_engine":
            stream = getattr(child, "parallel_stream", None)
            require_external_stream(stream, "Transformer Engine parallel_stream")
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
        if self._streams:
            validate_stream_devices(getattr(context.backend, "device", None), self._unique_streams, "Transformer Engine")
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
    if completion.failed:
        drain_failed_device(context.backend.device)
    else:
        join_streams(context.backend.device, completion.streams)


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

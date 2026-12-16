"""Stage-boundary transport over the shared communication/runtime mechanisms.

The inference graph owns stage order and all-rank admission. Prepare each
payload before agreeing admission, then post its matched transfer. This backend
borrows the native group, allocates no persistent tensor storage and retains
per-call payloads only through the runtime task's actual completion.
"""
from __future__ import annotations

from typing import Any

from ...communication.binding import bind_communication
from ...communication.backends.torch_distributed import describe_group_backend
from ...core.communication import GroupSpec, P2PTransfer
from ...core.graph import Lane, TaskContext
from ...core.tensors import TensorSpec
from ...runtime.backends.placement import resolve_device


class PipelineTransport:
    """Prepare one ordered PP path; peers are group-local stage indices.

    The caller initializes and retires the group. Its all-rank setup agreement
    must precede subset P2P participation, including on NCCL. Graph tasks keep
    posting order explicit and register every native Work with the runtime.
    """

    def __init__(self, group: GroupSpec, process_group: Any, device: Any) -> None:
        import torch

        self.communication = bind_communication(
            process_group, group_spec=group, operations=("p2p", "broadcast"))
        self.group = group
        self.process_group = self.communication.process_group
        self.rank = self.communication.local_rank
        self.device = resolve_device(torch, device)
        if self.device.type not in describe_group_backend(self.communication.backend).devices:
            raise ValueError("Pipeline transport must support the execution device")
        self._dist = self.communication.dist
        self._world = self._dist.group.WORLD
        self._closed = False

    def check(self) -> None:
        if self._closed:
            raise RuntimeError("Pipeline transport is closed")
        if (not self._dist.is_initialized() or self._dist.group.WORLD is not self._world
                or self._dist.get_rank(self.process_group) != self.rank):
            raise RuntimeError("Pipeline process-group lifecycle changed; rebuild the engine")

    def prepare(self, context: TaskContext, tensor: Any, shape: tuple[int, ...], dtype: Any) -> Any:
        """Allocate a receive payload or validate/contiguize a send payload.

        Run before the graph's all-rank preparation vote: allocation or layout
        rejection must not leave a peer waiting in a native send/receive.
        """
        self.check()
        if context.backend.device != self.device:
            raise ValueError("Pipeline task and transport devices must match")
        torch = context.backend.torch
        if tensor is not None and (not isinstance(tensor, torch.Tensor) or tensor.device != self.device):
            raise ValueError("Pipeline payload must be a tensor on the execution device")
        if dtype == torch.int64:
            # Generation IDs have shape [rows]; top-k scores return [positions, k] IDs.
            if len(shape) not in (1, 2) or any(type(n) is not int or n < 0 for n in shape):
                raise ValueError("Pipeline token IDs require a vector or matrix shape")
            if tensor is None:
                return torch.empty(shape, dtype=dtype, device=self.device)
            if tensor.dtype != dtype or tuple(tensor.shape) != shape:
                raise ValueError("Pipeline token IDs must match the selected rows")
        else:
            spec = TensorSpec(shape, str(dtype).removeprefix("torch."))
            if tensor is None:
                return spec.allocate(context)
            spec.check(tensor)
        return tensor.contiguous()

    def _peer(self, stage: int) -> int:
        if type(stage) is not int or not 0 <= stage < self.group.size:
            raise ValueError("Pipeline peer must be a valid group-local stage")
        return self.group.ranks[stage]

    def _context(self, context: TaskContext, tensor: Any) -> None:
        self.check()
        if (context.lane is not Lane.COMM or context.communication_order is None
                or context.backend.device != self.device):
            raise ValueError("Pipeline transport requires an ordered COMM task on its device")
        if tensor.device != self.device or not tensor.is_contiguous():
            raise ValueError("Prepare a contiguous pipeline payload before communication")
        context.retain(self, self.process_group, tensor)

    def send(self, context: TaskContext, tensor: Any, destination: int) -> Any:
        self._context(context, tensor)
        transfer = P2PTransfer("send", tensor, self._peer(destination))
        context.track_works(self.communication.batch_p2p(
            (transfer,), on_post_error=context.record_completion_failure))
        return tensor

    def receive(self, context: TaskContext, tensor: Any, source: int) -> Any:
        self._context(context, tensor)
        transfer = P2PTransfer("recv", tensor, self._peer(source))
        context.track_works(self.communication.batch_p2p(
            (transfer,), on_post_error=context.record_completion_failure))
        return tensor

    def broadcast(self, context: TaskContext, tensor: Any, source: int) -> Any:
        self._context(context, tensor)
        context.track_work(self.communication.broadcast(tensor, src=self._peer(source), async_op=True))
        return tensor

    def close(self) -> None:
        """Retire this binding after runtime drain; the caller keeps its group."""
        self._closed = True

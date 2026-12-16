"""NCCL collective batching: submission validation and aggregate work.

The planner owns batch boundaries. This adapter never groups calls by local
readiness, flattens tensors, or uses a CPU transport as a CUDA fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..core.communication import CommunicationCall
from ..core.graph import Lane, TaskContext
from ..communication.collectives.coalesced import BATCH_DTYPES, BATCH_KINDS, NCCL_BATCH, ROOTED_KINDS

# Keep existing serialized capability descriptors importable.
from .backends.coalescing import CoalescingCapability, probe_coalescing_capability


@dataclass
class _BatchPlan:
    calls: tuple[CommunicationCall, ...]
    spec: Any
    orders: tuple[int, ...]
    intervals: tuple[tuple[int, int], ...] | None = None


def _prepare_batch(calls: tuple[CommunicationCall, ...], spec: Any) -> _BatchPlan:
    if any(not isinstance(call, CommunicationCall) for call in calls):
        raise TypeError("Collective batch members must be CommunicationCall values")
    first = calls[0]
    orders = tuple(call.order for call in calls)
    if orders != tuple(sorted(set(orders))):
        raise ValueError("Collective batch ordinals must be strictly increasing")
    if first.operation not in BATCH_KINDS:
        raise ValueError("Unsupported coalesced collective operation")
    if first.dtype not in BATCH_DTYPES:
        raise ValueError("Collective batch tensor dtype is unsupported by the NCCL adapter")
    rooted = first.operation in ROOTED_KINDS
    for call in calls:
        if (call.group != first.group or call.operation != first.operation or call.dtype != first.dtype
                or call.domain != "device" or call.communication_queue != first.group
                or call.peer is not None or call.input_splits is not None or call.output_splits is not None
                or call.transfers or call.fused is not None or call.coalesced):
            raise ValueError("Collective batch members must use one group, operation, dtype and queue")
        if rooted:
            if call.root not in spec.ranks:
                raise ValueError("Collective batch root must belong to its process group")
        elif call.root is not None:
            raise ValueError("All-reduce batch members cannot declare roots")
    return _BatchPlan(calls, spec, orders)


def validate_collective_batch(
    context: TaskContext, tensors: Sequence[Any], calls: Sequence[CommunicationCall], groups: Any,
    *, cache: dict[int, _BatchPlan] | None = None,
) -> tuple[tuple[Any, ...], tuple[CommunicationCall, ...]]:
    """Validate current tensors against a bounded cache of immutable batch plans.

    The optional cache is communicator-owned and retains descriptors/numbers only.
    Current storage intervals are read each time; only an identical interval list
    can reuse its overlap proof. No tensor, work, or context enters the cache.
    """
    import torch

    tensors, calls = tuple(tensors), tuple(calls)
    if len(calls) < 2 or len(tensors) != len(calls):
        raise ValueError("Collective batches require at least two matching tensors and calls")
    first = calls[0]
    if not isinstance(first, CommunicationCall):
        raise TypeError("Collective batch members must be CommunicationCall values")
    if context.lane is not Lane.COMM or context.communication_order != first.order:
        raise ValueError("Collective batch requires its declared device task and first ordinal")
    if context.communication_queue != first.group:
        raise ValueError("Collective batch queue must match its process group")
    spec, _ = groups.resolve(first.group)
    prepared = None if cache is None else cache.get(id(calls))
    if prepared is None or prepared.calls is not calls or prepared.spec is not spec:
        prepared = _prepare_batch(calls, spec)
        if cache is not None:
            if len(cache) >= 128:
                cache.clear()
            cache[id(calls)] = prepared
    if getattr(context, "coalesced", ()) != prepared.orders:
        raise ValueError("Collective batch ordinals differ from the declared task")
    device = None
    intervals = []
    for tensor, call in zip(tensors, calls):
        if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda" or not tensor.is_contiguous():
            raise ValueError("Collective batches require contiguous CUDA tensors")
        if tuple(tensor.shape) != call.shape or str(tensor.dtype).removeprefix("torch.") != call.dtype:
            raise ValueError("Collective batch tensor shape/dtype differs from its declaration")
        if device is None:
            device = tensor.device
        elif tensor.device != device:
            raise ValueError("Collective batch tensors must use the same CUDA device")
        if tensor.numel():
            start = tensor.data_ptr()
            intervals.append((start, start + tensor.numel() * tensor.element_size()))
    current = tuple(intervals)
    if current != prepared.intervals:
        intervals.sort()
        if any(right[0] < left[1] for left, right in zip(intervals, intervals[1:])):
            raise ValueError("Collective batch tensors must not overlap in storage")
        prepared.intervals = current
    return tensors, calls


def submit_collective_batch(
    context: TaskContext, tensors: tuple[Any, ...], calls: tuple[CommunicationCall, ...],
    *, handle: Any, dist: Any,
) -> None:
    """Track one aggregate completion, including after a partial launch error.

    PyTorch's manager does not guarantee cleanup if its body raises. Catch the
    launch failure inside the context so it receives a normal exit and can
    close its native group. Preserve the original failure if cleanup also fails.
    """
    submission = NCCL_BATCH.execute(tensors, calls, handle=handle, dist=dist)
    if submission.work is not None:
        context.track_work(submission.work)
    if submission.failure is not None:
        raise submission.failure

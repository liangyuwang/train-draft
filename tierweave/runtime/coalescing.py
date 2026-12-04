"""NCCL collective batching: setup evidence, validation, and aggregate work.

The planner owns batch boundaries. This adapter never groups calls by local
readiness, flattens tensors, or uses a CPU transport as a CUDA fallback.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import inspect
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ..core.communication import CommunicationCall
from ..core.graph import Lane, TaskContext
from .communication_policy import _nccl_version


@dataclass(frozen=True)
class CoalescingCapability:
    """Pickle-friendly local evidence; the signature contains local identities.

    Ranks negotiate ``supported``, not equality of these local signatures.
    A signature is compared only against the same rank's frozen setup evidence.
    """

    supported: bool
    reason: str
    signature: tuple[Any, ...] = ()
    compatibility: tuple[Any, ...] = ()

    @cached_property
    def routes(self) -> Mapping[str, Any]:
        return MappingProxyType({entry[0]: entry for entry in self.signature[5]}
                                if len(self.signature) > 5 else {})

    def __reduce__(self) -> Any:
        # Runtime indexes are derived; serialize only the original evidence.
        return type(self), (self.supported, self.reason, self.signature, self.compatibility)


def probe_coalescing_capability(groups: Any, device: Any) -> CoalescingCapability:
    """Check the PyTorch 2.x private API and actual local NCCL routes.

    The adapter supports the homogeneous manager protocol present since 2.5.
    A future major version must be reviewed explicitly. Grouping on a single
    communicator does not require NCCL 2.26's independent-queue launch policy.
    No collective is issued and no process group is created by this probe.
    """
    try:
        import torch
        import torch.distributed as dist

        selected = torch.device(device)
        version = str(torch.__version__)
        prefix = (version, str(selected))
        if selected.type != "cuda":
            return CoalescingCapability(False, "Collective coalescing requires CUDA/NCCL", prefix)
        if selected.index is None:
            selected = torch.device("cuda", torch.cuda.current_device())
        if not torch.cuda.is_available() or not dist.is_available() or not dist.is_initialized():
            return CoalescingCapability(False, "CUDA distributed communication is not initialized", prefix)
        if getattr(groups, "_closed", False):
            return CoalescingCapability(False, "Process groups are closed", prefix)
        nccl = _nccl_version(torch)
        if nccl is None or nccl < (2, 2, 0):
            return CoalescingCapability(False, "Loaded NCCL does not provide collective grouping", prefix)
        manager = getattr(dist.distributed_c10d, "_coalescing_manager", None)
        token_provider = getattr(groups, "route_token", None)
        token = None
        if callable(token_provider):
            token = (token_provider(), version, str(selected), nccl, manager, dist.get_backend)
            cache = getattr(groups, "_coalescing_probe_cache", {})
            previous = cache.get(str(selected))
            if previous is not None and previous[0] == token:
                return previous[1]
        version_match = re.match(r"^(\d+)\.(\d+)", version)
        if version_match is None or int(version_match[1]) != 2 or int(version_match[2]) < 5:
            return CoalescingCapability(False, "Collective coalescing requires the supported PyTorch 2.x API (2.5+)", prefix)
        if not callable(manager) or not {"group", "device", "async_ops"}.issubset(inspect.signature(manager).parameters):
            return CoalescingCapability(False, "PyTorch collective manager has an unsupported interface", prefix)
        routes = []
        for name, spec in sorted(groups.specs.items()):
            if groups.rank not in spec.ranks:
                continue
            handle = groups.handles[name]
            backend = str(dist.get_backend(handle)).lower()
            if backend != "nccl":
                return CoalescingCapability(False, "Device process groups are not uniformly NCCL", prefix)
            if any(not callable(getattr(handle, method, None)) for method in (
                "_start_coalescing", "_end_coalescing", "allreduce_coalesced",
            )):
                return CoalescingCapability(False, "NCCL process group lacks collective coalescing hooks", prefix)
            routes.append((name, tuple(spec.ranks), backend, id(handle)))
        if not routes:
            return CoalescingCapability(False, "No local NCCL process groups are available", prefix)
        signature = (version, str(selected), nccl, id(manager), groups.rank, tuple(routes))
        result = CoalescingCapability(True, "Homogeneous NCCL collective batching is available", signature,
                                      ("nccl-collective-batch-v1", version, nccl))
        if token is not None:
            if len(cache) >= 8:
                cache.clear()
            cache[str(selected)] = (token, result)
            groups._coalescing_probe_cache = cache
        return result
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as error:
        return CoalescingCapability(False, f"Cannot verify collective coalescing support: {error}")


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
    if first.operation not in {"reduce", "broadcast", "all_reduce_sum", "all_reduce_max"}:
        raise ValueError("Unsupported coalesced collective operation")
    for call in calls:
        if (call.group != first.group or call.operation != first.operation or call.dtype != first.dtype
                or call.domain != "device" or call.communication_queue != first.group
                or call.peer is not None or call.input_splits is not None or call.output_splits is not None
                or call.transfers or call.fused is not None or call.coalesced):
            raise ValueError("Collective batch members must use one group, operation, dtype and queue")
        if first.operation in {"reduce", "broadcast"}:
            if call.root not in spec.ranks:
                raise ValueError("Collective batch root must belong to its process group")
        elif call.root is not None:
            raise ValueError("All-reduce batch members cannot declare roots")
        if call.dtype not in {"float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool"}:
            raise ValueError("Collective batch tensor dtype is unsupported by the NCCL adapter")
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
    failure: BaseException | None = None
    manager = None
    # all_reduce is captured in Python and lowered to allreduce_coalesced,
    # whose NCCL implementation owns its native group and completion event.
    # Rooted operations instead need the manager's native start/end hooks.
    device = tensors[0].device if calls[0].operation in {"reduce", "broadcast"} else None
    try:
        with dist.distributed_c10d._coalescing_manager(
            group=handle, device=device, async_ops=True,
        ) as manager:
            try:
                for tensor, call in zip(tensors, calls):
                    if call.operation == "reduce":
                        dist.reduce(tensor, dst=call.root, op=dist.ReduceOp.SUM, group=handle, async_op=True)
                    elif call.operation == "broadcast":
                        dist.broadcast(tensor, src=call.root, group=handle, async_op=True)
                    else:
                        op = dist.ReduceOp.SUM if call.operation == "all_reduce_sum" else dist.ReduceOp.MAX
                        dist.all_reduce(tensor, op=op, group=handle, async_op=True)
            except BaseException as error:
                failure = error
    except BaseException as error:
        if failure is None:
            failure = error
    finally:
        if manager is not None:
            context.track_work(manager)
    if failure is not None:
        raise failure

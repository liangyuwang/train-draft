"""One ordered NCCL batch and its aggregate completion, including failures.

Implementation index (backend/device):
    torch_nccl_coalesced   NCCL/CUDA; async; aggregate Work and failure result.

The caller prepares homogeneous, nonoverlapping calls and owns tensor lifetime,
group lifetime and completion. This executable neither plans batches nor waits
for their aggregate Work. It is explicitly selected, not a default binding op.
The registration below owns the detailed applicability conditions.
"""
from __future__ import annotations

from typing import Any, NamedTuple

from ...core.communication import CommunicationCall
from ...core.graph import wait_for_works
from ..catalog import register_communication_implementation
from ..contracts import CommunicationConditions, CommunicationImplementation
from .common import DTYPES


class CoalescedSubmission(NamedTuple):
    work: Any | None
    failure: BaseException | None


class _BatchCompletion(NamedTuple):
    """Retain the manager and join only the aggregate handles exposed on exit."""

    manager: Any
    native: bool
    exit_error: BaseException | None

    def wait(self) -> None:
        try:
            # c10d's manager.wait() discards the return values of its
            # aggregate waits. Other managers own their completion protocol.
            handles = self.manager.works if self.native else (self.manager,)
            if self.manager is None or not handles:
                raise RuntimeError("Collective batch returned no aggregate completion")
            wait_for_works(handles)
        except BaseException as error:
            if self.exit_error is None:
                raise
            raise self.exit_error from error
        if self.exit_error is not None:
            raise self.exit_error


def submit_coalesced_collectives(
    tensors: tuple[Any, ...], calls: tuple[CommunicationCall, ...], *, handle: Any, dist: Any,
) -> CoalescedSubmission:
    """Submit already validated calls; expose Work even after a partial failure.

    PyTorch's manager must receive a normal body exit to close its native group.
    The caller must retain/join the returned Work before propagating the failure.
    A secondary manager-exit failure never replaces the original launch error.
    """
    failure: BaseException | None = None
    exit_error = None
    manager = None
    entered = False
    # all_reduce lowers to allreduce_coalesced, which owns native grouping.
    # Rooted collectives instead need the manager's device start/end hooks.
    device = tensors[0].device if calls[0].operation in {"reduce", "broadcast"} else None
    try:
        with dist.distributed_c10d._coalescing_manager(
            group=handle, device=device, async_ops=True,
        ) as manager:
            entered = True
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
        exit_error = error
        if failure is None:
            failure = error
    if entered:
        native = type(manager) is getattr(dist.distributed_c10d, "_CoalescingManager", None)
        manager = _BatchCompletion(manager, native, exit_error)
    return CoalescedSubmission(manager, failure)


register_communication_implementation(CommunicationImplementation(
    "torch_nccl_coalesced", "collective_batch", "torch.distributed",
    (CommunicationConditions("nccl", ("cuda",), DTYPES,
                             reductions=("none", "sum", "max"), async_modes=(True,)),),
    "tierweave.communication.collective_batch.v1",
    completion="aggregate_work_and_failure",
    dependencies=("torch>=2.5,<3", "NCCL>=2.2"),
    constraints=(
        "Caller validates at least two ordered calls with one group, operation and dtype before launch.",
        "Calls are homogeneous reduce, broadcast, all_reduce_sum or all_reduce_max; rooted calls use global ranks.",
        "Tensors are contiguous, nonoverlapping CUDA storage on one device and match the declared calls.",
        "Caller verifies native coalescing hooks and retains aggregate Work even when submission reports a failure.",
    )), submit_coalesced_collectives, default=False)


__all__ = ("CoalescedSubmission", "submit_coalesced_collectives")

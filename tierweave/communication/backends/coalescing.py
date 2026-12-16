"""Native PyTorch collective batching and aggregate Work completion.

Callers validate homogeneous NCCL batches and own group and tensor lifetimes.
This adapter submits work without waiting or inspecting device availability.
"""
from __future__ import annotations

from typing import Any, NamedTuple

from ...core.communication import CommunicationCall
from ...core.graph import wait_for_works


def coalescing_manager(dist: Any) -> Any:
    """Return the loaded manager for capability and route checks, if present."""
    return getattr(getattr(dist, "distributed_c10d", None), "_coalescing_manager", None)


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
    device = tensors[0].device if calls[0].root is not None else None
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


__all__ = ("CoalescedSubmission", "coalescing_manager", "submit_coalesced_collectives")

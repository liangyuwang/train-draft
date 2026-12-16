"""One ordered NCCL batch and its aggregate completion, including failures.

Implementation index (backend/device):
    torch_nccl_coalesced   NCCL/CUDA; async; aggregate Work and failure result.

The caller prepares homogeneous, nonoverlapping calls and owns tensor lifetime,
group lifetime and completion. This executable neither plans batches nor waits
for their aggregate Work. It is explicitly selected, not a default binding op.
The registration below owns the detailed applicability conditions.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any, NamedTuple

from ...core.communication import CommunicationCall
from ...core.graph import wait_for_works
from ..backends.nccl import _nccl_version, coalescing_group_error, coalescing_library_error
from ..catalog import register_communication_implementation
from ..comparisons import Plan, Trial, comparison, payload_metrics
from ..contracts import CommunicationConditions, CommunicationImplementation
from .all_reduce import TORCH_ALL_REDUCE
from .broadcast import TORCH_BROADCAST
from .common import DTYPES
from .reduce import TORCH_REDUCE


# Native submission calls c10d directly. Only these exact registrations
# can be replaced by it, even if another implementation advertises batching.
NCCL_PRIMITIVES = MappingProxyType({item.info.operation: item for item in (
    TORCH_ALL_REDUCE, TORCH_BROADCAST, TORCH_REDUCE,
)})
ROOTED_KINDS = frozenset(("reduce", "broadcast"))
BATCH_KINDS = ROOTED_KINDS | {"all_reduce_sum", "all_reduce_max"}
BATCH_DTYPES = frozenset(DTYPES)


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
    device = tensors[0].device if calls[0].operation in ROOTED_KINDS else None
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


NCCL_BATCH = register_communication_implementation(CommunicationImplementation(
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


def _complete_submission(submission):
    """Drain even a partially submitted batch before reporting the launch error."""
    if submission.work is not None:
        try:
            wait_for_works((submission.work,))
        except BaseException as error:
            if submission.failure is not None:
                raise submission.failure from error
            raise
    if submission.failure is not None:
        raise submission.failure
    if submission.work is None:
        raise RuntimeError("Collective batch returned no aggregate completion")


@comparison("collective_batch", rows=8, columns=16, dtype="float32", batch_size=2, kind="all_reduce_sum", root=0)
def _batch_inputs(*, rows, columns, dtype, batch_size, kind, root):
    if type(batch_size) is not int or batch_size < 2:
        raise ValueError("A collective batch requires at least two members")
    if kind not in BATCH_KINDS:
        raise ValueError("Unsupported collective batch kind")
    rooted = kind in ROOTED_KINDS
    if not rooted and root != 0:
        raise ValueError("Only rooted batch members can select a root")
    reduction = {"broadcast": "none", "all_reduce_max": "max"}.get(kind, "sum")
    shape = (rows, columns)

    def observe(ctx, tensors):
        import torch

        return {} if kind == "reduce" and ctx.rank != root else {"output": torch.stack(tensors)}

    def reference(ctx):
        import torch

        def result(index):
            if kind == "broadcast":
                return ctx.tensor(root, shape, index)
            values = torch.stack([ctx.tensor(rank, shape, index) for rank in range(ctx.size)])
            return values.amax(0) if reduction == "max" else values.sum(0, dtype=ctx.dtype)

        return observe(ctx, [result(i) for i in range(batch_size)])

    def formula(ctx):
        values = None
        for rank in range(ctx.size):
            items = [ctx.tensor(rank, shape, i) for i in range(batch_size)]
            if kind == "broadcast":
                if rank == root:
                    return observe(ctx, items)
            elif values is None:
                values = items
            else:
                values = [a.maximum(b) if reduction == "max" else a + b for a, b in zip(values, items, strict=True)]
        return observe(ctx, values)

    def prepare(ctx):
        import torch
        import torch.distributed as dist

        native = ctx.name != "functional"
        if native and ctx.registration.execute is submit_coalesced_collectives:
            manager = getattr(dist.distributed_c10d, "_coalescing_manager", None)
            error = (coalescing_group_error(dist.get_backend(ctx.group), ctx.group)
                     or coalescing_library_error(torch.__version__, _nccl_version(torch), manager))
            if error:
                return error
        target = ctx.spec.ranks[root] if rooted else None
        tensors = tuple(ctx.inplace(shape, i) for i in range(batch_size))
        calls = tuple(CommunicationCall(i, ctx.spec.name, kind, shape, dtype, root=target) for i in range(batch_size))

        def run():
            if native:
                _complete_submission(ctx.registration.execute(tensors, calls, handle=ctx.group, dist=dist))
            else:
                # The unbatched reference completes the same ordered operations.
                for tensor in tensors:
                    if kind == "broadcast":
                        ctx.wait(dist.broadcast(tensor, src=target, group=ctx.group, async_op=True))
                    elif kind == "reduce":
                        ctx.wait(dist.reduce(tensor, dst=target, group=ctx.group, async_op=True))
                    else:
                        op = dist.ReduceOp.MAX if reduction == "max" else dist.ReduceOp.SUM
                        ctx.wait(dist.all_reduce(tensor, op=op, group=ctx.group, async_op=True))
            return tensors

        return Trial(run, observe=lambda values: observe(ctx, values))

    metrics = payload_metrics(batch_size * rows * columns, "Sum of batch member tensors",
                              bus_steps=0 if rooted else 2)
    return Plan(reference, formula, prepare, functional=prepare, reduction=reduction, async_op=True, bind_group=False,
                metrics=metrics)


__all__ = ("CoalescedSubmission", "submit_coalesced_collectives")

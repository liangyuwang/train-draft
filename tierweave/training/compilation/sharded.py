"""Invocation-local weight leases and gradient reductions on the joint graph."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from ...core.communication import CommunicationCall, GroupSpec
from ...core.graph import Lane, TaskContext, TaskGraph
from .owner_transfer import OwnerTransfer


class ShardedGradients:
    """One padded FP32 gradient per logical key until its backward RS finishes."""

    def __init__(self, store, lease, transfers):
        self.store = store
        self.weights = lease.tensors
        self.gradients = {key: value.new_zeros((transfers[key].numel,)) for key, value in self.weights.items()}

    def parameter_version(self, key: str) -> int:
        return self.store.parameter_version(key)

    def accumulate(self, key: str, gradient: Any) -> None:
        if key not in self.weights:
            raise ValueError("A backward may only contribute its declared parameter keys")
        if gradient is None:
            return
        weight = self.weights[key]
        if gradient.shape != weight.shape or gradient.device != weight.device or not gradient.is_floating_point():
            raise ValueError(f"Invalid sharded gradient for {key!r}")
        self.gradients[key][:weight.numel()].view_as(weight).add_(gradient.detach())


@dataclass(frozen=True)
class WeightUse:
    task_id: str
    transfer: OwnerTransfer
    backward: str | None = None
    replica_sum: bool = False

    @property
    def groups(self) -> tuple[GroupSpec | None, ...]:
        hybrid = self.transfer.sliced.hybrid
        if hybrid is None:
            return (None,)
        return hybrid.replicas if self.replica_sum else hybrid.shards

    def call(self, order: int, group: GroupSpec | None) -> CommunicationCall:
        if self.replica_sum:
            return CommunicationCall(order, group.name, "all_reduce_sum", (self.transfer.width,), "float32",
                                     communication_queue=group.name)
        return self.transfer.call(order, gather=self.backward is None, row=group)


def _unbound(ctx: TaskContext):
    raise RuntimeError("Sharded weight use requires joint communication binding")


class ShardedWeights:
    """Record uses while lowering blocks, then bind them to global ordinals."""

    def __init__(self, transfers: tuple[OwnerTransfer, ...]):
        self.transfers = {item.keys[0]: item for item in transfers}
        self.uses: list[WeightUse] = []

    def acquire(self, add, name, keys, dependencies, store, version, retain_until):
        gathers = {}
        for key in keys:
            transfer = self.transfers[key]
            def local(ctx, key=key, shape=transfer.buckets[0].regions[0].shape):
                # Even a one-member row must not lend out its persistent master.
                return store.sharded_source(key, version(ctx), ctx).clone().view(shape)

            task = add(f"{name}/gather/{key}", Lane.AUX_COMPUTE,
                       local if transfer.shard_degree == 1 else _unbound, dependencies)
            if transfer.shard_degree > 1:
                self.uses.append(WeightUse(task, transfer))
            gathers[key] = task

        def acquire(ctx):
            tensors = {key: ctx.get(task) for key, task in gathers.items()}
            return store.acquire_sharded_weights(tensors, version(ctx), ctx, retain_until=retain_until)

        return add(f"{name}/load", Lane.AUX_COMPUTE, acquire, tuple(gathers.values()) or dependencies)

    def reduce(self, add, name, keys, backward):
        reductions = {}
        for key in keys:
            transfer = self.transfers[key]
            if transfer.shard_degree == 1:
                task = add(f"{name}/reduce/{key}", Lane.AUX_COMPUTE,
                           lambda ctx, key=key: ctx.get(backward)[1].pop(key), (backward,))
            else:
                task = add(f"{name}/reduce/{key}", Lane.AUX_COMPUTE, _unbound, (backward,))
                self.uses.append(WeightUse(task, transfer, backward))
            if transfer.shard_degree < len(transfer.ranks):
                reduced = task
                task = add(f"{name}/replicate/{key}", Lane.AUX_COMPUTE, _unbound, (reduced,))
                self.uses.append(WeightUse(task, transfer, reduced, replica_sum=True))
            reductions[key] = task
        return reductions

    def bind(
        self, graph: TaskGraph, orders: Mapping[str, int], store, communicator, version: Callable[[TaskContext], int],
    ) -> tuple[CommunicationCall, ...]:
        calls = []
        for use in self.uses:
            hybrid = use.transfer.sliced.hybrid
            route = None if hybrid is None else (
                hybrid.replica_for(store.rank) if use.replica_sum else hybrid.shard_for(store.rank))
            call = use.call(orders[use.task_id], route)
            calls.append(call)
            key = use.transfer.keys[0]
            region = use.transfer.buckets[0].regions[0]

            def run(ctx, key=key, region=region, call=call, use=use):
                current = version(ctx)
                if use.replica_sum:
                    output = ctx.get(use.backward)
                    communicator.all_reduce(ctx, output, group=call.group, operation="sum")
                elif use.backward is None:
                    valid = store.sharded_source(key, current, ctx)
                    source = valid.new_zeros(call.shape)
                    source[:valid.numel()].copy_(valid)
                    output = source.new_empty(call.output_shape)
                    communicator.shard_collective(ctx, call, output, source)
                    return output[:region.numel].view(region.shape)
                else:
                    # The input-gradient consumer must not prolong this
                    # buffer's lifetime. The collective retains its own input.
                    source = ctx.get(use.backward)[1].pop(key)
                    output = source.new_empty(call.output_shape)
                    communicator.shard_collective(ctx, call, output, source)
                    if use.transfer.shard_degree < len(use.transfer.ranks):
                        # The smaller shard replaces the full gradient in its
                        # invocation slot until an in-place column SUM finishes.
                        return output
                ctx.join_works()
                store.accumulate_sharded_gradient(key, output, current, ctx)

            scratch = use.transfer.staging_bytes + call.temporary_bytes
            graph.tasks[use.task_id] = replace(graph.tasks[use.task_id], lane=Lane.COMM, action=run,
                communication_order=call.order, communication_queue=call.communication_queue,
                resources={} if use.replica_sum else {"communication_temporary_bytes": scratch})
        return tuple(calls)

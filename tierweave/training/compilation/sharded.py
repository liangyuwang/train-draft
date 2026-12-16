"""Invocation-local weight leases and gradient reductions on the joint graph."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from ...core.communication import CommunicationCall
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

    def call(self, order: int) -> CommunicationCall:
        return self.transfer.call(order, gather=self.backward is None)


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
            task = add(f"{name}/gather/{key}", Lane.AUX_COMPUTE, _unbound, dependencies)
            self.uses.append(WeightUse(task, self.transfers[key]))
            gathers[key] = task

        def acquire(ctx):
            tensors = {key: ctx.get(task) for key, task in gathers.items()}
            return store.acquire_sharded_weights(tensors, version(ctx), ctx, retain_until=retain_until)

        return add(f"{name}/load", Lane.AUX_COMPUTE, acquire, tuple(gathers.values()) or dependencies)

    def reduce(self, add, name, keys, backward):
        reductions = {}
        for key in keys:
            task = add(f"{name}/reduce/{key}", Lane.AUX_COMPUTE, _unbound, (backward,))
            self.uses.append(WeightUse(task, self.transfers[key], backward))
            reductions[key] = task
        return reductions

    def bind(
        self, graph: TaskGraph, orders: Mapping[str, int], store, communicator, version: Callable[[TaskContext], int],
    ) -> tuple[CommunicationCall, ...]:
        calls = []
        for use in self.uses:
            call = use.call(orders[use.task_id])
            calls.append(call)
            key = use.transfer.keys[0]
            region = use.transfer.buckets[0].regions[0]

            def run(ctx, key=key, region=region, call=call, backward=use.backward):
                current = version(ctx)
                if backward is None:
                    valid = store.sharded_source(key, current, ctx)
                    source = valid.new_zeros(call.shape)
                    source[:valid.numel()].copy_(valid)
                else:
                    # The input-gradient consumer must not prolong this
                    # buffer's lifetime. The collective retains its own input.
                    source = ctx.get(backward)[1].pop(key)
                output = source.new_empty(call.output_shape)
                communicator.shard_collective(ctx, call, output, source)
                if backward is None:
                    return output[:region.numel].view(region.shape)
                ctx.join_works()
                store.accumulate_sharded_gradient(key, output, current, ctx)

            graph.tasks[use.task_id] = replace(graph.tasks[use.task_id], lane=Lane.COMM, action=run,
                communication_order=call.order, communication_queue=call.communication_queue,
                resources={"communication_temporary_bytes": use.transfer.staging_bytes + call.temporary_bytes})
        return tuple(calls)

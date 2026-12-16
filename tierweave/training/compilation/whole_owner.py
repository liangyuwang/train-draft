"""One equal-size transfer over complete update buckets, independent of storage order."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any, Mapping

from ...core.communication import CommunicationCall, SHARD_COLLECTIVES
from ...core.graph import TaskContext
from ...runtime.distributed import Communicator
from ..optimizers.runtime import plain_optimizer_settings
from ..state.layout import BucketLayout, BucketLayoutPlan
from ..state.store import ParameterStore


@dataclass(frozen=True)
class WholeOwnerTransfer:
    """The i-th contiguous wire segment belongs to ranks[i]. No persistent views change."""

    group: str
    ranks: tuple[int, ...]
    buckets: tuple[BucketLayout, ...]
    clone_bytes: int
    recipe_digest: bytes

    @property
    def id(self) -> str:
        return f"whole_owner/{self.group}"

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(key for bucket in self.buckets for key in bucket.keys)

    @property
    def numel(self) -> int:
        return self.buckets[0].numel * len(self.ranks)

    @property
    def wire_bytes(self) -> int:
        return self.numel * 4

    def calls(self, orders: Mapping[str, int]) -> tuple[CommunicationCall, CommunicationCall]:
        full, local = (self.numel,), self.buckets[0].shape
        return (
            CommunicationCall(orders[f"reduce/{self.id}"], self.group, "reduce_scatter", full, "float32",
                              output_shape=local, rank_order=self.ranks, reduction="sum",
                              temporary_bytes=self.clone_bytes, communication_queue=self.group),
            CommunicationCall(orders[f"publish/{self.id}"], self.group, "all_gather_into_tensor", local, "float32",
                              output_shape=full, rank_order=self.ranks, communication_queue=self.group),
        )

    def describe(self, orders: Mapping[str, int]) -> dict[str, Any]:
        rs, ag = self.calls(orders)
        return {
            "group": self.group, "rank_order": self.ranks,
            "bucket_ids": tuple(bucket.id for bucket in self.buckets),
            "elements_per_owner": self.buckets[0].numel,
            "wire_offsets": {region.key: index * bucket.numel + region.offset_elements
                             for index, bucket in enumerate(self.buckets) for region in bucket.regions},
            "reduce_order": rs.order, "publish_order": ag.order,
            "reduce_temporary_bytes": self.wire_bytes + self.clone_bytes,
            "publish_temporary_bytes": self.wire_bytes,
        }


def plan_whole_owner_transfer(
    group: str, plan: BucketLayoutPlan, store: ParameterStore, communicator: Communicator,
) -> WholeOwnerTransfer:
    """Select one direct AdamW bucket per group member, independent of its key count."""
    replica = next((spec for spec in plan.groups if spec.name == group), None)
    if replica is None or replica.size < 2 or plan.optimizer_plan is not None:
        raise ValueError(f"Whole-owner group {group!r} requires replicated direct AdamW parameters")
    owners = {}
    for bucket in plan.buckets:
        if (bucket.group != group or bucket.optimizer_owners or bucket.optimizer_unit is not None
                or bucket.owner_rank in owners):
            raise ValueError(f"Whole-owner group {group!r} requires one complete bucket per owner at {bucket.id!r}")
        if (not bucket.device_publication or bucket.optimizer_state_residency != "device"
                or bucket.effective_gradient_reduction_device != "device"
                or bucket.dtype != "float32" or bucket.grad_storage_dtype != "float32"):
            raise ValueError(f"Whole-owner bucket {bucket.id!r} requires resident FP32 weights and device fields")
        owners[bucket.owner_rank] = bucket
    if set(owners) != set(replica.ranks) or len({b.numel for b in owners.values()}) != 1:
        raise ValueError(f"Whole-owner group {group!r} requires one equal-size bucket per rank")
    buckets = tuple(owners[rank] for rank in replica.ranks)
    # Only the digest travels in the certificate. The layout already fixes
    # the canonical key order, and runtime scalars use the step agreement.
    recipes = hashlib.sha256()
    for key in plan.parameter_order:
        config = store.entries[key].spec.optimizer
        if not plain_optimizer_settings(config) or config.kind != "adamw":
            raise ValueError(f"Whole-owner group {group!r} requires direct AdamW for {key!r}")
        recipes.update(json.dumps(asdict(config), sort_keys=True, allow_nan=False).encode())
    selections = communicator.implementations.get(group, {})
    if not SHARD_COLLECTIVES.issubset(selections):
        raise ValueError(f"Explicitly select reduce_scatter and all_gather_into_tensor for {group!r}")
    clone = replica.size * buckets[0].numel * 4 if selections["reduce_scatter"] == "torch_all_reduce_slice" else 0
    return WholeOwnerTransfer(group, replica.ranks, buckets, clone, recipes.digest())


def reduce_gradients(
    ctx: TaskContext, transfer: WholeOwnerTransfer, store: ParameterStore,
    communicator: Communicator, call: CommunicationCall,
) -> None:
    """RS writes the existing owner gradient view used by statistics and optimizer math."""
    import torch

    gradients = [store.bucket_gradient(bucket.id) for bucket in transfer.buckets]
    # Packing also makes the source disjoint from the persistent destination.
    communicator.shard_collective(ctx, call, gradients[transfer.ranks.index(store.rank)], torch.cat(gradients))


def gather_weights(
    ctx: TaskContext, transfer: WholeOwnerTransfer, rank: int, communicator: Communicator,
    call: CommunicationCall, prepared: tuple[str, ...],
) -> None:
    """Finish all copies in the task holding the receive buffer's reservation."""
    local = transfer.ranks.index(rank)
    source = ctx.get(prepared[local])
    output = source.new_empty(call.output_shape)
    communicator.shard_collective(ctx, call, output, source)
    # Join asynchronous work on this lane before reading the receive buffer.
    ctx.join_works()
    for index, task in enumerate(prepared):
        if index != local:
            ctx.get(task).copy_(output.narrow(0, index * source.numel(), source.numel()))

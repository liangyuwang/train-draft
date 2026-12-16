"""Equal-size RS/AG over either whole buckets or slices of the packed field."""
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
from ..state.sliced import SlicedPlan
from ..state.store import ParameterStore


@dataclass(frozen=True)
class OwnerTransfer:
    """The i-th contiguous wire segment belongs to ranks[i]."""

    group: str
    ranks: tuple[int, ...]
    buckets: tuple[BucketLayout, ...]
    clone_bytes: int
    recipe_digest: bytes
    sliced: SlicedPlan | None

    @property
    def mode(self) -> str:
        return "sliced" if self.sliced is not None else "whole_owner"

    @property
    def id(self) -> str:
        return f"{self.mode}/{self.group}"

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(key for bucket in self.buckets for key in bucket.keys)

    @property
    def width(self) -> int:
        return self.sliced.width if self.sliced is not None else self.buckets[0].numel

    @property
    def numel(self) -> int:
        return self.width * len(self.ranks)

    @property
    def staging_bytes(self) -> int:
        # Whole owners receive/send directly from a complete bucket. Sliced
        # owners need a contiguous local segment, including any wire padding.
        return (self.numel + (self.width if self.sliced is not None else 0)) * 4

    def calls(self, orders: Mapping[str, int]) -> tuple[CommunicationCall, CommunicationCall]:
        full, local = (self.numel,), (self.width,)
        return (
            CommunicationCall(orders[f"reduce/{self.id}"], self.group, "reduce_scatter", full, "float32",
                              output_shape=local, rank_order=self.ranks, reduction="sum",
                              temporary_bytes=self.clone_bytes, communication_queue=self.group),
            CommunicationCall(orders[f"publish/{self.id}"], self.group, "all_gather_into_tensor", local, "float32",
                              output_shape=full, rank_order=self.ranks, communication_queue=self.group),
        )

    def describe(self, orders: Mapping[str, int]) -> dict[str, Any]:
        rs, ag = self.calls(orders)
        offsets = {}
        cursor = 0
        for bucket in self.buckets:
            for region in bucket.regions:
                offsets[region.key] = cursor + region.offset_elements
            cursor += bucket.numel
        description = {
            "group": self.group, "rank_order": self.ranks,
            "bucket_ids": tuple(bucket.id for bucket in self.buckets),
            "elements_per_owner": self.width,
            "wire_offsets": offsets,
            "reduce_order": rs.order, "publish_order": ag.order,
            "reduce_temporary_bytes": self.staging_bytes + self.clone_bytes,
            "publish_temporary_bytes": self.staging_bytes,
        }
        if self.sliced is not None:
            description.update(
                valid_elements_per_owner=tuple(self.sliced.valid_numel(rank) for rank in self.ranks),
                padding_elements=self.numel - self.sliced.numel,
            )
        return description


def _whole_buckets(group: str, plan: BucketLayoutPlan, ranks: tuple[int, ...]) -> tuple[BucketLayout, ...]:
    """Select one direct AdamW bucket per group member, independent of its key count."""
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
    if set(owners) != set(ranks) or len({b.numel for b in owners.values()}) != 1:
        raise ValueError(f"Whole-owner group {group!r} requires one equal-size bucket per rank")
    return tuple(owners[rank] for rank in ranks)


def plan_owner_transfer(
    group: str, plan: BucketLayoutPlan, store: ParameterStore, communicator: Communicator,
) -> OwnerTransfer:
    replica = next((spec for spec in plan.groups if spec.name == group), None)
    if replica is None or replica.size < 2 or plan.optimizer_plan is not None:
        raise ValueError(f"Owner transfer group {group!r} requires replicated direct AdamW parameters")
    sliced = getattr(store, "sliced_plan", None)
    if sliced is None:
        buckets = _whole_buckets(group, plan, replica.ranks)
        width = buckets[0].numel
    else:
        if sliced.group != group or sliced.ranks != replica.ranks or sliced.buckets != plan.buckets:
            raise ValueError("Sliced transfer differs from the storage layout")
        buckets, width = sliced.buckets, sliced.width
    # Only the digest travels in the certificate. The layout already fixes
    # the canonical key order, and runtime scalars use the step agreement.
    recipes = hashlib.sha256()
    for key in plan.parameter_order:
        config = store.entries[key].spec.optimizer
        if not plain_optimizer_settings(config) or config.kind != "adamw":
            raise ValueError(f"Owner transfer group {group!r} requires direct AdamW for {key!r}")
        recipes.update(json.dumps(asdict(config), sort_keys=True, allow_nan=False).encode())
    selections = communicator.implementations.get(group, {})
    if not SHARD_COLLECTIVES.issubset(selections):
        raise ValueError(f"Explicitly select reduce_scatter and all_gather_into_tensor for {group!r}")
    clone = replica.size * width * 4 if selections["reduce_scatter"] == "torch_all_reduce_slice" else 0
    return OwnerTransfer(group, replica.ranks, buckets, clone, recipes.digest(), sliced)


def reduce_gradients(
    ctx: TaskContext, transfer: OwnerTransfer, store: ParameterStore,
    communicator: Communicator, call: CommunicationCall,
) -> None:
    """Keep the reduced values in existing gradient storage through acceptance."""
    import torch

    gradients = [store.bucket_gradient(bucket.id) for bucket in transfer.buckets]
    # Packing also makes the source disjoint from the persistent destination.
    sliced = transfer.sliced
    if sliced is None:
        communicator.shard_collective(ctx, call, gradients[transfer.ranks.index(store.rank)], torch.cat(gradients))
        return
    packed = gradients[0].new_empty(call.shape)
    torch.cat(gradients, out=packed[:sliced.numel])
    packed[sliced.numel:].zero_()
    local = packed.new_empty(call.output_shape)
    communicator.shard_collective(ctx, call, local, packed)
    ctx.join_works()
    for region in sliced.slices(store.rank):
        store.optimizer_gradient(region.key).copy_(local.narrow(0, region.offset, region.numel))


def gather_weights(
    ctx: TaskContext, transfer: OwnerTransfer, rank: int, communicator: Communicator,
    call: CommunicationCall, prepared: tuple[str, ...], local_update: str | None,
) -> None:
    """Finish all copies in the task holding the receive buffer's reservation."""
    local = None
    if local_update is None:
        local = transfer.ranks.index(rank)
        source = ctx.get(prepared[local])
    else:
        master = ctx.get(local_update)
        source = master.new_empty(call.shape)
        source[:master.numel()].copy_(master)
        source[master.numel():].zero_()
    output = source.new_empty(call.output_shape)
    communicator.shard_collective(ctx, call, output, source)
    # Join asynchronous work on this lane before reading the receive buffer.
    ctx.join_works()
    offset = 0
    for index, (task, bucket) in enumerate(zip(prepared, transfer.buckets)):
        if index != local:
            ctx.get(task).copy_(output.narrow(0, offset, bucket.numel))
        offset += bucket.numel

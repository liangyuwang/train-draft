"""Synchronous redistribution when trainers and rollout workers share ranks."""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace

from tierweave.core.weights import validate_weight_conversion
from tierweave.orchestration.weight_handoff import PublishedWeights
from tierweave.resharding import Layout, Shard, Slot, merge_layouts, plan_reshard
from tierweave.runtime.weights import WeightStore


def gather_objects(value, group):
    import torch.distributed as dist

    if group is None:
        return [value]
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def _region(offset, extent):
    return tuple(slice(start, start + size) for start, size in zip(offset, extent))


class Snapshot:
    """Broadcast one authoritative shard at a time and retain only local destinations."""

    def __init__(self, source, control):
        import torch

        self.source, self.control = source, control
        self.layout = merge_layouts(gather_objects(source.layout, control), merge_replicas=True)
        self.dtypes = {tensor.id: tensor.dtype for tensor in self.layout.tensors}
        self._status = torch.zeros((), dtype=torch.int32, device="cpu") if control is not None else None
        self._target_layout = self._copies = None

    def _copies_for(self, target):
        if target is self._target_layout or target == self._target_layout:
            return self._copies
        for tensor in target.tensors:
            validate_weight_conversion(self.dtypes[tensor.id], tensor.dtype)
        logical = Layout(tuple(replace(tensor, dtype=self.dtypes[tensor.id]) for tensor in target.tensors))
        copies = defaultdict(list)
        for copy in plan_reshard(self.layout, logical).copies:
            copies[copy.source_slots[0]].append(copy)
        self._target_layout, self._copies = target, dict(copies)
        return self._copies

    def _phase(self, operation, action, *args):
        """Report local errors before any participant enters the next collective."""
        import torch.distributed as dist

        if self.control is None:
            return action(*args)
        value = error = None
        try:
            value = action(*args)
        except Exception as cause:
            error = f"rank {dist.get_rank()}: {type(cause).__name__}: {cause}"
        self._status.fill_(int(error is not None))
        dist.all_reduce(self._status, op=dist.ReduceOp.MAX, group=self.control)
        if self._status.item():
            # Successful peers may already have allocated candidate tensors.
            value = action = args = None
            failures = filter(None, gather_objects(error, self.control))
            raise RuntimeError(f"Snapshot {operation} failed: " + "; ".join(failures))
        return value

    def copy(self, version, target_layout, allocate):
        import torch
        import torch.distributed as dist

        rank = dist.get_rank()
        readers = ExitStack()

        def prepare():
            copies = self._copies_for(target_layout)
            destinations = {slot: allocate(slot.key, shard.local_shape, tensor.dtype)
                            for tensor in target_layout.tensors for shard in tensor.shards for slot in shard.slots}
            weights = readers.enter_context(self.source.store.export_weights(self.source.store.entries, version))
            return copies, destinations, weights

        def stage(src, shape, dtype):
            if rank != src.participant:
                return torch.empty(shape, dtype=dtype, device="cpu")
            value = weights[src.key].detach().to("cpu").contiguous()
            if tuple(value.shape) != shape or value.dtype != dtype:
                raise ValueError(f"Source {src.key} differs from its declared shape or dtype")
            return value

        def scatter(src, payload):
            for copy in copies.get(src, ()):
                destinations[copy.target_slot][_region(copy.target_offset, copy.extent)].copy_(
                    payload[_region(copy.source_offset, copy.extent)])

        try:
            copies, destinations, weights = self._phase("storage admission", prepare)
            for tensor in self.layout.tensors:
                for shard in tensor.shards:
                    src = shard.slots[0]
                    payload = self._phase("shard staging", stage, src, shard.local_shape, getattr(torch, tensor.dtype))
                    if self.control is not None:
                        dist.broadcast(payload, src.participant, group=self.control)
                    self._phase("shard copy", scatter, src, payload)
                    del payload
            return destinations
        finally:
            # An error traceback can survive a retry. Drop the private generation
            # and temporary shard even while that exception is retained.
            destinations = weights = payload = None
            self._phase("source lease release", readers.close)

    def publish(self, version, target):
        import torch.distributed as dist

        try:
            store = self._phase("store creation", WeightStore, target.device, dist.get_rank())
            self.copy(version, target.layout, lambda key, shape, _: store.allocate_received(target.specs[key], shape, version))
            self._phase("publication", store.finish_received)
            return PublishedWeights(store, version)
        finally:
            store = None

    def save(self, version, path, leader):
        import torch
        import torch.distributed as dist

        rank = dist.get_rank()
        tensors = tuple(replace(tensor, shards=(Shard.full(tensor.global_shape, (Slot(rank, tensor.id[1]),)),))
                        for tensor in self.layout.tensors) if rank == leader else ()
        values = self.copy(version, Layout(tensors), lambda _, shape, dtype: torch.empty(shape, dtype=getattr(torch, dtype)))
        if rank == leader:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({slot.key: tensor for slot, tensor in values.items()}, path)

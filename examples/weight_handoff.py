"""Share and export student weights across example training and inference roles."""
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from traceback import clear_frames

from examples.inference.parallel import replica_factory, replica_target
from examples.outputs import weight_export_path
from examples.placement import local_phase
from tierweave.core.weights import validate_weight_conversion
from tierweave.orchestration import weight_handoff
from tierweave.orchestration.weight_handoff import PublishedWeights
from tierweave.resharding import Layout, Shard, Slot, merge_layouts, plan_reshard
from tierweave.runtime.weights import WeightStore
from tierweave.training.checkpointing.filesystem import atomic_write


def world_rank():
    import torch.distributed as dist

    return dist.get_rank() if dist.is_initialized() else 0


@dataclass
class Replica:
    leader: int
    trainer_leader: int
    control: object
    adapter: object
    link: object

    def command(self, value=None):
        """All trainer ranks and this rollout replica participate."""
        import torch.distributed as dist

        packet = [value]
        dist.broadcast_object_list(packet, src=self.trainer_leader, group=self.control)
        return packet[0]


def bind_replicas(config, device, placement, source):
    import torch.distributed as dist

    rank, local = world_rank(), []
    backend = "nccl" if device.type == "cuda" else "gloo"
    for ranks in placement.replicas:
        adapter = replica_factory(config, placement.inference, ranks, device, placement.inference_dtype)
        if placement.colocated:
            if rank in ranks:
                local.append(Replica(ranks[0], placement.trainers[0], None, adapter, None))
            continue
        bridge = sorted((*placement.trainers, *ranks))
        data = dist.new_group(bridge, backend=backend)
        control = data if device.type == "cpu" else dist.new_group(bridge, backend="gloo")
        # Ranks outside this bridge must also stop before constructing the next one.
        with local_phase("Bind rollout weights", dist.get_world_size()):
            if rank in bridge:
                def endpoint():
                    if source is not None:
                        return source
                    return replica_target(adapter(), config, device=device, target_participant=rank)
                link = weight_handoff.bind(group=data, control_group=control, endpoint=endpoint)
                local.append(Replica(ranks[0], placement.trainers[0], control, adapter, link))
    return local


def gather_objects(value, group):
    import torch.distributed as dist

    if group is None:
        return [value]
    values = [None] * dist.get_world_size(group)
    dist.all_gather_object(values, value, group=group)
    return values


def prepare_weight_export(path, inputs, leader, group):
    """Protect the inputs each rank reads, even with different working directories."""
    import torch.distributed as dist

    world = dist.get_world_size(group) if group is not None else 1
    with local_phase("Resolve weight export inputs", world, control_group=group):
        # A checkpoint selected through a directory link also uses metadata
        # beside that link. Keep its logical parent for the writer's checks.
        files = tuple(source.absolute() if source.is_dir() else source.resolve()
                      for source in inputs if source is not None)
    paths = gather_objects(files, group)
    protected = ()
    with local_phase("Check weight export", world, control_group=group):
        if world_rank() == leader:
            protected = tuple(dict.fromkeys(item for batch in paths for item in batch))
            weight_export_path(path, protected)
    return protected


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

        rank = world_rank()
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
        try:
            store = self._phase("store creation", WeightStore, target.device, world_rank())
            self.copy(version, target.layout, lambda key, shape, _: store.allocate_received(target.specs[key], shape, version))
            self._phase("publication", store.finish_received)
            return PublishedWeights(store, version)
        finally:
            store = None

    def save(self, version, path, leader, *, inputs=()):
        """Gather canonical CPU weights and agree on the leader's atomic export."""
        import torch

        rank = world_rank()

        def prepare():
            if rank != leader:
                return Layout(()), ()
            files = tuple(inputs)
            weight_export_path(path, files)
            layout = Layout(tuple(
                replace(tensor, shards=(Shard.full(tensor.global_shape, (Slot(rank, tensor.id[1]),)),))
                for tensor in self.layout.tensors))
            return layout, files

        def publish():
            if rank == leader:
                # The destination may have changed while assembling the shards.
                target = weight_export_path(path, files)
                atomic_write(target, lambda stream: torch.save(
                    {slot.key: tensor for slot, tensor in values.items()}, stream))

        layout, files = self._phase("export admission", prepare)
        values = self.copy(version, layout, lambda _, shape, dtype: torch.empty(shape, dtype=getattr(torch, dtype)))
        try:
            self._phase("weight export", publish)
        except BaseException as error:
            # A retained writer traceback can otherwise pin the entire CPU model.
            clear_frames(error.__traceback__)
            raise
        finally:
            values = None

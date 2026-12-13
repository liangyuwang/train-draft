"""Rank-local rollout commands and a separate trajectory channel to the trainer."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

from tierweave.core import GroupSpec
from tierweave.inference import weight_target
from tierweave.orchestration import weight_handoff
from tierweave.training import weight_source

from .rollout import Rollout, rollout_adapter, sample_rollout


@dataclass
class Replica:
    leader: int
    control: object
    adapter: object
    link: object

    def command(self, value=None):
        """Only the trainer and this TP replica participate."""
        import torch.distributed as dist

        packet = [value]
        dist.broadcast_object_list(packet, src=0, group=self.control)
        return packet[0]


def bind_replicas(config, device, tp_size, engine):
    import torch.distributed as dist

    # Gloo point-to-point traffic here is independent of weight and TP collectives.
    messages = dist.group.WORLD if device.type == "cpu" else dist.new_group(backend="gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = []
    for leader in range(1, world, tp_size):
        ranks = tuple(range(leader, leader + tp_size))
        bridge = [0, *ranks]
        data = dist.new_group(bridge)
        control = data if device.type == "cpu" else dist.new_group(bridge, backend="gloo")
        tp = GroupSpec(f"rollout-{leader}", "tp", ranks) if tp_size > 1 else None
        handle = dist.new_group(list(ranks)) if tp else None
        if rank in bridge:
            adapter = partial(rollout_adapter, config, group=tp, process_group=handle)
            def endpoint():
                if rank == 0:
                    return weight_source(engine)
                return weight_target(adapter(), device=device, target_participant=rank)
            link = weight_handoff.bind(group=data, control_group=control, endpoint=endpoint)
            local.append(Replica(leader, control, adapter, link))
    return local, messages


def serve_replica(replica, messages, args):
    import torch
    import torch.distributed as dist

    published = None
    while True:
        command = replica.command()
        if command == "stop":
            return
        if command == "refresh":
            # Local requests have finished. Release their store before allocating the next one.
            published = None
            published = replica.link.receive()
            continue
        seed, count = command
        batch = sample_rollout(replica.adapter(), published, seed=seed, num_prompts=count,
                               group_size=args.group_size, prompt_length=args.prompt_length,
                               response_length=args.response_length)
        if batch is not None:
            # The trainer chooses a ready leader before receiving its payload.
            header = torch.tensor([len(batch.prompts), batch.version, batch.rollout_tp_size], dtype=torch.long)
            dist.send(header, dst=0, group=messages, tag=1)
            for tensor in (batch.prompts, batch.responses, batch.old_log_probs, batch.rewards):
                dist.send(tensor.contiguous(), dst=0, group=messages, tag=2)
            del batch


class RolloutPool:
    """Trainer side. Each replica has one credit, returned on receipt of its batch."""

    def __init__(self, replicas, messages, trainer, args):
        self.replicas, self.messages, self.trainer, self.args = replicas, messages, trainer, args
        self.size = len(replicas)
        self.by_leader = {replica.leader: i for i, replica in enumerate(replicas)}
        self.versions = [None] * self.size
        self.pending = {}

    def refresh(self, replica):
        if replica in self.pending:
            raise RuntimeError("Cannot refresh a replica with a rollout in flight")
        peer = self.replicas[replica]
        peer.command("refresh")
        peer.link.publish(version=self.trainer.version)
        self.versions[replica] = self.trainer.version

    def submit(self, replica, *, seed, num_prompts):
        if replica in self.pending or self.versions[replica] is None:
            raise RuntimeError("Sampling requires an idle replica with published weights")
        self.pending[replica] = num_prompts
        self.replicas[replica].command((seed, num_prompts))

    def receive(self, replica=None):
        import torch
        import torch.distributed as dist

        if not self.pending or (replica is not None and replica not in self.pending):
            raise RuntimeError("No matching rollout in flight")
        source = None if replica is None else self.replicas[replica].leader
        header = torch.empty(3, dtype=torch.long)
        leader = dist.recv(header, src=source, group=self.messages, tag=1)
        replica = self.by_leader[leader]
        count = self.pending.pop(replica)
        received_count, version, tp_size = header.tolist()
        if received_count != count or version != self.versions[replica]:
            raise RuntimeError("Trajectory did not match its dispatched prompt count and weight version")
        response_shape = (count, self.args.group_size, self.args.response_length)
        prompts = torch.empty((count, self.args.prompt_length), dtype=torch.long)
        responses = torch.empty(response_shape, dtype=torch.long)
        old_log_probs = torch.empty(response_shape, dtype=torch.float32)
        rewards = torch.empty(response_shape[:2], dtype=torch.float32)
        for tensor in (prompts, responses, old_log_probs, rewards):
            dist.recv(tensor, src=leader, group=self.messages, tag=2)
        return replica, Rollout(version, prompts, responses, old_log_probs, rewards, tp_size)

    def stop(self):
        if self.pending:
            raise RuntimeError("Drain dispatched rollouts before stopping workers")
        for replica in self.replicas:
            replica.command("stop")

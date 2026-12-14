"""Training rank groups, token ownership and parameter geometry for nanoGPT."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from functools import partial

from examples.parallel import ParallelConfig
from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath
from tierweave.core.parameter_sharding import ParameterShard, collect_parameter_sharding


def training_topology(parallel):
    width = parallel.tp * parallel.cp
    stage_size = parallel.dp * width
    if stage_size % parallel.ep or (parallel.ep > 1 and parallel.tp > 1 and not parallel.sequence_parallel):
        raise ValueError("Training EP must partition independent token lanes; with TP use sequence_parallel")
    world = stage_size * parallel.pp
    groups, paths = [], []
    for stage in range(parallel.pp):
        ranks = tuple(r for r in range(world) if r // width % parallel.pp == stage)
        suffix = f"/stage/{stage}" if parallel.pp > 1 else ""
        groups.append(GroupSpec("dp" + suffix, "replica", ranks))
        for first in range(0, stage_size, width):
            mesh = ranks[first:first + width]  # CP rows, contiguous TP lanes within each row.
            mesh_index = mesh[0] // width
            if parallel.tp > 1:
                for offset in range(0, width, parallel.tp):
                    row = mesh[offset:offset + parallel.tp]
                    groups.append(GroupSpec(f"tp/{row[0] // parallel.tp}", "tp", row))
            if parallel.cp > 1:
                for lane in range(parallel.tp):
                    column = mesh[lane::parallel.tp]
                    name = f"cp/{mesh_index}" if parallel.tp == 1 else f"cp/{mesh_index}/{lane}"
                    groups.append(GroupSpec(name, "cp", column))
            if parallel.tp > 1 and parallel.cp > 1:
                groups.append(GroupSpec(f"tp-cp/{mesh_index}", "tp_cp", mesh))
        if parallel.tp > 1:
            groups.extend(GroupSpec(f"tp-copy/{i}{suffix}", "replica", ranks[i::parallel.tp])
                          for i in range(parallel.tp))
        if parallel.ep > 1:
            groups.extend(GroupSpec(f"ep/{i // parallel.ep}{suffix}", "ep", ranks[i:i + parallel.ep])
                          for i in range(0, stage_size, parallel.ep))
            groups.extend(GroupSpec(f"expert-copy/{i}{suffix}", "replica", ranks[i::parallel.ep])
                          for i in range(parallel.ep))
    if parallel.pp > 1:
        for copy in range(parallel.dp):
            for lane in range(width):
                ranks = tuple((copy * parallel.pp + stage) * width + lane for stage in range(parallel.pp))
                group = GroupSpec(f"pp/{copy}/{lane}", "pipeline", ranks)
                groups.append(group)
                paths.append(PipelinePath(ranks, group.name))
    return ParallelTopology(GroupRegistry(world, tuple(groups)), tuple(paths))


def resolve_parallel(config, world_size):
    layout = config.parallel or ParallelConfig(dp=world_size)
    if layout.dp * layout.tp * layout.cp * layout.pp != world_size:
        raise ValueError("training world size must equal dp * tp * cp * pp")
    return layout


def optimizer_partitions(replica_groups, shard_size):
    if shard_size is None:
        return None
    partitions = {}
    for group in replica_groups:
        if group.size <= shard_size:
            continue
        if group.size % shard_size:
            raise ValueError(f"optimizer_shard_size must divide replica group {group.name}")
        partitions[group.name] = tuple(GroupSpec(f"optim/{group.name}/{i}", "optimizer_shard",
                group.ranks[i:i + shard_size]) for i in range(0, group.size, shard_size))
    return partitions


def cpu_gradient_topology(descriptions, world_size):
    if any(item.gradient_residency == "cpu" for item in descriptions):
        from tierweave.core.topology import MemoryDomain, ResourceTopology
        return ResourceTopology({}, tuple(MemoryDomain(f"rank/{r}", (r,)) for r in range(world_size)))
    return None


@contextmanager
def plan_communicator(plan, communicator):
    if communicator is None:
        yield None
        return
    base = communicator.groups.parallel
    extras = {group.name: group for group in plan.optimizer_groups if group.name not in communicator.groups.specs}
    if not extras:
        yield communicator
        return
    from tierweave.runtime import ProcessGroups, Communicator
    topology = replace(base, registry=GroupRegistry(base.world_size, (*base.groups(), *extras.values())))
    groups = ProcessGroups.create(topology, backend=communicator.groups.backend,
                                  parent_group=communicator.groups.parent_group)
    try:
        yield Communicator(groups)
    finally:
        groups.close()


class CanonicalGradientBlock:
    """Count TP-replicated gradients once for each independent context interval."""

    def __init__(self, block, duplicate_keys):
        self.block, self.duplicate_keys = block, duplicate_keys

    def __getattr__(self, name):
        return getattr(self.block, name)

    def backward(self, record, grad_output, lease, store, **kwargs):
        duplicates = self.duplicate_keys

        class Sink:
            parameter_version = store.parameter_version

            def accumulate(self, key, gradient):
                store.accumulate(key, None if key in duplicates else gradient)

        return self.block.backward(record, grad_output, lease, Sink(), **kwargs)


def build_local_model(model_config, config, parallel, rank, communicator, sequence_length):
    """Initialize distributed components from the canonical seeded dense weights."""
    import torch
    from examples.model.nanogpt import build_model
    from tierweave.modeling.gpt.components import (
        build_context_parallel_attention, build_expert_parallel_moe, build_tensor_parallel_attention,
        build_tensor_context_parallel_attention, tensor_parallel_gelu_mlp,
    )

    width = parallel.tp * parallel.cp
    sequence_degree, sequence_index = sequence_partition(parallel, rank)
    if sequence_length % sequence_degree:
        raise ValueError("The sequence length must be divisible by the training sequence degree")
    if parallel.ep > 1 and (not model_config.num_experts or model_config.num_experts % parallel.ep):
        raise ValueError("Training EP requires num_experts divisible by ep and greater than zero")
    if (width > 1 or parallel.ep > 1) and model_config.dropout:
        raise ValueError("Model-parallel training requires dropout=0")
    if width > 1 and config.attention != "sdpa":
        raise ValueError("Native training TP/CP requires sdpa attention")

    torch.manual_seed(config.seed)
    model = build_model(model_config, attention=config.attention)
    options = {}

    def local_group(kind):
        spec = communicator.groups.parallel.group_for_rank(kind, rank)
        return communicator.groups.resolve(spec.name)

    if parallel.tp > 1:
        tp, tp_handle = local_group("tp")
        if parallel.cp > 1:
            cp, cp_handle = local_group("cp")
            mesh, mesh_handle = local_group("tp_cp")
            options["attention"] = partial(build_tensor_context_parallel_attention,
                group=mesh, process_group=mesh_handle, tp_group=tp, tp_process_group=tp_handle,
                cp_group=cp, cp_process_group=cp_handle, sequence_parallel=parallel.sequence_parallel)
        else:
            options["attention"] = partial(build_tensor_parallel_attention, group=tp, process_group=tp_handle,
                                          sequence_parallel=parallel.sequence_parallel)
        if not parallel.sequence_parallel and not model_config.num_experts:
            options["mlp"] = partial(tensor_parallel_gelu_mlp, group=tp, process_group=tp_handle)
    elif parallel.cp > 1:
        cp, cp_handle = local_group("cp")
        options["attention"] = partial(build_context_parallel_attention, group=cp, process_group=cp_handle)
    if parallel.ep > 1:
        group, handle = local_group("ep")
        options["mlp"] = partial(build_expert_parallel_moe, group=group, process_group=handle,
                                 num_experts=model_config.num_experts, top_k=model_config.top_k)
    if options:
        dense = dict(model.named_parameters())
        options.setdefault("attention", config.attention)
        model = build_model(model_config, **options)
        declarations = collect_parameter_sharding(model)
        with torch.no_grad():
            for name, value in model.named_parameters():
                source = dense[name]
                if name in declarations and declarations[name][1].is_sharded:
                    shard = declarations[name][1]
                    source = torch.cat([source.narrow(shard.axis, a, b-a) for a, b in shard.ranges], dim=shard.axis)
                value.copy_(source)
    else:
        declarations = {}
    model.embedding.position_offset = sequence_index * (sequence_length // sequence_degree)
    stage = rank // width % parallel.pp
    suffix = f"/stage/{stage}" if parallel.pp > 1 else ""
    stage_rank = (rank // (width * parallel.pp)) * width + rank % width
    keys, shards, replicas = {}, {}, {}
    for name, value in model.named_parameters():
        region = (replace(declarations[name][1], key=name) if name in declarations
                  else ParameterShard(name, tuple(value.shape)))
        key = f"{name}/tp/{rank % parallel.tp}" if region.is_sharded else name
        keys[id(value)] = key
        shards[key] = region
        replicas[key] = (f"tp-copy/{rank % parallel.tp}{suffix}" if region.is_sharded else
                         f"expert-copy/{stage_rank % parallel.ep}{suffix}" if parallel.ep > 1 and ".experts." in name else "dp" + suffix)
    return model, keys, shards, replicas


def sequence_partition(parallel, rank):
    """Return (number of contiguous token intervals, local interval index)."""
    if parallel.sequence_parallel:
        degree = parallel.cp * parallel.tp
        return degree, rank % degree
    return parallel.cp, rank // parallel.tp % parallel.cp


def completion_rows(total, parallel, rank):
    """TP, CP and all pipeline stages in one DP replica consume the same responses."""
    replica = rank // (parallel.pp * parallel.cp * parallel.tp)
    base, extra = divmod(total, parallel.dp)
    start = replica * base + min(replica, extra)
    return slice(start, start + base + (replica < extra))


def action_slices(prompt_length, response_length, degree, index):
    """Intersect this rank's causal-logit positions with the response action interval."""
    first_action = prompt_length - 1
    width = (first_action + response_length) // degree
    origin = index * width
    local_start = min(width, max(0, first_action - origin))
    count = width - local_start
    action_start = max(0, origin - first_action)
    return slice(local_start, width), slice(action_start, action_start + count)


def local_token_batch(tokens, targets, parallel, rank):
    degree, index = sequence_partition(parallel, rank)
    if degree == 1:
        return tokens, targets
    length = tokens.shape[1]
    if length % degree:
        raise ValueError("Sequence length must divide evenly across sequence ranks")
    local = length // degree
    start = index * local
    return tokens.narrow(1, start, local).contiguous(), targets.narrow(1, start, local).contiguous()

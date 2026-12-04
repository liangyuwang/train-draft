"""Train TP attention with sequence parallelism and complete EP experts.

CPU example: torchrun --standalone --nproc-per-node=2 -m
examples.train_tensor_parallel --device cpu

The input is an equal contiguous sequence shard of hidden states. Only attention
matrices use TP; MoE dispatches tokens to complete experts through existing EP.
This example uses one TP/EP group, without a separate DP dimension. Select
--optimizer muon to use complete-matrix host tasks for the TP attention weights.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from functools import partial
import hashlib
import os
from typing import Any

from tierweave.modeling.gpt import GPTConfig


def local_parameter(value: Any, shard: Any) -> Any:
    """Select a declared local shard from a complete reference tensor."""
    if shard.axis is None:
        return value
    import torch

    return torch.cat(tuple(value.narrow(shard.axis, start, stop - start)
                           for start, stop in shard.ranges), dim=shard.axis)


def initialize_parameters(model: Any) -> None:
    """Initialize this small example from canonical global names and shapes.

    The temporary complete tensor makes the example reproducible across TP
    degrees. Production checkpoints should load their declared local regions.
    """
    import torch
    from tierweave.core.parameter_sharding import collect_parameter_sharding

    sharding = collect_parameter_sharding(model)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            shard = sharding[name][1] if name in sharding else None
            shape = tuple(parameter.shape) if shard is None else shard.global_shape
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % (2**63)
            generator = torch.Generator().manual_seed(seed)
            value = torch.randn(shape, generator=generator) * 0.15
            parameter.copy_(value if shard is None else local_parameter(value, shard))


def build_parallel_model(
    config: GPTConfig, group: Any, process_group: Any, *, num_experts: int, input_spec: Any = None,
) -> Any:
    from torch import nn
    from tierweave.modeling.gpt import build_gpt, use_components
    from tierweave.modeling.gpt.components import (
        build_expert_parallel_moe, build_tensor_parallel_attention,
    )

    class ParallelChain(nn.Sequential):
        def execution_blocks(self):
            # Separate boundaries also permit independent TP/EP groups in
            # caller-defined models. This example uses the same participant set.
            return tuple(self.named_children())

    @use_components(
        attention=partial(build_tensor_parallel_attention, group=group, process_group=process_group,
                          input_spec=input_spec),
        mlp=partial(build_expert_parallel_moe, group=group, process_group=process_group,
                    num_experts=num_experts, top_k=2),
    )
    def compose(builder):
        return ParallelChain(OrderedDict((
            ("attention", builder.component("attention")), ("moe", builder.component("mlp")),
        )))

    model = build_gpt(config, model_factory=compose)
    initialize_parameters(model)
    return model


@contextmanager
def training_session(
    config: GPTConfig, *, device: str = "cpu", num_experts: int = 4,
    activation_policy: str = "recompute", residency: str = "streamed", dtype: str = "float32",
    optimizer: str = "adamw",
):
    """Bind TP shards and genuine replicas to distinct optimizer ownership."""
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, SchedulingPolicy, TensorSpec
    from tierweave.core.parameter_sharding import collect_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import (
        OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, PipelineConfig, TrainingEngine,
    )
    from tierweave.training.adapters import (
        collect_optimizer_parameter_shards, gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
    )
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    rank, world = dist.get_rank(), dist.get_world_size()
    topology = ParallelTopology(GroupRegistry(world, tuple(
        GroupSpec(f"owner/{owner}", "replica", (owner,)) for owner in range(world)
    )))
    control = dist.new_group(backend="gloo")
    groups = store = None
    try:
        groups = ProcessGroups.create(topology, backend="gloo" if device == "cpu" else "nccl")
        group, process_group = groups.resolve("world")
        # This example's synthetic input has a fixed [2, 4, H] local shape.
        # Certify it once, before repeated forward/recompute execution.
        model = build_parallel_model(config, group, process_group, num_experts=num_experts,
                                     input_spec=TensorSpec((2, 4, config.hidden_size), dtype))
        model.to(dtype=getattr(torch, dtype))
        sharding = collect_parameter_sharding(model)
        parameter_names, replica_groups = {}, {}
        for name, parameter in model.named_parameters():
            replica, key = "world", name
            if name in sharding and sharding[name][1].axis is not None:
                contract, _ = sharding[name]
                key = f"{name}/tp/{contract.rank}"
                replica = f"owner/{group.ranks[contract.rank]}"
            elif name.startswith("moe.experts."):
                owner = int(name.split(".")[2]) // (num_experts // world)
                replica = f"owner/{owner}"
            parameter_names[name], replica_groups[key] = key, replica

        calls = gpt_invocations(model, activation_policy=activation_policy,
                                invocation_factory=make_parallel_invocation_factory(),
                                parameter_names=parameter_names)
        initial = {parameter_names[name]: value.detach() for name, value in model.named_parameters()}
        policy = Residency(residency)
        if optimizer not in {"adamw", "muon"}:
            raise ValueError("optimizer must be adamw or muon")
        specs = {key: ParameterSpec(key, residency=policy, dtype=dtype,
                    optimizer=OptimizerConfig(kind=optimizer if value.ndim >= 2 else "adamw", lr=0.003, weight_decay=0.02))
                 for key, value in initial.items()}
        optimizer_shards = collect_optimizer_parameter_shards(model, parameter_names)
        task_configs = {binding.logical_key: specs[binding.store_key].optimizer for binding in optimizer_shards
                        if optimizer == "muon" and len(binding.shard.global_shape) >= 2}
        ready = {key: len(calls) - index - 1
                 for index, call in enumerate(calls) for key in call.block.parameter_keys}
        descriptions = [ParameterLayoutSpec(
            key, tuple(value.shape), 0, replica_groups[key], dtype=dtype, residency=policy.value,
            state_names=get_optimizer(specs[key].optimizer).plan(tuple(value.shape), specs[key].optimizer).state_names,
            ready_order=ready[key],
        ) for key, value in initial.items()]
        packets = [None] * world
        local_plans = tuple(call.plan for call in calls)
        signatures = tuple(plan.signature for plan in local_plans)
        dist.all_gather_object(packets, (descriptions, signatures, optimizer_shards, task_configs), group=control)
        # Parameter keys intentionally differ for TP shards and EP experts.
        # The whole-phase communication sites are identical across this group.
        if any(packet[1] != signatures for packet in packets):
            raise ValueError("TP/EP module communication plans differ between participants")
        global_parameters = {}
        global_shards, global_configs = [], {}
        for parameters, _, bindings, configurations in packets:
            global_shards.extend(bindings)
            for name, configuration in configurations.items():
                if global_configs.setdefault(name, configuration) != configuration:
                    raise ValueError(f"Inconsistent optimizer configuration for {name}")
            for item in parameters:
                if item.key in global_parameters and global_parameters[item.key] != item:
                    raise ValueError(f"Inconsistent replica metadata for {item.key}")
                global_parameters[item.key] = item
        plan = plan_bucket_layout(tuple(global_parameters[key] for key in sorted(global_parameters)),
            topology.groups(), rank_stages=dict.fromkeys(range(world), 0), bucket_target_bytes=64 << 10,
            optimizer_parameter_shards=tuple(global_shards), optimizer_configs=global_configs)
        communicator = Communicator(groups)
        store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=rank,
                                         max_pinned_bytes=8 << 20, communicator=communicator)
        model.to("meta")
        del initial
        with TorchBackend(device, fused_implementations=parallel_fused_implementations()) as backend:
            engine = TrainingEngine(store, calls, Executor(backend, max_in_flight=64),
                communicator=communicator, pipeline=PipelineConfig((), plan.placements),
                block_plans=dict.fromkeys(range(world), local_plans),
                scheduling=SchedulingPolicy({}, max_in_flight=64))
            yield engine, control, parameter_names, sharding
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group(control)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--activation-policy", choices=("recompute", "retain"), default="recompute")
    parser.add_argument("--residency", choices=("resident", "streamed"), default="streamed")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    import torch
    import torch.distributed as dist
    from tierweave.runtime import prepare_nccl_environment
    from tierweave.training import Microbatch
    from examples.train_parallel_modules import loss_sum, synthetic_batch

    device = "cpu" if args.device == "cpu" else f"cuda:{int(os.environ['LOCAL_RANK'])}"
    if args.device == "cuda":
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    dist.init_process_group("gloo" if args.device == "cpu" else "nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        config = GPTConfig(vocab_size=17, hidden_size=4 * world, num_heads=world,
                           num_layers=1, bias=False)
        with training_session(config, device=device, num_experts=2 * world,
                              activation_policy=args.activation_policy, residency=args.residency,
                              dtype=args.dtype, optimizer=args.optimizer) as (engine, control, _, _):
            for step in range(args.steps):
                hidden, target = synthetic_batch(config, world, step)
                shard = slice(rank * 4, (rank + 1) * 4)
                batch = Microbatch(hidden[:, shard].to(dtype=getattr(torch, args.dtype)).contiguous(),
                                   target[:, shard].contiguous())
                result = engine.train_step([batch], loss_sum, control_group=control,
                                           loss_scale=1 / target.numel())
                print(f"rank={rank} version={result.version} local_loss={result.local_loss:.6f}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

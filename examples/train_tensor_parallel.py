"""Train TP attention with sequence parallelism and complete EP experts.

CPU example: torchrun --standalone --nproc-per-node=2 -m
examples.train_tensor_parallel --device cpu

The input is an equal contiguous sequence shard of hidden states. Only attention
matrices use TP; MoE dispatches tokens to complete experts through existing EP.
This example uses one TP/EP group, without a separate DP dimension. Select
--optimizer muon to update each attention head independently by default, with
complete head units computed on their local owner and no optimizer TP assembly
exchange. Add --muon-unit whole to use complete-matrix host tasks instead.
Select --tp-backend torch to use PyTorch's official DTensor TP/SP implementation.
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
    tp_backend: str = "native",
) -> Any:
    from torch import nn
    from tierweave.modeling.gpt import build_gpt, use_components
    from tierweave.modeling.gpt.components import (
        build_expert_parallel_moe, build_tensor_parallel_attention,
    )
    if tp_backend == "native":
        attention_factory = build_tensor_parallel_attention
    elif tp_backend == "torch":
        from tierweave.modeling.gpt.components import build_torch_tensor_parallel_attention

        attention_factory = build_torch_tensor_parallel_attention
    else:
        raise ValueError("tp_backend must be native or torch")

    class ParallelChain(nn.Sequential):
        def execution_blocks(self):
            # Separate boundaries also permit independent TP/EP groups in
            # caller-defined models. This example uses the same participant set.
            return tuple(self.named_children())

    @use_components(
        attention=partial(attention_factory, group=group, process_group=process_group,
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
    optimizer: str = "adamw", tp_backend: str = "native", muon_unit: str | None = None,
    input_spec: Any = None,
):
    """Bind TP shards and replicas; Muon defaults to independent attention heads."""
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
    from tierweave.training.optimizers import OptimizerUnitLayout, get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    if optimizer not in {"adamw", "muon"}:
        raise ValueError("optimizer must be adamw or muon")
    if muon_unit is None:
        muon_unit = "head" if optimizer == "muon" else "whole"
    if muon_unit not in {"whole", "head"}:
        raise ValueError("muon_unit must be whole or head")
    if muon_unit == "head" and optimizer != "muon":
        raise ValueError("muon_unit=head requires optimizer=muon")
    rank, world = dist.get_rank(), dist.get_world_size()
    topology = ParallelTopology(GroupRegistry(world, tuple(
        GroupSpec(f"owner/{owner}", "replica", (owner,)) for owner in range(world)
    )))
    control = dist.new_group(backend="gloo")
    groups = store = None
    try:
        groups = ProcessGroups.create(topology, backend="gloo" if device == "cpu" else "nccl")
        group, process_group = groups.resolve("world")
        # Certify the local input once, before forward/recompute execution.
        if input_spec is None:
            input_spec = TensorSpec((2, 4, config.hidden_size), dtype)
        model = build_parallel_model(config, group, process_group, num_experts=num_experts,
                                     input_spec=input_spec,
                                     tp_backend=tp_backend)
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
        specs = {key: ParameterSpec(key, residency=policy, dtype=dtype,
                    optimizer=OptimizerConfig(kind=optimizer if value.ndim >= 2 else "adamw", lr=0.003, weight_decay=0.02))
                 for key, value in initial.items()}
        optimizer_shards = collect_optimizer_parameter_shards(
            model, parameter_names, include_complete=muon_unit == "head")
        task_configs = {binding.logical_key: specs[binding.store_key].optimizer for binding in optimizer_shards
                        if optimizer == "muon" and len(binding.shard.global_shape) >= 2}
        # The unit is a mathematical choice, independent of the TP degree.
        # Q, K and V are stored as separate contiguous head ranges; each output
        # projection unit consumes the columns belonging to one head.
        head_dim = config.hidden_size // config.num_heads
        unit_layouts = ({name: OptimizerUnitLayout(axis, head_dim) for name, axis in (
            ("attention.qkv.weight", 0), ("attention.projection.weight", 1),
        ) if name in task_configs} if muon_unit == "head" else {})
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
        dist.all_gather_object(packets, (descriptions, signatures, optimizer_shards, task_configs, unit_layouts),
                               group=control)
        # Parameter keys intentionally differ for TP shards and EP experts.
        # The whole-phase communication sites are identical across this group.
        if any(packet[1] != signatures for packet in packets):
            raise ValueError("TP/EP module communication plans differ between participants")
        global_parameters = {}
        global_shards, global_configs, global_unit_layouts = [], {}, {}
        for parameters, _, bindings, configurations, layouts in packets:
            global_shards.extend(bindings)
            for name, configuration in configurations.items():
                if global_configs.setdefault(name, configuration) != configuration:
                    raise ValueError(f"Inconsistent optimizer configuration for {name}")
            for name, layout in layouts.items():
                if global_unit_layouts.setdefault(name, layout) != layout:
                    raise ValueError(f"Inconsistent optimizer unit layout for {name}")
            for item in parameters:
                if item.key in global_parameters and global_parameters[item.key] != item:
                    raise ValueError(f"Inconsistent replica metadata for {item.key}")
                global_parameters[item.key] = item
        plan = plan_bucket_layout(tuple(global_parameters[key] for key in sorted(global_parameters)),
            topology.groups(), rank_stages=dict.fromkeys(range(world), 0), bucket_target_bytes=64 << 10,
            optimizer_parameter_shards=tuple(global_shards), optimizer_configs=global_configs,
            optimizer_unit_layouts=global_unit_layouts)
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
    parser.add_argument("--muon-unit", choices=("whole", "head"), default=None,
                        help="Muon attention update unit (default: head when using Muon)")
    parser.add_argument("--tp-backend", choices=("native", "torch"), default="native")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.muon_unit == "head" and args.optimizer != "muon":
        parser.error("--muon-unit head requires --optimizer muon")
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
                              dtype=args.dtype, optimizer=args.optimizer,
                              tp_backend=args.tp_backend, muon_unit=args.muon_unit) as (engine, control, _, _):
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

"""Train module-owned EP/CP through TierWeave's existing training engine.

CPU example: torchrun --standalone --nproc-per-node=2 -m
examples.train_parallel_modules --device cpu --strategy both
Inputs are already-sharded hidden states; no tokenizer, inference or TP is used.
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


def initialize_parameters(model: Any) -> None:
    """Initialize by complete global parameter name, including global expert ID."""
    import torch

    with torch.no_grad():
        for name, parameter in model.named_parameters():
            seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little") % (2**63)
            generator = torch.Generator().manual_seed(seed)
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.15)


def build_parallel_model(
    config: GPTConfig, group: Any, process_group: Any, *, strategy: str, num_experts: int,
    attention: str = "context_parallel",
) -> Any:
    from torch import nn
    from tierweave.modeling.gpt import build_gpt, use_components
    from tierweave.modeling.gpt.components import (
        build_context_parallel_attention, build_expert_parallel_moe, build_transformer_engine_attention,
    )

    if strategy not in {"cp", "ep", "both"}:
        raise ValueError("strategy must be cp, ep or both")
    if attention not in {"context_parallel", "te_context_parallel"}:
        raise ValueError("Unknown parallel attention implementation")
    attention_factory = (build_context_parallel_attention if attention == "context_parallel"
                         else build_transformer_engine_attention)

    class ParallelChain(nn.Sequential):
        def execution_blocks(self):
            return tuple(self.named_children())

    @use_components(
        attention=partial(attention_factory, group=group, process_group=process_group),
        mlp=partial(build_expert_parallel_moe, group=group, process_group=process_group,
                    num_experts=num_experts, top_k=2),
    )
    def compose(builder):
        # The example selects a hidden-state chain; composition belongs to the
        # model, while each component owns its math and communication declaration.
        modules = OrderedDict()
        if strategy in {"cp", "both"}:
            modules["attention"] = builder.component("attention")
        if strategy in {"ep", "both"}:
            modules["moe"] = builder.component("mlp")
        return ParallelChain(modules)

    model = build_gpt(config, model_factory=compose)
    initialize_parameters(model)
    return model


@contextmanager
def training_session(
    config: GPTConfig, *, device: str = "cpu", strategy: str = "both", num_experts: int = 4,
    activation_policy: str = "recompute", residency: str = "streamed",
    attention: str = "context_parallel", dtype: str = "float32",
):
    """Caller initializes distributed state; this session owns its subgroups/store."""
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, SchedulingPolicy
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import (
        OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, PipelineConfig, TrainingEngine,
    )
    from tierweave.training.adapters import (
        gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
        make_transformer_engine_invocation_factory, transformer_engine_fused_implementations,
    )
    from tierweave.training.planning import plan_bucket_layout

    rank, world = dist.get_rank(), dist.get_world_size()
    topology = ParallelTopology(GroupRegistry(world, tuple(
        GroupSpec(f"expert-owner/{owner}", "replica", (owner,)) for owner in range(world)
    )))
    control = dist.new_group(backend="gloo")
    groups = store = None
    try:
        groups = ProcessGroups.create(topology, backend="gloo" if device == "cpu" else "nccl")
        group, process_group = groups.resolve("world")
        model = build_parallel_model(config, group, process_group, strategy=strategy, num_experts=num_experts,
                                     attention=attention).to(dtype=getattr(torch, dtype))
        te = attention == "te_context_parallel"
        invocation_factory = (make_transformer_engine_invocation_factory if te
                              else make_parallel_invocation_factory)
        implementations = transformer_engine_fused_implementations if te else parallel_fused_implementations
        calls = gpt_invocations(model, activation_policy=activation_policy,
                                invocation_factory=invocation_factory())
        initial = {name: value.detach() for name, value in model.named_parameters()}
        policy = Residency(residency)
        optimizer = OptimizerConfig(kind="adamw", lr=0.003, weight_decay=0.02)
        specs = {name: ParameterSpec(name, residency=policy, optimizer=optimizer, dtype=dtype)
                 for name in initial}
        ready = {key: len(calls) - index - 1
                 for index, call in enumerate(calls) for key in call.block.parameter_keys}
        descriptions = []
        for name, value in initial.items():
            # Expert matrices are complete units, present only on their owner
            # lane. Router and CP attention parameters are world replicas.
            replica = "world"
            if name.startswith("moe.experts."):
                owner = int(name.split(".")[2]) // (num_experts // world)
                replica = f"expert-owner/{owner}"
            descriptions.append(ParameterLayoutSpec(
                name, tuple(value.shape), 0, replica, dtype=dtype, residency=policy.value,
                state_names=("first_moment", "second_moment"), ready_order=ready[name],
            ))
        packets = [None] * world
        local_plans = tuple(call.plan for call in calls)
        signatures = tuple(plan.signature for plan in local_plans)
        # BlockCommunication owns immutable mapping views; exchange its plain
        # signatures and verify this example's identical module plan instead.
        dist.all_gather_object(packets, (descriptions, signatures), group=control)
        if any(packet[1] != signatures for packet in packets):
            raise ValueError("Parallel module execution plans differ between participants")
        global_parameters = {}
        for parameters, _ in packets:
            for item in parameters:
                if item.key in global_parameters and global_parameters[item.key] != item:
                    raise ValueError(f"Inconsistent replica metadata for {item.key}")
                global_parameters[item.key] = item
        plan = plan_bucket_layout(tuple(global_parameters[key] for key in sorted(global_parameters)),
            topology.groups(), rank_stages=dict.fromkeys(range(world), 0), bucket_target_bytes=64 << 10)
        communicator = Communicator(groups)
        store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=rank,
                                         max_pinned_bytes=8 << 20, communicator=communicator)
        model.to("meta")
        del initial
        scheduling = SchedulingPolicy({}, max_in_flight=64)
        with TorchBackend(device, fused_implementations=implementations()) as backend:
            engine = TrainingEngine(store, calls, Executor(backend, max_in_flight=64),
                communicator=communicator, pipeline=PipelineConfig((), plan.placements),
                block_plans=dict.fromkeys(range(world), local_plans), scheduling=scheduling)
            yield engine, control
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group(control)


def synthetic_batch(config: GPTConfig, world: int, step: int) -> tuple[Any, Any]:
    import torch

    generator = torch.Generator().manual_seed(8000 + step)
    shape = (2, 4 * world, config.hidden_size)
    return torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)


def loss_sum(output: Any, target: Any) -> Any:
    return (output.float() - target.float()).square().sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--strategy", choices=("cp", "ep", "both"), default="both")
    parser.add_argument("--attention", choices=("context_parallel", "te_context_parallel"), default="context_parallel")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--activation-policy", choices=("recompute", "retain"), default="recompute")
    parser.add_argument("--residency", choices=("resident", "streamed"), default="streamed")
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    if args.attention == "te_context_parallel" and (
            args.device != "cuda" or args.dtype == "float32" or args.strategy == "ep"):
        parser.error("TE CP requires --device cuda, --dtype bfloat16/float16 and --strategy cp/both")
    import torch
    import torch.distributed as dist
    from tierweave.runtime import prepare_nccl_environment
    from tierweave.training import Microbatch

    device = "cpu" if args.device == "cpu" else f"cuda:{int(os.environ['LOCAL_RANK'])}"
    if args.device == "cuda":
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    dist.init_process_group("gloo" if args.device == "cpu" else "nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        te = args.attention == "te_context_parallel"
        config = GPTConfig(vocab_size=17, hidden_size=128 if te else 8, num_heads=2, num_layers=1, bias=False)
        with training_session(config, device=device, strategy=args.strategy, num_experts=2 * world,
                              activation_policy=args.activation_policy, residency=args.residency,
                              attention=args.attention, dtype=args.dtype) as (engine, control):
            for step in range(args.steps):
                hidden, target = synthetic_batch(config, world, step)
                # Sequence ownership is decided by the caller, never Attention.
                if te:
                    # TE consumes chunks r and 2P-1-r from the 2P global chunks.
                    indices = torch.cat((torch.arange(rank * 2, (rank + 1) * 2),
                        torch.arange((2 * world - 1 - rank) * 2, (2 * world - rank) * 2)))
                    local_hidden, local_target = hidden[:, indices], target[:, indices]
                else:
                    shard = slice(rank * 4, (rank + 1) * 4)
                    local_hidden, local_target = hidden[:, shard], target[:, shard]
                batch = Microbatch(local_hidden.to(dtype=getattr(torch, args.dtype)).contiguous(),
                                   local_target.contiguous())
                result = engine.train_step([batch], loss_sum, control_group=control,
                                           loss_scale=1 / target.numel())
                print(f"rank={rank} version={result.version} local_loss={result.local_loss:.6f}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

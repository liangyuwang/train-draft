"""Compose pipeline parallelism, dense DP and CPU offload in TrainingEngine.

Run only in an existing PyTorch environment; no model or data download is used.
For four local CPU/Gloo workers with PP=2 and DP=2:
  torchrun --standalone --nproc-per-node=4 -m examples.train_pipeline_offload \
    --device cpu --gpus-per-node 4 --pp 2 --residency resident,streamed --verify
For two virtual chunks per rank, add --virtual-chunks 2; widths and policies
then describe pp * virtual-chunks logical stages in model order.
PP rank mapping is independent of physical hosts. Single-host four-GPU VPP:
  torchrun --standalone --nproc-per-node=4 -m examples.train_pipeline_offload \
    --device cuda --gpus-per-node 4 --pp 4 --virtual-chunks 2 --verify
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Any


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpus-per-node", type=int, required=True,
                        help="Processes per physical host; records host topology independently of PP")
    parser.add_argument("--pp", type=int, default=2, help="Physical pipeline ranks; must divide WORLD_SIZE")
    parser.add_argument("--virtual-chunks", type=int, default=1,
                        help="Equal model chunks per rank; VPP requires microbatches divisible by pp")
    parser.add_argument("--residency", default="mixed",
                        help="resident, streamed, mixed, or a comma-separated policy for each logical stage")
    parser.add_argument("--blocks-per-stage", type=int, default=2)
    parser.add_argument("--activation-policy", default="recompute",
                        help="recompute, retain, or one comma-separated entry per block in stage-major order")
    parser.add_argument("--widths", help="Comma-separated input width followed by each stage output width")
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw",
                        help="Muon applies to complete matrices; vectors still use AdamW")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0,
                        help="Global owner-only clipping bound; zero disables clipping")
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--optimizer-window", type=int, default=2)
    parser.add_argument("--bucket-kib", type=int, default=0,
                        help="Target FP32 gradient bucket KiB; zero sizes this tiny model automatically")
    parser.add_argument("--pinned-mib", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--verify", action="store_true",
                        help="Compare the first step with CPU serial AdamW (requires float32 + adamw)")
    args = parser.parse_args()
    counts = (args.gpus_per_node, args.pp, args.virtual_chunks, args.global_batch_size, args.microbatches,
              args.steps, args.prefetch_depth, args.optimizer_window, args.pinned_mib)
    if min(counts) < 1 or args.blocks_per_stage < 2 or args.bucket_kib < 0:
        parser.error("Counts must be positive, with at least two blocks per stage")
    if args.virtual_chunks > 1 and args.microbatches % args.pp:
        parser.error("VPP requires microbatches divisible by the physical PP degree")
    args.stages = args.pp * args.virtual_chunks
    if args.seed < 0 or args.seed >= 2**32:
        parser.error("Seed must be in [0, 2**32)")
    if any(not math.isfinite(value) or value < 0
           for value in (args.lr, args.weight_decay, args.max_grad_norm)):
        parser.error("Learning rate, weight decay and gradient norm must be finite and nonnegative")
    policies = tuple(value.strip() for value in args.residency.split(","))
    if len(policies) == 1:
        policies *= args.stages
    if len(policies) != args.stages or any(value not in {"resident", "streamed", "mixed"} for value in policies):
        parser.error("Residency must be one valid policy or exactly one valid policy per logical stage")
    args.stage_policies = policies
    activation_policies = tuple(value.strip() for value in args.activation_policy.split(","))
    if len(activation_policies) == 1:
        activation_policies *= args.stages * args.blocks_per_stage
    if (len(activation_policies) != args.stages * args.blocks_per_stage
            or any(value not in {"recompute", "retain"} for value in activation_policies)):
        parser.error("Activation policy must be one policy or pp * virtual-chunks * blocks-per-stage entries")
    args.activation_policies = activation_policies
    try:
        widths = tuple(int(value) for value in args.widths.split(",")) if args.widths else tuple(
            16 + 4 * stage for stage in range(args.stages + 1)
        )
    except ValueError:
        parser.error("Widths must be comma-separated positive integers")
    if len(widths) != args.stages + 1 or min(widths) < 1:
        parser.error("Widths must contain pp * virtual-chunks + 1 positive integers")
    args.widths = widths
    if args.verify and (args.dtype != "float32" or args.optimizer != "adamw"):
        parser.error("--verify requires --dtype float32 --optimizer adamw")
    return args


def _key(stage: int, block: int, name: str) -> str:
    return f"stage{stage}.block{block}.{name}"


def _parallel_mesh(args: argparse.Namespace, world: int) -> Any:
    from tierweave.core import ParallelMesh, ResourceTopology

    if world % args.gpus_per_node:
        raise ValueError("WORLD_SIZE must be divisible by --gpus-per-node")
    if world % args.pp:
        raise ValueError("WORLD_SIZE must be divisible by --pp")
    return ParallelMesh.from_logical_shape(
        expert_dp_degree=world // args.pp, pp_degree=args.pp, ep_degree=1,
        topology=ResourceTopology.from_hosts({rank: rank // args.gpus_per_node for rank in range(world)}),
    )


def _dimensions(args: argparse.Namespace, stage: int, block: int) -> tuple[int, int]:
    return args.widths[stage if block == 0 else stage + 1], args.widths[stage + 1]


def _make_block(torch: Any, args: argparse.Namespace, stage: int, block: int) -> Any:
    # Independent per-block seeds reproduce every stage on its DP replicas and
    # in the serial reference without constructing remote-stage weights locally.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(args.seed + stage * args.blocks_per_stage + block)
        in_width, out_width = _dimensions(args, stage, block)
        return torch.nn.Sequential(torch.nn.Linear(in_width, out_width), torch.nn.Tanh())


def _registry(args: argparse.Namespace, mesh: Any) -> Any:
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tierweave.training.planning import plan_bucket_layout

    parameters = []
    # Reverse earliest use is the gradient-ready order for this simple chain.
    # It is one globally agreed order, including keys absent from this rank.
    for stage in reversed(range(args.stages)):
        group = mesh.group_for_rank("dense_dp", mesh.rank(0, stage % args.pp, 0))
        for block in reversed(range(args.blocks_per_stage)):
            in_width, out_width = _dimensions(args, stage, block)
            policy = args.stage_policies[stage]
            residency = "streamed" if policy == "streamed" or (policy == "mixed" and block % 2) else "resident"
            for name, shape in (("0.weight", (out_width, in_width)), ("0.bias", (out_width,))):
                states = ("momentum",) if args.optimizer == "muon" and len(shape) >= 2 else (
                    "first_moment", "second_moment")
                parameters.append(ParameterLayoutSpec(
                    _key(stage, block, name), shape, stage, group.name,
                    dtype=args.dtype, residency=residency, state_names=states,
                    ready_order=len(parameters),
                ))
    target = args.bucket_kib * 1024 or max(1, sum(math.prod(item.shape) * 4 for item in parameters) // mesh.world_size)
    return plan_bucket_layout(parameters, mesh.groups(),
                              rank_stages={rank: tuple(range(mesh.coordinates(rank)[1], args.stages, args.pp))
                                           for rank in range(mesh.world_size)},
                              bucket_target_bytes=target, topology=mesh.topology)


def _chunk_registry(args: argparse.Namespace, mesh: Any) -> tuple:
    if args.virtual_chunks == 1:
        return ()
    return tuple(tuple(tuple(f"stage{stage}.block{block}" for block in range(args.blocks_per_stage))
                       for stage in range(mesh.coordinates(rank)[1], args.stages, args.pp))
                 for rank in range(mesh.world_size))


def _local_stage(torch: Any, args: argparse.Namespace, rank: int, stage: int,
                 device: str, layout_plan: Any) -> tuple[Any, tuple[Any, ...]]:
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training import OptimizerConfig
    from tierweave.training import ParameterSpec, ParameterStore
    from tierweave.runtime import Residency

    specs = {}
    initial_values = {}
    calls = []
    for logical_stage in range(stage, args.stages, args.pp):
        for block in range(args.blocks_per_stage):
            module = _make_block(torch, args, logical_stage, block)
            policy = args.stage_policies[logical_stage]
            streamed = policy == "streamed" or (policy == "mixed" and block % 2 == 1)
            residency = Residency.STREAMED if streamed else Residency.RESIDENT
            names = {}
            for name, parameter in module.named_parameters():
                key = _key(logical_stage, block, name)
                names[name] = key
                optimizer = OptimizerConfig(
                    kind="muon" if args.optimizer == "muon" and parameter.ndim >= 2 else "adamw",
                    lr=args.lr, weight_decay=args.weight_decay,
                )
                specs[key] = ParameterSpec(key, residency=residency, optimizer=optimizer, dtype=args.dtype)
                initial_values[key] = parameter.detach()
            module.to("meta")  # ParameterStore owns every numerical weight.
            calls.append(Invocation(f"stage{logical_stage}.block{block}", FunctionalBlock(
                module, names, activation_policy=args.activation_policies[
                    logical_stage * args.blocks_per_stage + block])))
    store = ParameterStore.from_plan(layout_plan, specs, initial_values, device=device, rank=rank,
                                     max_pinned_bytes=args.pinned_mib << 20)
    return store, tuple(calls)


def _data(torch: Any, args: argparse.Namespace, data_rank: int, step: int,
          microbatch: int) -> tuple[Any, Any]:
    # A data replica has the same identity on every stage in its PP lane.
    # Flatten bounded indices so different steps, replicas and microbatches
    # cannot accidentally reuse a seed.
    index = (step * args.dense_replicas + data_rank) * args.microbatches + microbatch
    generator = torch.Generator().manual_seed(args.seed + 100_000 + index)
    inputs = torch.randn(args.batch_size, args.widths[0], generator=generator)
    targets = torch.randn(args.batch_size, args.widths[-1], generator=generator)
    return inputs.to(getattr(torch, args.dtype)), targets


def _loss_sum(output: Any, target: Any) -> Any:
    return (output.float() - target.float()).square().sum()


def _serial_steps(torch: Any, args: argparse.Namespace, steps: int = 1) -> tuple[dict[str, Any], float]:
    """Independent serial reference; repeated steps also validate template rebinding."""
    blocks = []
    parameters = {}
    for stage in range(args.stages):
        for block in range(args.blocks_per_stage):
            module = _make_block(torch, args, stage, block)
            parameters.update({_key(stage, block, name): parameter for name, parameter in module.named_parameters()})
            blocks.append(module)
    model = torch.nn.Sequential(*blocks)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                 betas=(0.9, 0.999), eps=1e-8, foreach=False)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for data_rank in range(args.dense_replicas):
            for microbatch in range(args.microbatches):
                inputs, targets = _data(torch, args, data_rank, step, microbatch)
                loss = _loss_sum(model(inputs), targets) * args.loss_scale
                loss.backward()
                total_loss += loss.detach().item()
        if args.max_grad_norm:
            # Match the compiler's FP32 global norm and epsilon. All unique model
            # parameters occur once here, just as owner-only statistics count them.
            squared_norm = sum(parameter.grad.float().square().sum() for parameter in parameters.values())
            coefficient = (args.max_grad_norm / (squared_norm.sqrt() + 1e-6)).clamp(max=1)
            for parameter in parameters.values():
                parameter.grad.mul_(coefficient)
        optimizer.step()
    return {key: value.detach() for key, value in parameters.items()}, total_loss


def _verify_first_step(torch: Any, dist: Any, args: argparse.Namespace, store: Any,
                       placements: tuple[Any, ...], control: Any, reported_loss: float) -> None:
    owned = {key: entry.master.detach().clone() for key, entry in store.entries.items()
             if entry.master is not None}
    shards = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(owned, shards, dst=0, group=control)
    outcome = [None]
    if shards is not None:
        try:
            merged = {}
            owners = {placement.key: placement.owner_rank for placement in placements}
            for rank, shard in enumerate(shards):
                for key, parameter in shard.items():
                    if key in merged or owners.get(key) != rank:
                        raise AssertionError(f"Unexpected or duplicate optimizer owner for {key}")
                    merged[key] = parameter
            expected, expected_loss = _serial_steps(torch, args)
            if merged.keys() != expected.keys():
                raise AssertionError("Owner masters do not cover the full serial model")
            for key, reference in expected.items():
                torch.testing.assert_close(merged[key], reference, rtol=2e-4, atol=2e-6, msg=key)
            if not math.isclose(reported_loss, expected_loss, rel_tol=2e-5, abs_tol=2e-6):
                raise AssertionError(f"Global loss differs: integrated={reported_loss}, serial={expected_loss}")
        except Exception as error:
            outcome[0] = f"First-step serial comparison failed: {error}"
    # Report failure to every rank before another scheduled training step.
    dist.broadcast_object_list(outcome, src=0, group=control)
    if outcome[0] is not None:
        raise AssertionError(outcome[0])
    if dist.get_rank() == 0:
        print("First-step owner masters and global mean loss match the CPU serial AdamW reference.")


def main() -> None:
    args = _arguments()
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups
    from tierweave.training import EngineConfig, Microbatch, PipelineConfig, TrainingEngine
    from tierweave.runtime import Executor
    from tierweave.core import TensorSpec
    from tierweave.runtime import TorchBackend, prepare_nccl_environment

    local_rank = int(os.environ["LOCAL_RANK"])
    device = f"cuda:{local_rank}" if args.device == "cuda" else "cpu"
    backend_name = "nccl" if args.device == "cuda" else "gloo"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        prepare_nccl_environment()
        if args.verify:
            # Avoid TF32 differences in this small correctness comparison.
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group(backend=backend_name)
    groups = None
    control = None
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        mesh = _parallel_mesh(args, world)
        replica, stage, mesh_local_rank = mesh.coordinates(rank)
        args.dense_replicas = mesh.dense_dp_degree
        divisor = args.dense_replicas * args.microbatches
        if args.global_batch_size % divisor:
            raise ValueError("Global batch size must divide evenly by dense DP degree times microbatches")
        args.batch_size = args.global_batch_size // divisor
        args.loss_scale = 1 / (args.global_batch_size * args.widths[-1])
        data_rank = replica * mesh.ep_degree + mesh_local_rank
        layout_plan = _registry(args, mesh)
        placements = layout_plan.placements
        control = dist.new_group(backend="gloo")
        groups = ProcessGroups.create(mesh, backend=backend_name)
        store, calls = _local_stage(torch, args, rank, stage, device, layout_plan)
        boundaries = tuple(TensorSpec((args.batch_size, args.widths[index + 1]), args.dtype)
                           for index in range(args.stages - 1))
        with TorchBackend(device) as backend:
            engine = TrainingEngine(
                store, calls, Executor(backend), communicator=Communicator(groups),
                config=EngineConfig(prefetch_depth=args.prefetch_depth,
                                    optimizer_window=args.optimizer_window,
                                    max_grad_norm=args.max_grad_norm or None),
                pipeline=PipelineConfig(boundaries, parameters=placements,
                                        virtual_chunks=args.virtual_chunks, chunks=_chunk_registry(args, mesh)),
            )
            for step in range(args.steps):
                batches = []
                for microbatch in range(args.microbatches):
                    if stage == 0 or stage == args.pp - 1:
                        inputs, targets = _data(torch, args, data_rank, step, microbatch)
                    else:
                        inputs, targets = None, None
                    batches.append(Microbatch(inputs if stage == 0 else None,
                                              targets if stage == args.pp - 1 else None))
                result = engine.train_step(
                    batches, _loss_sum if stage == args.pp - 1 else None,
                    loss_scale=args.loss_scale, control_group=control,
                )
                # Reporting/verification occur after the graph's version fence.
                # This diagnostic Gloo reduction is outside the training DAG.
                global_loss = torch.tensor(result.local_loss, dtype=torch.float32)
                dist.all_reduce(global_loss, group=control)
                if rank == 0:
                    print(f"version={result.version} pp={args.pp} virtual_chunks={args.virtual_chunks} "
                          f"dense_dp={args.dense_replicas} "
                          f"global_batch={args.global_batch_size} global_mean_loss={global_loss.item():.6f}")
                if args.verify and step == 0:
                    _verify_first_step(torch, dist, args, store, placements, control, global_loss.item())
    finally:
        if groups is not None:
            groups.close()
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

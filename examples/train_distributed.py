"""Dense DP reference: planned bucket owners and explicit global normalization.

Existing GPU environment:
  torchrun --standalone --nproc-per-node=2 -m examples.train_distributed --gpus-per-node 2
CPU/Gloo correctness environment:
  torchrun --standalone --nproc-per-node=2 -m examples.train_distributed --device cpu --gpus-per-node 2
"""
from __future__ import annotations

import argparse
import os


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpus-per-node", type=int, required=True)
    parser.add_argument("--residency", choices=("resident", "streamed", "mixed"), default="mixed")
    parser.add_argument("--activation-policy", default="recompute",
                        help="recompute, retain, or a comma-separated policy per block")
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if min(args.gpus_per_node, args.microbatches, args.steps) < 1:
        parser.error("Counts must be positive")
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator, ProcessGroups, prepare_nccl_environment
    from tierweave.core import ParallelMesh
    from tierweave.training import EngineConfig, TrainingEngine
    from tierweave.runtime import Executor
    from tierweave.runtime import TorchBackend
    from .toy_model import loss_sum, make_batches, make_blocks

    local_rank = int(os.environ["LOCAL_RANK"])
    device = f"cuda:{local_rank}" if args.device == "cuda" else "cpu"
    if args.device == "cuda":
        torch.cuda.set_device(local_rank)
        prepare_nccl_environment()
    dist.init_process_group(backend="nccl" if args.device == "cuda" else "gloo")
    groups = None
    control = None
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if world % args.gpus_per_node:
            raise ValueError("WORLD_SIZE must divide evenly into nodes")
        mesh = ParallelMesh(world // args.gpus_per_node, args.gpus_per_node)
        control = dist.new_group(backend="gloo")
        groups = ProcessGroups.create(mesh, backend="nccl" if args.device == "cuda" else "gloo")
        width, batch_size = 32, 4
        group = mesh.group_for_rank("dense_dp", rank)
        store, calls = make_blocks(device=device, rank=rank, owners=group.ranks,
                                   width=width, residency=args.residency, replica_group=group,
                                   activation_policy=args.activation_policy)
        # This dense example has the same global invocation registry on every
        # rank. Expert-sharded models must agree on one global registry first.
        parameter_order = store.layout_plan.parameter_order
        reduction_groups = {key: mesh.group_for_rank("dense_dp", rank).name for key in parameter_order}
        with TorchBackend(device) as backend:
            engine = TrainingEngine(store, calls, Executor(backend), config=EngineConfig(max_grad_norm=1.0),
                communicator=Communicator(groups), parameter_groups=reduction_groups,
                parameter_order=parameter_order)
            for step in range(args.steps):
                batches = make_batches(args.microbatches, width, batch_size,
                                       seed=1000 * rank + step, dtype="float32")
                result = engine.train_step(batches, loss_sum, control_group=control,
                    loss_scale=1 / (world * args.microbatches * batch_size * width))
                print(f"rank={rank} version={result.version} local_loss_contribution={result.local_loss:.6f}")
    finally:
        if groups is not None:
            groups.close()
        if control is not None:
            dist.destroy_process_group(control)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

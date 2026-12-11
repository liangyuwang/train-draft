"""Time completed two-way tensor-parallel Muon training steps with torchrun.

Each complete matrix owns a differentiable column-parallel linear projection.
The loss sums over its local output shard. Two microbatches, resident weights,
device gradients and CPU master/state exercise backward, gradient reduction,
Muon, offload and publication in the ordinary TrainingEngine.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

from benchmark_training_optimizer import verify_dispatch
from profile_python_overhead import source_metadata, summarize


@contextmanager
def workload(args, device, control):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterLayoutSpec, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.optimizers import OptimizerUnitLayout
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout

    rank, world = dist.get_rank(), dist.get_world_size()
    dp_rank, tp_rank = divmod(rank, 2)
    replicas = [GroupSpec(f"replica{tp}", "replica", tuple(range(tp, world, 2))) for tp in range(2)]
    tp_groups = [GroupSpec(f"tp{dp}", "tp", (2 * dp, 2 * dp + 1)) for dp in range(world // 2)]
    config = OptimizerConfig(kind="muon", lr=.001)
    names = [f"w{i:04}" for i in range(args.matrices)]
    keys, declarations, bindings, local_shards = {}, [], [], []
    out_features, in_features = args.shape
    rows = out_features // 2
    for i, name in enumerate(names):
        for tp in range(2):
            shard = ParameterShard(name, tuple(args.shape), 0, ((tp * rows, (tp + 1) * rows),))
            key = f"{name}/tp{tp}"
            declarations.append(ParameterLayoutSpec(key, shard.local_shape, 0, replicas[tp].name, dtype="float32",
                                owner_rank=replicas[tp].ranks[i % (world // 2)], optimizer_unit=name, state_names=()))
            for group in tp_groups:
                bindings.append(OptimizerParameterShard(name, key, group.ranks[tp], group, shard))
            if tp == tp_rank:
                keys[name] = key
                local_shards.append(shard)
    unit_layouts = dict.fromkeys(names, OptimizerUnitLayout(0, out_features // 4)) if args.layout == "heads" else {}
    groups = (*replicas, *tp_groups)
    plan = plan_bucket_layout(declarations, groups, rank_stages=dict.fromkeys(range(world), 0),
                              optimizer_parameter_shards=bindings, optimizer_configs=dict.fromkeys(names, config),
                              optimizer_unit_layouts=unit_layouts, optimizer_group_bytes=args.group_mib << 20)

    class MatrixBank(torch.nn.Module):
        def __init__(self):
            super().__init__()
            seed = torch.Generator().manual_seed(903 + tp_rank)
            for name in names:
                self.register_parameter(name, torch.nn.Parameter(torch.randn(rows, in_features, generator=seed)
                                                                 / math.sqrt(in_features)))

        def forward(self, inputs):
            weights = torch.stack(tuple(self.parameters()))
            return (inputs @ weights.transpose(-2, -1)).tanh()

    module = MatrixBank()
    declare_parameter_sharding(module, ParameterShardingContract(tp_groups[dp_rank], tp_rank, tuple(local_shards)))
    initial = {keys[name]: value.detach() for name, value in module.named_parameters()}
    specs = {key: ParameterSpec(key, dtype="float32", optimizer=config) for key in initial}
    block = FunctionalBlock(module, keys, activation_policy="retain")
    seed = torch.Generator().manual_seed(514 + dp_rank)
    batches = []
    for _ in range(2):
        inputs = torch.randn(8, in_features, generator=seed)
        target = torch.randn(args.matrices, 8, out_features, generator=seed)
        batches.append(Microbatch(inputs, target.narrow(-1, tp_rank * rows, rows).contiguous()))

    with ExitStack() as lifetime:
        handles = ProcessGroups.create(ParallelTopology(GroupRegistry(world, groups)), backend=dist.get_backend())
        lifetime.callback(handles.close)
        comm = Communicator(handles)
        store = ParameterStore.from_plan(plan, specs, initial, device=device, rank=rank, communicator=comm,
                                         optimizer_matrix_batch_bytes=args.matrix_batch_mib << 20)
        lifetime.callback(store.close)
        module.to("meta")
        del initial
        backend = lifetime.enter_context(TorchBackend(device))
        engine = TrainingEngine(store, (Invocation("bank", block),), Executor(backend), communicator=comm,
                                parameter_groups=dict.fromkeys(specs, replicas[tp_rank].name),
                                config=EngineConfig(max_grad_norm=1.0))
        engine.executor.trace = False
        def loss(value, target):
            return (value - target).square().sum()

        def step():
            return engine.train_step(batches, loss, control_group=control,
                loss_scale=1 / (len(batches) * (world // 2) * args.matrices * 8 * out_features))

        yield engine, step


def state_digest(store):
    """Hash every local authoritative value and published weight at the drained boundary."""
    import torch

    digest = hashlib.sha256()

    def add(key, tensor):
        digest.update(key.encode() + b"\0")
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    for key, entry in sorted(store.entries.items()):
        if entry.gpu_version != entry.version or not torch.equal(entry.gpu_weight.cpu(), entry.backing):
            raise RuntimeError(f"Resident publication disagrees with its CPU backing for {key}")
        add(key + "/backing", entry.backing)
        if entry.master is not None:
            add(key + "/master", entry.master)
            add(key + "/gradient", entry.gradient)
    for key, state in sorted(store.optimizer_unit_states.items()):
        for field, tensor in sorted(state.states.items()):
            add(key + "/" + field, tensor)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--layout", choices=("whole", "heads"), default="whole")
    parser.add_argument("--matrices", type=int, default=32)
    parser.add_argument("--shape", type=int, nargs=2, metavar=("OUT", "IN"), default=(32, 32))
    parser.add_argument("--group-mib", type=int, default=256)
    parser.add_argument("--matrix-batch-mib", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=13)
    parser.add_argument("--verify-dispatch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    if min(*args.shape, args.matrices, args.warmup, args.samples, args.group_mib) <= 0 or args.shape[0] % 4 or args.matrix_batch_mib < 0:
        parser.error("all sizes must be positive, OUT divisible by four, and the batching budget nonnegative")
    if int(os.environ.get("WORLD_SIZE", "1")) not in (2, 4):
        parser.error("launch with torchrun and two or four ranks")
    sys.path.insert(0, str(root))
    import tierweave
    import torch
    import torch.distributed as dist
    if Path(tierweave.__file__).resolve().parents[1] != root:
        parser.error("The requested source checkout was not imported")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = torch.device("cpu")
    if args.device == "cuda":
        from tierweave.runtime import prepare_nccl_environment
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        prepare_nccl_environment()
    backend = "gloo" if args.device == "cpu" else "nccl"
    dist.init_process_group(backend)
    try:
        control = dist.group.WORLD if backend == "gloo" else dist.new_group(backend="gloo")
        def make_workload():
            return workload(args, device, control)

        elapsed = []
        sync = torch.cuda.synchronize if device.type == "cuda" else lambda: None
        with make_workload() as (engine, step):
            for index in range(args.warmup + args.samples):
                sync()
                dist.barrier(group=control)
                start = time.perf_counter_ns()
                result = step()
                sync()
                stop = time.perf_counter_ns()
                if result.version != index + 1 or not math.isfinite(result.local_loss):
                    raise RuntimeError("Nonfinite loss or incomplete optimizer update")
                if index >= args.warmup:
                    elapsed.append((stop - start) / 1e6)
            store = engine.store
            if (store._optimizer_task_candidates or store.pool.active_leases or store.weights.device_pool.active_leases
                    or any(e.active_leases or e.version != result.version for e in store.entries.values())):
                raise RuntimeError("Training step left an outstanding candidate, weight or staging lease")
            per_rank = {"rank": dist.get_rank(), "step_ms": elapsed, "loss": result.local_loss,
                        "state_sha256": state_digest(store), "host_slot_bytes": engine.required_staging_bytes(),
                        "logical_tasks": len(next(reversed(engine._plan_cache.values())).template.graph.tasks)}
            microgroups = [dict(local=group.is_local, payload_bytes=group.numel * 4, tasks=len(group.tasks))
                           for group in store.optimizer_plan.microgroups]
        if args.verify_dispatch:
            per_rank["dispatch"] = verify_dispatch(make_workload)
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, per_rank, group=control)
        if dist.get_rank() == 0:
            samples = list(map(max, zip(*(worker["step_ms"] for worker in ranks))))
            record = {"source": source_metadata(root), "device": str(device), "backend": backend,
                      "device_name": torch.cuda.get_device_name() if device.type == "cuda" else platform.machine(),
                      "python": platform.python_version(), "platform": platform.platform(), "torch": str(torch.__version__),
                      "cuda": torch.version.cuda, "cpu_threads": 1, "cpu_workers": 2, "tp": 2, "dp": len(ranks) // 2,
                      "matrix_shape": list(args.shape), "matrices": args.matrices, "layout": args.layout,
                      "warmup": args.warmup, "matrix_batch_mib": args.matrix_batch_mib, "group_mib": args.group_mib,
                      "microgroups": microgroups, "step_ms": summarize(samples), "ranks": ranks}
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(record, indent=2) + "\n")
            print(f"{args.layout} {record['step_ms']['median']:.3f} ms/completed step")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

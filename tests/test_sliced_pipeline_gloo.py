"""Two DP copies of an interleaved pipeline share a single optimizer window per rank."""
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import ParallelMesh
    from tierweave.runtime import ProcessGroups

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=55))
    try:
        mesh = ParallelMesh.from_logical_shape(pp_degree=2, expert_dp_degree=2, rank_order=(2, 3, 0, 1))
        for chunks, offload, disagreement in ((1, False, False), (2, False, False),
                                               (2, True, False), (2, False, True)):
            with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
                _run(rank, mesh, chunks, groups, offload, disagreement)
    finally:
        dist.destroy_process_group()


def _run(rank, mesh, chunks, groups, offload, disagreement):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import TensorSpec
    from tierweave.runtime import Communicator, Executor, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, OptimizerConfig, ParameterLayoutSpec, ParameterSpec,
        ParameterStore, PipelineConfig, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.planning import plan_bucket_layout

    torch.manual_seed(134)
    count = 2 * chunks
    model = nn.Sequential(*(nn.Linear(3, 3, bias=False) for _ in range(count)))
    dp, physical, _ = mesh.coordinates(rank)
    hosted = {r: tuple(range(mesh.stage_of(r), count, 2)) for r in range(4)}
    placement = dict(dtype="float32", gradient_residency="device", master_weight_residency="device",
                     optimizer_state_residency="device")
    reference_groups, params, calls, choices = [], [], [], {}
    specs, values = {}, {}
    for stage, block in enumerate(model):
        key = f"layer{stage}"
        replica = mesh.group_for_rank("dense_dp", mesh.rank(0, stage % 2, 0))
        choices[replica.name] = {"reduce_scatter": "torch_all_reduce_slice",
                                 "all_gather_into_tensor": "torch_all_gather_concat"}
        if offload:
            # One physical stage moves its master, the other its moments.
            placement.update(master_weight_residency="cpu" if stage % 2 else "device",
                             optimizer_state_residency="device" if stage % 2 else "cpu")
        params.append(ParameterLayoutSpec(key, (3, 3), stage, replica.name, ready_order=count - stage,
            owner_rank=replica.ranks[0], state_names=("first_moment", "second_moment"), **placement))
        settings = dict(lr=.005 * (stage + 1), weight_decay=.02 * stage)
        reference_groups.append(dict(params=[block.weight], **settings))
        if stage not in hosted[rank]:
            continue
        if disagreement and rank == 3 and stage == count - 1:
            settings["lr"] = .4
        specs[key] = ParameterSpec(key, residency=Residency.RESIDENT,
                                   optimizer=OptimizerConfig(kind="adamw", **settings), **placement)
        values[key] = block.weight.detach().clone()
        calls.append(Invocation(key, FunctionalBlock(deepcopy(block).to("meta"), {"weight": key},
            activation_policy="retain" if stage < 2 else "recompute")))
    optimizer = torch.optim.AdamW(reference_groups)
    plan = plan_bucket_layout(params, mesh.groups(), rank_stages=hosted)
    registry = tuple(tuple((f"layer{i}",) for i in stages) for stages in hosted.values())
    pipeline = PipelineConfig((TensorSpec((2, 3), "float32"),) * (count - 1), plan.placements,
                              virtual_chunks=chunks, chunks=registry)
    comm = Communicator(groups, implementations=choices)
    store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=rank,
                                     communicator=comm, optimizer_partition="sliced")
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        executor = Executor(backend, capacities={"communication_temporary_bytes": 100})
        engine = TrainingEngine(store, calls, executor, communicator=comm, pipeline=pipeline,
            config=EngineConfig(optimizer_window=1, max_grad_norm=.04, check_finite=True))

        def objective(output, target):
            return (output - target).square().sum()

        for step in range(2):
            inputs = torch.arange(48, dtype=torch.float32).reshape(8, 2, 3) / 23 + step * .1
            targets = inputs.cos()
            batches = [Microbatch(inputs[i] if physical == 0 else None, targets[i] if physical == 1 else None)
                       for i in range(dp * 4, dp * 4 + 4)]

            def run():
                return engine.train_step(batches, objective if physical == 1 else None,
                                         loss_scale=1 / 8, control_group=dist.group.WORLD)

            if disagreement:
                with patch.object(executor, "run") as submit, unittest.TestCase().assertRaisesRegex(
                        ValueError, "disagree on optimizer settings"):
                    run()
                submit.assert_not_called()
                return

            optimizer.zero_grad(set_to_none=True)
            expected = sum(objective(model(x), y) for x, y in zip(inputs, targets)) / 8
            expected.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .04)
            optimizer.step()
            with patch.object(comm, "shard_collective", wraps=comm.shard_collective) as submit:
                result = run()
                operations = [call.args[1].operation for call in submit.call_args_list]
                assert operations.count("reduce_scatter") == operations.count("all_gather_into_tensor") == chunks
            total = torch.tensor(float(result.local_loss), dtype=torch.float32)
            dist.all_reduce(total)
            torch.testing.assert_close(total, expected.detach())
            start = mesh.group_for_rank("dense_dp", rank).ranks.index(rank) * 5
            for stage in hosted[rank]:
                entry = store.entries[f"layer{stage}"]
                weight = model[stage].weight
                assert entry.active_leases == 0 and entry.version == entry.optimizer_step == step + 1
                torch.testing.assert_close(entry.gpu_weight, weight)
                for actual, ref in ((entry.master, weight),
                        (entry.optimizer_state["first_moment"], optimizer.state[weight]["exp_avg"]),
                        (entry.optimizer_state["second_moment"], optimizer.state[weight]["exp_avg_sq"])):
                    torch.testing.assert_close(actual, ref.flatten()[start:start + 5], rtol=5e-5, atol=1e-8)
            store.check_replicas()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedPipelineTests(unittest.TestCase):
    def test_two_stages_two_copies_and_one_or_two_chunks(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=4)

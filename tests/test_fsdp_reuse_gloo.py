"""Two invocations of one sharded parameter share an update, never a reader."""
from contextlib import closing
from copy import copy, deepcopy
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend
from tierweave.training import (
    EngineConfig, FunctionalBlock, Invocation, Microbatch, OptimizerConfig, ParameterLayoutSpec,
    ParameterSpec, ParameterStore, TrainingEngine,
)
from tierweave.training.planning import plan_bucket_layout


def _store(group, weight, rank=0, comm=None):
    fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    spec = ParameterLayoutSpec("w", tuple(weight.shape), 0, group.name, owner_rank=0,
                               state_names=("first_moment", "second_moment"), **fields)
    layout = plan_bucket_layout((spec,), (group,), rank_stages=dict.fromkeys(group.ranks, 0))
    param = ParameterSpec("w", optimizer=OptimizerConfig(kind="adamw", lr=.01, weight_decay=.03), **fields)
    return ParameterStore.from_plan(layout, {"w": param}, {"w": weight.detach().clone()}, device="cpu",
        rank=rank, communicator=comm, optimizer_partition="sliced", weight_partition="sharded")


def _compare(rank, group, comm, policies):
    import torch
    from torch import nn

    layer = nn.Linear(3, 3, bias=False)
    with torch.no_grad():
        layer.weight.copy_(torch.linspace(-.58, .84, 9).view(3, 3))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=.03)
    invocations = tuple(Invocation(f"site{i}", FunctionalBlock(deepcopy(layer).to("meta"), {"weight": "w"},
                              activation_policy=policy)) for i, policy in enumerate(policies))
    with closing(_store(group, layer.weight, rank, comm)) as store, TorchBackend("cpu", cpu_workers=3) as backend:
        # Five elements per owner. An RS also needs a ten-element Gloo clone.
        executor = Executor(backend, capacities={"communication_temporary_bytes": 60})
        engine = TrainingEngine(store, invocations, executor, communicator=comm, config=EngineConfig(max_grad_norm=.1))
        assert engine.retained_memory(2)["retained_weight_bytes"] == 40 * policies.count("retain")
        entry = store.entries["w"]
        section = slice(5 * rank, 5 * (rank + 1))
        submit = comm.shard_collective

        def loss(output, target):
            return (output - target).square().sum()

        for step in range(2):
            x = torch.arange(24, dtype=torch.float32).view(8, 3).sin() + step * .2
            y = torch.arange(24, dtype=torch.float32).view(8, 3).cos() - .5
            optimizer.zero_grad(set_to_none=True)
            (loss(layer(layer(x)), y) / 8).backward()
            gradient = layer.weight.grad.flatten()[section].clone()
            nn.utils.clip_grad_norm_(layer.parameters(), .1)
            optimizer.step()
            batches = tuple(Microbatch(x.chunk(4)[i], y.chunk(4)[i]) for i in (2 * rank, 2 * rank + 1))
            operations, readers = [], []

            def observe(ctx, call, out, source):
                operations.append(call.operation)
                if call.operation == "reduce_scatter":
                    readers.append(entry.active_leases)
                return submit(ctx, call, out, source)

            with patch.object(comm, "shard_collective", new=observe):
                engine.train_step(batches, loss, loss_scale=1 / 8, control_group=torch.distributed.group.WORLD)
            assert operations.count("all_gather_into_tensor") == 2 * (4 - policies.count("retain"))
            assert readers == [1 + int(policies[0] == "retain"), 1] * 2
            assert entry.active_leases == 0 and entry.optimizer_step == entry.version == step + 1
            torch.testing.assert_close(entry.gradient, gradient)
            torch.testing.assert_close(entry.master, layer.weight.flatten()[section])
            for field, name in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                expected = optimizer.state[layer.weight][name].flatten()[section]
                torch.testing.assert_close(entry.optimizer_state[field], expected, atol=1e-8, rtol=5e-5)


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=35))
    try:
        group = GroupSpec("copies", "replica", (0, 1))
        mesh = ParallelTopology(GroupRegistry(2, (group,)))
        with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
            comm = Communicator(groups, implementations={group.name: {
                "reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}})
            for policies in (("recompute", "recompute"), ("retain", "recompute"), ("retain", "retain")):
                _compare(rank, group, comm, policies)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class ShardedReuseTests(unittest.TestCase):
    def test_tied_retained_and_recomputed_uses(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=2)

    def test_no_early_release_and_aborted_reader_retires_on_backend_drain(self):
        import torch
        from tierweave.core import Lane, TaskContext

        with closing(_store(GroupSpec("copies", "replica", (0, 1)), torch.ones(3, 3))) as store:
            store.begin_step(0)
            with TorchBackend("cpu") as backend:
                ctx = TaskContext("load", {}, backend)
                lease = store.acquire_sharded_weights({"w": torch.ones(3, 3)}, 0, ctx, retain_until="release")
                with self.assertRaisesRegex(RuntimeError, "backward retirement"):
                    store.release_weights(lease)
                with self.assertRaisesRegex(RuntimeError, "original"):
                    store.release_weights(copy(lease), ctx=TaskContext("release", {"w": lease}, backend, Lane.CPU))
                with self.assertRaisesRegex(RuntimeError, "readers"):
                    store.apply_sliced_update(1., 0, ctx)
                self.assertEqual(store.entries["w"].active_leases, 1)
            self.assertTrue(lease.released)
            self.assertEqual(store.entries["w"].active_leases, 0)

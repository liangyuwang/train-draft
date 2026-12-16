"""Four-rank hybrid updates against one dense AdamW, including both singleton limits."""
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tierweave.runtime import Communicator, Executor, ProcessGroups, TorchBackend
from tierweave.training import (
    EngineConfig, FunctionalBlock, Invocation, Microbatch, OptimizerConfig, ParameterLayoutSpec,
    ParameterSpec, ParameterStore, TrainingEngine,
)
from tierweave.training.planning import plan_bucket_layout
from tests.test_hsdp_preview import hybrid_mesh


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        for degree, shape in ((2, (5, 3)), (2, (1, 1)), (1, (5, 3)), (4, (5, 3))):
            parent, hybrid, mesh = hybrid_mesh(degree)
            routes = {group.name: {"reduce_scatter": "torch_all_reduce_slice",
                                   "all_gather_into_tensor": "torch_all_gather_concat"}
                      for group in hybrid.shards if group.size > 1}
            with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
                _compare(rank, parent, hybrid, Communicator(groups, implementations=routes), shape)
    finally:
        dist.destroy_process_group()


def _compare(rank, parent, hybrid, comm, shape):
    import torch
    import torch.distributed as dist
    from torch import nn

    check = unittest.TestCase()
    layer = nn.Linear(shape[1], shape[0], bias=False)
    weight = layer.weight
    with torch.no_grad():
        weight.copy_(torch.linspace(-.6, .4, weight.numel()).view(shape))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=.02)
    fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    param = ParameterLayoutSpec("w", shape, 0, parent.name, owner_rank=0,
                                state_names=("first_moment", "second_moment"), **fields)
    layout = plan_bucket_layout((param,), (parent,), rank_stages=dict.fromkeys(parent.ranks, 0))
    recipe = OptimizerConfig(kind="adamw", lr=.01, weight_decay=.02)
    specs = {"w": ParameterSpec("w", optimizer=recipe, **fields)}
    degree = len(hybrid.replicas)
    row, column = hybrid.shards[rank // degree], hybrid.replicas[rank % degree]
    width = (weight.numel() + degree - 1) // degree
    section = slice((rank % degree) * width, (rank % degree + 1) * width)
    valid = weight.flatten()[section].numel()

    def make_store(initial, *, owned=False, omit=False):
        if owned:
            initial = initial.flatten()[section].clone()
        return ParameterStore.from_plan(layout, specs, {"w": initial}, device="cpu", rank=rank,
            communicator=comm, optimizer_partition="sliced", weight_partition="sharded",
            hybrid_groups=None if omit else {parent.name: hybrid}, initial_value_layout="owned" if owned else "full")

    check_drift = degree == 2 and weight.numel() > 1
    if check_drift:
        with check.assertRaisesRegex(ValueError, "hybrid groups"), closing(make_store(weight.detach(), omit=rank == 3)):
            check.fail("one rank omitted its hybrid groups")
        # Rank 3 is the second copy of the interval also owned by rank 1.
        initial = weight.detach().clone()
        if rank == 3:
            initial.flatten()[-1] += 1
        with check.assertRaisesRegex(ValueError, "initial values.*replica-1"), closing(make_store(initial, owned=True)):
            check.fail("different initial copies of a shard")

    def loss(output, target):
        return (output - target).square().sum()

    with closing(make_store(weight.detach(), owned=degree == 2)) as store, TorchBackend("cpu") as backend:
        call = Invocation("linear", FunctionalBlock(deepcopy(layer).to("meta"), {"weight": "w"}))
        engine = TrainingEngine(store, (call,), Executor(backend, capacities={"communication_temporary_bytes": 256}),
            communicator=comm, config=EngineConfig(check_finite=True, max_grad_norm=.1))
        entry = store.entries["w"]
        check.assertIsNone(entry.backing)
        check.assertIsNone(entry.gpu_weight)
        check.assertEqual(sum(t.untyped_storage().nbytes() for t in store.arenas.values()), 16 * valid)
        submit, all_reduce = comm.shard_collective, comm.all_reduce
        operations, statistics = [], []

        def observe_shard(ctx, call, output, source):
            operations.append((call.operation, call.group, source.numel()))
            return submit(ctx, call, output, source)

        def observe_sum(ctx, tensor, *, group="world", operation="sum"):
            operations.append((f"all_reduce_{operation}", group, tensor.numel()))
            if group == "world" and tensor.numel() == 2:
                statistics.append(tensor)
            return all_reduce(ctx, tensor, group=group, operation=operation)

        per_batch = []
        if row.size > 1:
            per_batch += [("all_gather_into_tensor", row.name, width)] * 2
            per_batch.append(("reduce_scatter", row.name, degree * width))
        if column.size > 1:
            per_batch.append(("all_reduce_sum", column.name, width))
        for step in range(2):
            x = torch.arange(8 * shape[1], dtype=torch.float32).view(8, -1) / 13 + step * .2 + .5
            y = torch.arange(8 * shape[0], dtype=torch.float32).view(8, -1).cos() + .3
            batches = tuple(Microbatch(x[i:i + 1], y[i:i + 1]) for i in (2 * rank, 2 * rank + 1))
            optimizer.zero_grad(set_to_none=True)
            expected = loss(layer(x), y) / 8
            expected.backward()
            gradient = weight.grad.flatten()[section].clone()
            norm = nn.utils.clip_grad_norm_(layer.parameters(), .1)
            check.assertGreater(float(norm), .1)
            optimizer.step()

            operations.clear()
            statistics.clear()
            with patch.object(comm, "shard_collective", observe_shard), patch.object(comm, "all_reduce", observe_sum):
                result = engine.train_step(batches, loss, loss_scale=1 / 8, control_group=dist.group.WORLD)
            finish = [("all_reduce_sum", "world", 2), ("all_reduce_sum", "world", 1)]
            check.assertEqual(operations, per_batch * 2 + finish)
            # The completed statistics contain one norm contribution per logical element.
            torch.testing.assert_close(statistics[0][0], norm.square())
            actual = torch.tensor(float(result.local_loss))
            dist.all_reduce(actual)
            torch.testing.assert_close(actual, expected.detach())
            check.assertEqual(entry.version, step + 1)
            check.assertEqual(entry.active_leases, 0)
            torch.testing.assert_close(entry.gradient, gradient)
            if valid:
                check.assertEqual(entry.optimizer_step, step + 1)
                check.assertEqual(entry.master_version, step + 1)
                torch.testing.assert_close(entry.master, weight.flatten()[section])
                for field, name in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                    reference = optimizer.state[weight][name].flatten()[section]
                    torch.testing.assert_close(entry.optimizer_state[field], reference, atol=1e-8, rtol=5e-5)
            else:
                check.assertIsNone(entry.master)
                check.assertFalse(entry.optimizer_state)
                check.assertEqual(entry.optimizer_step, 0)
            store.check_replicas()

        if check_drift:
            for tensor in (entry.master, *entry.optimizer_state.values()):
                original = tensor.clone()
                if rank == 3:
                    tensor[-1] += 1
                with check.assertRaisesRegex(ValueError, "replicas disagree.*replica-1"):
                    store.check_replicas()
                tensor.copy_(original)
                store.check_replicas()

            # A copy excluded from the norm must still veto nonfinite gradients.
            accumulate = store.accumulate_sharded_gradient

            def corrupt(key, value, version, ctx):
                accumulate(key, value, version, ctx)
                if rank == 3:
                    entry.gradient[0] = float("nan")

            with patch.object(store, "accumulate_sharded_gradient", corrupt), check.assertRaises(FloatingPointError):
                engine.train_step(batches, loss, loss_scale=1 / 8, control_group=dist.group.WORLD)
            check.assertEqual(entry.version, 2)
            torch.testing.assert_close(entry.master, weight.flatten()[section])


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class HybridGlooTests(unittest.TestCase):
    def test_clipped_updates_replica_agreement_and_singleton_limits(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=4)

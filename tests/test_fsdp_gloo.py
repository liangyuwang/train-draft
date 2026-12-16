"""Shards are the only committed weights. Every compute use gathers its version."""
from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import gc
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=35))
    try:
        group = GroupSpec("copies", "replica", (0, 1))
        mesh = ParallelTopology(GroupRegistry(2, (group,)))
        cases = (((5, 3), False, False), ((5, 3), True, False), ((1, 1), False, False), ((5, 3), True, True))
        for shape, explicit, mismatch in cases:
            with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
                _compare(rank, group, groups, shape, explicit, mismatch)
        with closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups:
            _compare(rank, group, groups, (5, 3), explicit=False, mismatch=False, budget=64 - rank)
    finally:
        dist.destroy_process_group()


def _compare(rank, group, groups, shape, explicit, mismatch, budget=None):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.runtime import Communicator, Executor, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, ParameterLayoutSpec, ParameterSpec, ParameterStore,
        PipelineConfig, StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.optimizers import RuntimeOptimizerConfig
    from tierweave.training.planning import plan_bucket_layout

    fields = dict(dtype="float32", master_weight_residency="device", optimizer_state_residency="device")
    param = ParameterLayoutSpec("w", shape, 0, group.name, owner_rank=0,
                                state_names=("first_moment", "second_moment"), **fields)
    layout = plan_bucket_layout((param,), (group,), rank_stages=dict.fromkeys(group.ranks, 0))
    settings = RuntimeOptimizerConfig(kind="adamw", lr=.01, weight_decay=.02, bindings={"lr": "rate"})
    specs = {"w": ParameterSpec("w", optimizer=settings, **fields)}
    comm = Communicator(groups, implementations={group.name: {
        "reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}})
    layer = nn.Linear(shape[1], shape[0], bias=False)
    weight = layer.weight
    with torch.no_grad():
        weight.copy_(torch.linspace(-.6, .4, weight.numel()).view(shape))
    optimizer = torch.optim.AdamW(layer.parameters(), lr=.01, weight_decay=.02)
    if mismatch:
        with unittest.TestCase().assertRaisesRegex(ValueError, "partitions"):
            ParameterStore.from_plan(layout, specs, {"w": weight.detach()}, rank=rank, device="cpu",
                communicator=comm, optimizer_partition="sliced", weight_partition="sharded" if rank else "replicated")
    store = ParameterStore.from_plan(layout, specs, {"w": weight.detach().clone()}, rank=rank, device="cpu",
        communicator=comm, optimizer_partition="sliced", weight_partition="sharded")
    call = Invocation("linear", FunctionalBlock(deepcopy(layer).to("meta"), {"weight": "w"}))
    pipeline = PipelineConfig((), layout.placements) if explicit else None
    width = (weight.numel() + 1) // 2
    section = slice(rank * width, (rank + 1) * width)
    valid = weight.flatten()[section].numel()
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        executor = Executor(backend, capacities={"communication_temporary_bytes": 4096})
        engine = TrainingEngine(store, (call,), executor, pipeline=pipeline, communicator=comm,
            config=EngineConfig(check_finite=True, max_grad_norm=.1, max_sharded_weight_bytes=budget),
            behavior=StepBehavior(runtime={"rate": StepField("float", .01)}))
        entry = store.entries["w"]

        def check_storage():
            assert entry.active_leases == 0 and entry.backing is None and entry.gpu_weight is None
            assert sum(t.numel() for t in store.arenas.values()) == 4 * valid
            assert sum(t.untyped_storage().nbytes() for t in store.arenas.values()) == 16 * valid
            assert entry.logical_shape == shape and entry.gradient.numel() == valid
            assert store.pool.active_leases == engine.required_staging_bytes() == 0
            if not valid:
                assert entry.master is None and not entry.optimizer_state

        def loss(output, target):
            return (output - target).square().sum()

        check_storage()
        if budget is not None:
            sample = Microbatch(torch.zeros(1, shape[1]), torch.zeros(1, shape[0]))
            # Only rank 1 is short by one byte. Both ranks must stop before any payload.
            with patch.object(executor, "run") as run, unittest.TestCase().assertRaisesRegex(
                    RuntimeError, "rank 1.*64 bytes.*max_sharded_weight_bytes.*63 bytes"):
                engine.train_step((sample,), loss, control_group=dist.group.WORLD)
            run.assert_not_called()
            check_storage()
            return
        if mismatch:
            # Identical collective shapes alone cannot certify which model operation uses them.
            engine.register_phase("mismatch", (Invocation(f"call{rank}", call.block),))
            sample = Microbatch(torch.zeros(1, shape[1]), torch.zeros(1, shape[0]))
            with patch.object(executor, "run") as run, unittest.TestCase().assertRaisesRegex(
                    ValueError, "Ranks disagree"):
                engine.train_step((sample,), loss, phase="mismatch", control_group=dist.group.WORLD)
            run.assert_not_called()
            check_storage()
            return
        gather, reduce = "all_gather_into_tensor", "reduce_scatter"
        for step in range(2):
            rate = .01 / (step + 1)
            optimizer.param_groups[0]["lr"] = rate
            x = torch.arange(8 * shape[1], dtype=torch.float32).view(8, -1) / 13 + step * .2 + .5
            y = torch.arange(8 * shape[0], dtype=torch.float32).view(8, -1).cos() + .3
            batches = tuple(Microbatch(x.chunk(4)[i], y.chunk(4)[i]) for i in (2 * rank, 2 * rank + 1))
            old = weight.detach().flatten()[section].clone()
            optimizer.zero_grad(set_to_none=True)
            expected = loss(layer(x), y) / 8
            expected.backward()
            reduced = weight.grad.flatten()[section].clone()
            nn.utils.clip_grad_norm_(layer.parameters(), .1)
            optimizer.step()
            plan = engine.compile_step(batches, loss, controls={"rate": rate})
            calls = [call.operation for call in plan.manifest if call.operation in {gather, reduce}]
            assert calls.count(gather) == 4 and calls.count(reduce) == 2
            operations, temporary = [], []
            submit = comm.shard_collective

            def observe(ctx, call, output, source):
                operations.append(call.operation)
                full = output if call.operation == gather else source
                temporary.append(weakref.ref(full.untyped_storage()))
                if call.operation == gather:
                    torch.testing.assert_close(source[:valid], old)
                    assert source.numel() == width
                return submit(ctx, call, output, source)

            with patch.object(comm, "shard_collective", new=observe), patch.object(
                    engine, "_certify_pipeline", wraps=engine._certify_pipeline) as certify:
                result = engine.train_step(batches, loss, loss_scale=1 / 8, controls={"rate": rate},
                                           control_group=dist.group.WORLD)
            assert certify.call_count == (1 if step == 0 else 0)
            assert operations == calls and operations[-1] == reduce
            gc.collect()
            assert not any(ref() is not None for ref in temporary)
            actual = torch.tensor(float(result.local_loss))
            dist.all_reduce(actual)
            torch.testing.assert_close(actual, expected.detach())
            check_storage()
            assert entry.version == engine.version == step + 1
            torch.testing.assert_close(entry.gradient, reduced)
            if valid:
                assert entry.optimizer_step == entry.master_version == step + 1
                torch.testing.assert_close(entry.master, weight.flatten()[section])
                for name, ref in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                    torch.testing.assert_close(entry.optimizer_state[name], optimizer.state[weight][ref].flatten()[section],
                                               atol=1e-8, rtol=5e-5)

        before = deepcopy((entry.master, dict(entry.optimizer_state)))
        if rank == 1:
            batches[-1].target.fill_(float("nan"))
        # A cache hit with a different certification generation on just one
        # rank must force both participants to check the full graphs again.
        if explicit and rank == 1:
            cached, = engine._plan_cache.values()
            cached.certified_version = 1
        with patch.object(engine, "_certify_pipeline", wraps=engine._certify_pipeline) as certify:
            with unittest.TestCase().assertRaises(FloatingPointError):
                engine.train_step(batches, loss, control_group=dist.group.WORLD)
        assert certify.call_count == int(explicit)
        check_storage()
        assert entry.version == engine.version == 2
        torch.testing.assert_close((entry.master, dict(entry.optimizer_state)), before, atol=0, rtol=0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class FullyShardedTests(unittest.TestCase):
    def test_immediate_recompute_and_shard_accumulation(self):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            mp.spawn(_worker, args=((Path(root) / "group").as_uri(),), nprocs=2)

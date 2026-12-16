"""Resume the third AdamW update with the saved cuts, new cuts or a single whole owner."""
from contextlib import closing
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


def _worker(rank, size, rendezvous, directory, sharded):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import ProcessGroups
    from tierweave.training.checkpointing import CheckpointManager

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=size,
                            timeout=timedelta(seconds=60))
    try:
        group = GroupSpec("copies", "replica", tuple(range(size)))
        mesh = ParallelTopology(GroupRegistry(size, (group,)))
        # The sharded DP=3 target holds five elements in each of three FP32 fields.
        limit = 5 * 3 * 4 if sharded and size == 3 else None
        with (closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups,
              CheckpointManager(directory, rank=rank, world_size=size, control_group=dist.group.WORLD,
                                max_staging_bytes=limit) as manager):
            if size == 2:
                continued = _run(rank, group, groups, manager, resume=False, sharded=sharded)
            restored = _run(rank, group, groups, manager, resume=True, sharded=sharded and size > 1)
            if size == 2:
                torch.testing.assert_close(restored, continued, rtol=0, atol=0)
        if size == 3:
            # CPU group bindings include the placement signature.
            with (closing(ProcessGroups.create(mesh, backend="gloo", warmup=False)) as groups,
                  CheckpointManager(directory, rank=rank, world_size=size, control_group=dist.group.WORLD) as manager):
                offloaded = _run(rank, group, groups, manager, resume=True, moments="cpu")
                torch.testing.assert_close(restored[-3:], offloaded[-3:], rtol=0, atol=0)
                if not sharded:
                    torch.testing.assert_close(restored[0], offloaded[0], rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


def _run(rank, group, groups, manager, *, resume, moments="device", sharded=False):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import ParameterShard
    from tierweave.runtime import Communicator, Executor, Residency, TorchBackend
    from tierweave.training import (
        Invocation, Microbatch, ParameterLayoutSpec, ParameterSpec, ParameterStore,
        StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.training.checkpointing import ParameterStoreState
    from tierweave.training.optimizers import RuntimeOptimizerConfig
    from tierweave.training.planning import plan_bucket_layout

    shape = (5, 3)
    size = group.size
    sliced = size > 1
    placement = dict(dtype="float32", gradient_residency="device", grad_storage_dtype="float32",
                     master_weight_residency="device", optimizer_state_residency=moments)
    layout = plan_bucket_layout([ParameterLayoutSpec("w", shape, 0, group.name, owner_rank=0,
        state_names=("first_moment", "second_moment"), **placement)], (group,),
        rank_stages=dict.fromkeys(group.ranks, 0))
    settings = RuntimeOptimizerConfig(kind="adamw", lr=.01, weight_decay=.1, bindings={"lr": "rate"})
    specs = {"w": ParameterSpec("w", residency=Residency.RESIDENT, optimizer=settings, **placement)}
    choices = {"reduce_scatter": "torch_all_reduce_slice", "all_gather_into_tensor": "torch_all_gather_concat"}
    comm = Communicator(groups, implementations={group.name: choices} if sliced else {})
    weight = nn.Parameter(torch.linspace(-.5, .5, 15).view(shape))
    initial = torch.zeros_like(weight) if resume else weight.detach().clone()
    width = (weight.numel() + size - 1) // size
    if sharded:
        initial = initial.flatten()[rank * width:(rank + 1) * width].clone()
    optimizer = torch.optim.AdamW([weight], lr=.01, weight_decay=.1)
    store = ParameterStore.from_plan(layout, specs, {"w": initial}, rank=rank, device="cpu",
        communicator=comm, optimizer_partition="sliced" if sliced else "bucket",
        weight_partition="sharded" if sharded else "replicated", initial_value_layout="owned" if sharded else "full")
    with closing(store), TorchBackend("cpu", cpu_workers=2) as backend:
        provider = ParameterStoreState(store, parameter_shards={"w": ParameterShard("model.weight", shape)})
        if resume:
            info = manager.load(states={"model": provider}, expected_compatibility={}, reshard=size != 2)
            assert info.step == 2
        layer = nn.Linear(3, 5, bias=False, device="meta")
        engine = TrainingEngine(store, [Invocation("model", FunctionalBlock(layer, {"weight": "w"}))],
            Executor(backend, capacities={"communication_temporary_bytes": 160}), communicator=comm,
            behavior=StepBehavior(runtime={"rate": StepField("float", .01)}))
        assert engine.version == (2 if resume else 0)
        entry = store.entries["w"]

        def loss(output, target):
            return (output - target).square().sum()

        # Every world consumes the same six examples, in the same global order.
        for step in range(3):
            x = torch.arange(18, dtype=torch.float32).view(6, 3) / 19 + step / 3
            y = (torch.arange(30, dtype=torch.float32).view(6, 5) / 11 + step).cos()
            optimizer.param_groups[0]["lr"] = rate = .01 / (step + 1)
            optimizer.zero_grad(set_to_none=True)
            objective = loss(x @ weight.t(), y) / 6
            objective.backward()
            optimizer.step()
            if resume and step < 2:
                continue
            result = engine.train_step([Microbatch(x.chunk(size)[rank], y.chunk(size)[rank])], loss,
                loss_scale=1 / 6, control_group=dist.group.WORLD, controls={"rate": rate})
            actual = torch.tensor(result.local_loss)
            dist.all_reduce(actual)
            torch.testing.assert_close(actual, objective.detach())
            assert entry.master_version == entry.optimizer_step == entry.version == step + 1
            if sharded:
                assert entry.gpu_weight is entry.backing is None
            else:
                torch.testing.assert_close(entry.gpu_weight, weight)
            for observed, expected in ((entry.master, weight),
                    (entry.optimizer_state["first_moment"], optimizer.state[weight]["exp_avg"]),
                    (entry.optimizer_state["second_moment"], optimizer.state[weight]["exp_avg_sq"])):
                if sliced:
                    expected = expected.flatten()[rank * width:(rank + 1) * width]
                torch.testing.assert_close(observed, expected, rtol=5e-5, atol=1e-8)
            if step == 1:
                manager.save(step=2, states={"model": provider}, compatibility={})
        fields = (entry.master, *entry.optimizer_state.values())
        return tuple(t.clone() for t in (fields if sharded else (entry.gpu_weight, *fields)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
class SlicedCheckpointTests(unittest.TestCase):
    def test_resume_by_logical_name_with_same_and_changed_dp(self):
        self._compare(False)

    def test_sharded_weights(self):
        self._compare(True)

    def _compare(self, sharded):
        import torch.multiprocessing as mp

        with TemporaryDirectory() as root:
            for size in (2, 1, 3):
                rendezvous = (Path(root) / f"group-{size}").as_uri()
                mp.spawn(_worker, args=(size, rendezvous, str(Path(root) / "checkpoint"), sharded), nprocs=size)

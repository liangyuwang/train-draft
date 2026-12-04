"""Runtime optimizer scalars preserve units, remote hosts and cached task graphs."""
from contextlib import ExitStack
from copy import deepcopy
from datetime import timedelta
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


_FIELDS = {"lr": "optim.lr", "weight_decay": "optim.wd", "momentum": "optim.momentum",
           "nesterov": "optim.nesterov", "ns_steps": "optim.ns_steps", "eps": "optim.eps"}
_VALUES = (
    dict(lr=.015, weight_decay=.04, momentum=.8, nesterov=True, ns_steps=2, eps=1e-8),
    dict(lr=.008, weight_decay=.2, momentum=.4, nesterov=False, ns_steps=5, eps=1e-6),
    dict(lr=0., weight_decay=.3, momentum=.2, nesterov=False, ns_steps=1, eps=1e-4),
    dict(lr=.004, weight_decay=.1, momentum=.9, nesterov=True, ns_steps=4, eps=1e-7),
)


def _worker(rank, world, rendezvous, mode):
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, StepBehavior, StepField, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.compilation.optimizer_tasks import collective_schedule
    from tierweave.training.optimizers import OptimizerUnitLayout, RuntimeOptimizerConfig, get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=60))
    groups = store = None
    remote = mode == "remote"
    hsdp = mode == "hsdp"
    dp_size = 1 if remote else world // 2
    tp_rank, dp_rank = rank % 2, rank // 2
    shapes = {"qkv": (24, 8)} if remote else {"qkv": (24, 8), "out": (8, 8)}
    axes = {"qkv": 0, "out": 1}
    base = RuntimeOptimizerConfig(kind="muon", orthogonal_dtype="float32", bindings=_FIELDS, **_VALUES[0])
    algorithm = get_optimizer(base)
    world_group = GroupSpec("all", "world", tuple(range(world)))
    replicas = tuple(GroupSpec(f"dp/{member}", "replica", (member,) if remote else tuple(range(member, world, 2)))
                     for member in range(2))
    tps = ((world_group,) if remote else tuple(GroupSpec(f"tp/{member}", "tp", (2 * member, 2 * member + 1))
                                             for member in range(dp_size)))
    if remote:
        replicas += (GroupSpec("auxiliary", "replica", (2,)),)
    partitions = ({group.name: tuple(GroupSpec(f"zero/{member}", "optimizer_shard", (member,))
                    for member in group.ranks) for group in replicas} if hsdp else None)
    units = ({} if mode in {"whole", "remote"} else {
        name: OptimizerUnitLayout(axes[name], 8 if hsdp else 2) for name in shapes})

    def shard_for(name, member):
        regions = (((member * 4, (member + 1) * 4),) if name == "out" else
                   tuple((offset + member * 4, offset + (member + 1) * 4) for offset in (0, 8, 16)))
        return ParameterShard(name, shapes[name], axes[name], regions)

    def local(value, shard):
        return value.clone() if shard.axis is None else torch.cat([
            value.narrow(shard.axis, start, stop - start) for start, stop in shard.ranges], dim=shard.axis)

    def initial_value(name):
        return torch.linspace(-.4, .6, math.prod(shapes[name])).reshape(shapes[name])

    def gradient(name, member, epoch, microbatch):
        values = torch.arange(math.prod(shapes[name]), dtype=torch.float32).reshape(shapes[name])
        return torch.sin(values * .17 + member * .31 + epoch * .13 + microbatch * .23) * .2

    declarations, bindings = [], []
    owners = ({("qkv", 0): 2, ("qkv", 1): 1, ("out", 0): 0, ("out", 1): 3}
              if mode == "dp" else {(name, member): member for name in shapes for member in range(2)})
    for name in shapes:
        for member in range(2):
            key, shard = f"{name}/tp/{member}", shard_for(name, member)
            declarations.append(ParameterLayoutSpec(key, shard.local_shape, 0, replicas[member].name,
                dtype="float32", residency="streamed", state_names=(), owner_rank=None if hsdp else owners[name, member]))
            for data_rank in range(dp_size):
                bindings.append(OptimizerParameterShard(name, key, 2 * data_rank + member, tps[data_rank], shard))
    if remote:
        declarations.append(ParameterLayoutSpec("auxiliary", (1,), 0, "auxiliary", dtype="float32",
            residency="streamed", owner_rank=2, state_names=("first_moment", "second_moment")))
    group_map = {group.name: group for group in (*replicas, *tps, world_group)}
    # Ranks 0/1 can store their master shard but no complete task state. The
    # unrelated rank 2 is a valid compute host without any entry for qkv.
    limits = {0: 12 * 8 * 4, 1: 12 * 8 * 4, 2: 1 << 20} if remote else None
    layout = plan_bucket_layout(declarations, tuple(group_map.values()),
        rank_stages=dict.fromkeys(range(world), 0), bucket_target_bytes=128,
        optimizer_parameter_shards=bindings, optimizer_configs=dict.fromkeys(shapes, base),
        optimizer_unit_layouts=units, optimizer_shard_groups=partitions, state_memory_limits=limits)
    plan = layout.optimizer_plan
    if remote:
        assert {task.host_rank for task in plan.tasks} == {2}
    local_mode = mode in {"head", "dp"}
    assert all(task.local == local_mode for task in plan.tasks)
    assert bool(collective_schedule(plan, 1)) != local_mode
    group_map.update((group.name, group) for group in layout.optimizer_groups)

    class Objective(nn.Module):
        def __init__(self):
            super().__init__()
            if remote and rank == 2:
                self.auxiliary = nn.Parameter(torch.ones(1))
            else:
                for name in shapes:
                    self.register_parameter(name, nn.Parameter(local(initial_value(name), shard_for(name, tp_rank))))

        def forward(self, coefficients):
            offset, total = 0, coefficients.new_zeros(())
            for parameter in self.parameters():
                total = total + (parameter.flatten() * coefficients.narrow(0, offset, parameter.numel())).sum()
                offset += parameter.numel()
            return total

    def loss(output, target):
        return output - target

    def batches(epoch):
        return [Microbatch(torch.zeros(1) if remote and rank == 2 else torch.cat([
            local(gradient(name, dp_rank, epoch, microbatch), shard_for(name, tp_rank)).flatten() for name in shapes]),
            torch.zeros(())) for microbatch in range(2)]

    try:
        groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world, tuple(group_map.values()))), backend="gloo", warmup=False)
        communicator = Communicator(groups)
        module = Objective()
        shards = ((ParameterShard("auxiliary", (1,)),) if remote and rank == 2 else
                  tuple(shard_for(name, tp_rank) for name in shapes))
        group = tps[0 if remote else dp_rank]
        declare_parameter_sharding(module, ParameterShardingContract(group, rank if remote else tp_rank, shards))
        names = ({"auxiliary": "auxiliary"} if remote and rank == 2 else {name: f"{name}/tp/{tp_rank}" for name in shapes})
        initial = {names[name]: value.detach().clone() for name, value in module.named_parameters()}
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.STREAMED,
            optimizer=OptimizerConfig(kind="adamw", lr=.001) if key == "auxiliary" else base) for key in initial}
        module.to("meta")
        block = FunctionalBlock(module, names, activation_policy="recompute")
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
            communicator=communicator, max_pinned_bytes=1 << 20)
        if remote and rank == 2:
            assert set(store.entries) == {"auxiliary"} and store.optimizer_unit_states
        expected = {name: initial_value(name) for name in shapes}
        matrices = {name: tuple(value.split(units[name].block_size, dim=axes[name])) if name in units else (value,)
                    for name, value in expected.items()}
        reference_states = {name: [algorithm.initial_state(matrix, base) for matrix in items] for name, items in matrices.items()}
        state_pointers = {task_id: {name: value.data_ptr() for name, value in state.states.items()}
                          for task_id, state in store.optimizer_unit_states.items()}
        entry_pointers = {key: (None if entry.master is None else entry.master.data_ptr(),
                               {name: value.data_ptr() for name, value in entry.optimizer_state.items()})
                          for key, entry in store.entries.items()}
        fields = {control: StepField(type(_VALUES[0][field]).__name__, _VALUES[0][field]) for field, control in _FIELDS.items()}
        behavior = StepBehavior(runtime=fields)
        update_count = 0
        max_norm = .35

        def new_engine(backend):
            engine = TrainingEngine(store, (Invocation("objective", block, activation_bytes=1024),), Executor(backend),
                communicator=communicator, parameter_groups={key: "auxiliary" if key == "auxiliary" else replicas[tp_rank].name for key in initial},
                parameter_order=layout.parameter_order, behavior=behavior,
                config=EngineConfig(check_finite=True, max_grad_norm=max_norm, prefetch_depth=1, optimizer_window=1))
            engine.register_phase("no_update", behavior=StepBehavior(runtime=fields, update_parameters=False))
            return engine

        def check(version):
            for name, key in names.items():
                entry = store.entries[key]
                target = torch.ones(1) if name == "auxiliary" else local(expected[name], shard_for(name, tp_rank))
                torch.testing.assert_close(entry.backing, target, rtol=4e-5, atol=4e-6)
                if entry.master is not None:
                    torch.testing.assert_close(entry.master, target, rtol=4e-5, atol=4e-6)
                    assert entry.optimizer_step == update_count
                    assert entry.master.data_ptr() == entry_pointers[key][0]
                for state_name, value in entry.optimizer_state.items():
                    assert name == "auxiliary"
                    torch.testing.assert_close(value, torch.zeros_like(value), rtol=0, atol=0)
                    assert value.data_ptr() == entry_pointers[key][1][state_name]
                assert entry.version == version and entry.active_leases == 0
            for task_id, state in store.optimizer_unit_states.items():
                task, states = state.task, reference_states[state.task.unit_key]
                indices = range(len(states))
                if task.local:
                    indices = [index for start, stop in task.shards[0].shard.ranges
                               for index in range(start // task.unit_layout.block_size, stop // task.unit_layout.block_size)]
                target = torch.stack([states[index]["momentum"] for index in indices]) if task.unit_layout else states[0]["momentum"]
                torch.testing.assert_close(state.states["momentum"], target, rtol=4e-5, atol=4e-6)
                assert state.optimizer_step == update_count and state.version == version
                assert state.states["momentum"].data_ptr() == state_pointers[task_id]["momentum"]
            assert not store._optimizer_task_candidates and store.pool.active_leases == 0
            assert store.optimizer_plan is plan

        def identical_checkpoint(actual, saved):
            for key, value in saved["parameters"].items():
                current = actual["parameters"][key]
                for field in ("version", "optimizer_step", "optimizer", "owner_rank", "optimizer_plan_signature"):
                    assert current[field] == value[field]
                for field in ("backing", "master"):
                    if value[field] is None:
                        assert current[field] is None
                    else:
                        torch.testing.assert_close(current[field], value[field], rtol=0, atol=0)
                for name, tensor in value["optimizer_state"].items():
                    torch.testing.assert_close(current["optimizer_state"][name], tensor, rtol=0, atol=0)
            for task_id, value in saved["optimizer_tasks"].items():
                current = actual["optimizer_tasks"][task_id]
                assert current["version"] == value["version"] and current["optimizer_step"] == value["optimizer_step"]
                for name, tensor in value["states"].items():
                    torch.testing.assert_close(current["states"][name], tensor, rtol=0, atol=0)

        def reference(epoch, enabled):
            nonlocal update_count
            gradients = {name: sum(gradient(name, member, epoch, microbatch)
                for member in range(dp_size) for microbatch in range(2)) / (2 * dp_size) for name in shapes}
            expected_loss = sum((expected[name] * gradients[name]).sum() for name in shapes)
            if enabled:
                update_count += 1
                coefficient = min(1., max_norm / (math.sqrt(sum(float(value.square().sum()) for value in gradients.values())) + 1e-6))
                config = OptimizerConfig(kind="muon", orthogonal_dtype="float32", **_VALUES[epoch])
                for name, items in matrices.items():
                    grads = gradients[name].split(units[name].block_size, dim=axes[name]) if name in units else (gradients[name],)
                    for index, (matrix, grad) in enumerate(zip(items, grads)):
                        direction, reference_states[name][index] = algorithm.update_direction(
                            grad * coefficient, reference_states[name][index], config, update_count)
                        algorithm.apply_master_(matrix, direction, config)
            return expected_loss

        with TorchBackend("cpu", cpu_workers=2) as backend:
            engine = new_engine(backend)
            checkpoint = None
            for epoch in range(4):
                enabled = epoch != 1
                expected_loss = reference(epoch, enabled)
                controls = {_FIELDS[key]: value for key, value in _VALUES[epoch].items()}
                before = {key: entry.backing.clone() for key, entry in store.entries.items()}
                with ExitStack() as guards:
                    if epoch >= 2:
                        guards.enter_context(patch.object(engine, "_compile_step", side_effect=AssertionError("Runtime hyperparameters rebuilt the graph")))
                    if not enabled:
                        guards.enter_context(patch.object(store, "compute_task", side_effect=AssertionError("No-update executed optimizer math")))
                    result = engine.train_step(batches(epoch), loss, loss_scale=1 / (2 * dp_size),
                        controls=controls, control_group=dist.group.WORLD, phase="default" if enabled else "no_update")
                observed_loss = torch.tensor(result.local_loss)
                dist.all_reduce(observed_loss)
                torch.testing.assert_close(observed_loss, expected_loss, rtol=4e-5, atol=4e-6)
                if epoch in (1, 2):
                    for key, entry in store.entries.items():
                        torch.testing.assert_close(entry.backing, before[key], rtol=0, atol=0)
                check(epoch + 1)
                if epoch == 2:
                    checkpoint = deepcopy(store.state_dict())
            assert len(engine._plan_cache) == 2

            # Caller-owned scheduler values replay the next update after exact
            # same-layout restoration; state/master allocations do not migrate.
            final = store.state_dict()
            store.load_state_dict(checkpoint)
            replay = new_engine(backend)
            replay.train_step(batches(3), loss, loss_scale=1 / (2 * dp_size),
                controls={_FIELDS[key]: value for key, value in _VALUES[3].items()}, control_group=dist.group.WORLD)
            check(4)
            restored = store.state_dict()
            identical_checkpoint(restored, final)

            divergent = {_FIELDS[key]: value for key, value in _VALUES[3].items()}
            divergent["optim.lr"] += rank * .001
            with patch.object(replay.executor, "run", side_effect=AssertionError("Divergent optimizer controls executed")):
                try:
                    replay.train_step(batches(4), loss, loss_scale=1 / (2 * dp_size), controls=divergent)
                except ValueError as error:
                    assert "step behavior" in str(error), str(error)
                else:
                    raise AssertionError("Divergent optimizer controls were accepted")
            check(4)
            identical_checkpoint(store.state_dict(), final)
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy for Gloo certification")
class OptimizerRuntimeDistributedTests(unittest.TestCase):
    def run_world(self, world, mode):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-runtime-optimizer-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(world)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_optimizer_runtime_distributed", "worker",
                str(rank), str(world), rendezvous, mode], cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(world)]
            try:
                deadline = time.monotonic() + 120
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Worker timeout:\n" + "\n".join(path.read_text() for path in paths))
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)

    def test_whole_tp_units_use_per_step_hyperparameters(self):
        self.run_world(2, "whole")

    def test_complete_local_heads_use_per_step_hyperparameters(self):
        self.run_world(2, "head")

    def test_dp_crossed_owners_use_per_step_hyperparameters(self):
        self.run_world(4, "dp")

    def test_hsdp_assembled_head_copies_use_per_step_hyperparameters(self):
        self.run_world(4, "hsdp")

    def test_compute_host_without_local_parameter_uses_per_step_hyperparameters(self):
        self.run_world(3, "remote")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        unittest.main()

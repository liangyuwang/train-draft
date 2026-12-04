"""Head-wise Muon agrees with independent dense head updates across TP degrees.

The reference calls the ordinary 2-D optimizer once per head, independently of
the batched layout implementation. Real TP/SP attention and EP experts train
through the engine; only optimizer assembly exchanges are forbidden.
"""
from contextlib import ExitStack
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


_HEAD_AXES = {"attention.qkv.weight": 0, "attention.projection.weight": 1}


def _reference_units(value, name, head_dim):
    """Use individual matrix slices, including noncontiguous O column slices."""
    return value.split(head_dim, dim=_HEAD_AXES[name]) if name in _HEAD_AXES else (value,)


def _worker(rank, world_size, rendezvous, tp_backend="native"):
    import torch
    import torch.distributed as dist
    from examples.train_parallel_modules import loss_sum, synthetic_batch
    from examples.train_tensor_parallel import local_parameter, training_session
    from tierweave.core import TensorSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.training import Microbatch, OptimizerConfig
    from tierweave.training.compilation.optimizer_tasks import collective_schedule
    from tierweave.training.optimizers import get_optimizer
    from tests.test_tensor_parallel_training import _dense_model

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    try:
        # All TP degrees see exactly the same model, initialization and batches.
        # Four heads also ensure TP=2 batches multiple local units at once.
        config = GPTConfig(vocab_size=17, hidden_size=16, num_heads=4, num_layers=1, bias=False)
        head_dim, local_sequence = 4, 16 // world_size
        reference = _dense_model(config, 4)
        parameters = dict(reference.named_parameters())
        settings = {name: OptimizerConfig(kind="muon" if parameter.ndim >= 2 else "adamw",
                                          lr=.003, weight_decay=.02)
                    for name, parameter in parameters.items()}
        states = {name: [get_optimizer(settings[name]).initial_state(unit, settings[name])
                         for unit in _reference_units(parameter, name, head_dim)]
                  for name, parameter in parameters.items()}
        # Omit the unit policy to certify the Muon entry point's head default.
        with training_session(config, num_experts=4, optimizer="muon",
            input_spec=TensorSpec((2, local_sequence, config.hidden_size), "float32"),
            tp_backend=tp_backend) as (engine, control, parameter_names, sharding):
            store, plan = engine.store, engine.store.optimizer_plan
            assert len(plan.tasks) == 2 * world_size
            assert {task.unit_key for task in plan.tasks} == set(_HEAD_AXES)
            assert all(task.local and task.host_rank == task.shards[0].owner_rank for task in plan.tasks)
            assert all(task.unit_layout.axis == _HEAD_AXES[task.unit_key]
                       and task.unit_layout.block_size == head_dim for task in plan.tasks)
            assert collective_schedule(plan, 1) == collective_schedule(plan, 2) == ()
            assert len(store.optimizer_unit_states) == 2
            assert {task.id for task in plan.tasks if task.host_rank == rank} == set(store.optimizer_unit_states)
            by_key = {key: name for name, key in parameter_names.items()}
            state_pointers = {task_id: {name: value.data_ptr() for name, value in state.states.items()}
                              for task_id, state in store.optimizer_unit_states.items()}
            template = None
            # Model TP/SP and EP communicate directly through their distributed
            # implementations. This communicator exchange is optimizer assembly.
            with patch.object(engine.communicator, "all_to_all",
                              side_effect=AssertionError("Complete local heads must not exchange optimizer payloads")):
                for step in range(2):
                    hidden, target = synthetic_batch(config, 4, step)
                    reference.zero_grad(set_to_none=True)
                    expected_loss = loss_sum(reference(hidden), target) / target.numel()
                    expected_loss.backward()
                    for name, parameter in parameters.items():
                        gradient = parameter.grad if parameter.grad is not None else torch.zeros_like(parameter)
                        algorithm = get_optimizer(settings[name])
                        # Independent 2-D calls certify per-head normalization,
                        # Newton-Schulz, momentum and matrix aspect-ratio scaling.
                        for index, (unit, grad) in enumerate(zip(
                            _reference_units(parameter, name, head_dim),
                            _reference_units(gradient, name, head_dim),
                        )):
                            direction, states[name][index] = algorithm.update_direction(
                                grad, states[name][index], settings[name], step + 1)
                            algorithm.apply_master_(unit, direction, settings[name])
                    selection = slice(rank * local_sequence, (rank + 1) * local_sequence)
                    result = engine.train_step([Microbatch(hidden[:, selection].contiguous(),
                        target[:, selection].contiguous())], loss_sum, control_group=control,
                        loss_scale=1 / target.numel())
                    assert len(engine._plan_cache) == 1
                    current = next(iter(engine._plan_cache.values())).template
                    assert template is None or current is template
                    template = current
                    actual_loss = torch.tensor(result.local_loss, dtype=torch.float64)
                    dist.all_reduce(actual_loss)
                    torch.testing.assert_close(actual_loss, expected_loss.double(), rtol=2e-5, atol=2e-6)
                    for key, entry in store.entries.items():
                        name = by_key[key]
                        expected = parameters[name]
                        if name in sharding:
                            expected = local_parameter(expected, sharding[name][1])
                        torch.testing.assert_close(entry.backing, expected, rtol=3e-5, atol=3e-6)
                        if entry.master is not None:
                            torch.testing.assert_close(entry.master, expected, rtol=3e-5, atol=3e-6)
                            assert entry.optimizer_step == step + 1
                            if key not in store.optimizer_task_keys:
                                for field, value in entry.optimizer_state.items():
                                    torch.testing.assert_close(value, states[name][0][field], rtol=3e-5, atol=3e-6)
                        if key in store.optimizer_task_keys:
                            assert not entry.optimizer_state, "Head states must not duplicate raw-shard states"
                        assert entry.version == step + 1 and entry.active_leases == 0
                    for task_id, state in store.optimizer_unit_states.items():
                        task = state.task
                        assert task.host_rank == rank and state.optimizer_step == step + 1
                        assert state.version == step + 1
                        assert task.math_shape == task.unit_layout.batch_shape(task.shards[0].shard.local_shape)
                        head_indices = [index for start, stop in task.shards[0].shard.ranges
                                        for index in range(start // head_dim, stop // head_dim)]
                        for field, value in state.states.items():
                            expected = torch.stack([states[task.unit_key][index][field] for index in head_indices])
                            torch.testing.assert_close(value, expected, rtol=3e-5, atol=3e-6)
                            assert value.data_ptr() == state_pointers[task_id][field]
                    assert not store._optimizer_task_candidates
                    assert store.pool.used_bytes == 0
    finally:
        dist.destroy_process_group()


def _store_worker(rank, world_size, rendezvous, mode):
    """Exercise DP ownership, transaction gates and cross-TP unit assembly."""
    import math
    import torch
    import torch.distributed as dist
    from torch import nn
    from examples.train_tensor_parallel import local_parameter
    from tierweave.core import GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, ResourceTopology
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.compilation.optimizer_tasks import collective_schedule
    from tierweave.training.optimizers import OptimizerUnitLayout, get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.policy.step_behavior import StepBehavior
    from tierweave.training.state.layout import ParameterLayoutSpec

    torch.set_num_threads(1)
    hsdp, fallback, protocol = mode == "hsdp", mode == "fallback", mode == "protocol"
    assert world_size == (2 if fallback else 1 if protocol else 4)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    groups = store = None
    try:
        tp_degree = min(world_size, 2)
        tp_rank, dp_rank, dp_size = rank % tp_degree, rank // tp_degree, world_size // tp_degree
        # The fallback units cross every TP boundary: each rank stores only
        # four rows/columns of each declared eight-row/eight-column unit.
        head_dim = 8 if fallback else 2
        shapes, axes = {"qkv": (24, 8), "out": (8, 8)}, {"qkv": 0, "out": 1}
        replicas = tuple(GroupSpec(f"dp/{member}", "replica", tuple(range(member, world_size, tp_degree)))
                         for member in range(tp_degree))
        tp_groups = tuple(GroupSpec(f"tp/{member}", "tp", tuple(range(tp_degree * member, tp_degree * (member + 1))))
                          for member in range(dp_size))
        # Different parameter owners deliberately cross the two model TP groups.
        owners = ({("qkv", 0): 2, ("qkv", 1): 1, ("out", 0): 0, ("out", 1): 3} if world_size == 4 else
                  {(name, member): member for name in shapes for member in range(tp_degree)})
        partitions = ({replica.name: tuple(GroupSpec(f"zero/{member}/{owner}", "optimizer_shard", (owner,))
                      for owner in replica.ranks) for member, replica in enumerate(replicas)} if hsdp else None)
        config = OptimizerConfig(kind="muon", lr=.015, weight_decay=.04, momentum=.8,
                                  ns_steps=3, orthogonal_dtype="float32")
        algorithm = get_optimizer(config)

        def shard_for(name, member):
            width = 8 // tp_degree
            ranges = (tuple((base + member * width, base + (member + 1) * width) for base in (0, 8, 16))
                      if name == "qkv" else ((member * width, (member + 1) * width),))
            return ParameterShard(name, shapes[name], axes[name], ranges)

        def initial_value(name):
            return torch.linspace(-.4, .6, math.prod(shapes[name])).reshape(shapes[name])

        def gradient(name, member, step):
            indices = torch.arange(math.prod(shapes[name]), dtype=torch.float32).reshape(shapes[name])
            return torch.sin(indices * .17 + member * .31 + step * .13) * .2

        declarations, bindings = [], []
        for name in shapes:
            for member in range(tp_degree):
                shard, key = shard_for(name, member), f"{name}/tp/{member}"
                declarations.append(ParameterLayoutSpec(key, shard.local_shape, 0, replicas[member].name,
                    dtype="float32", residency="streamed", state_names=(),
                    owner_rank=None if hsdp else owners[name, member], optimizer_unit=name))
                for data_rank, group in enumerate(tp_groups):
                    bindings.append(OptimizerParameterShard(name, key, tp_degree * data_rank + member, group, shard))
        layout = plan_bucket_layout(declarations, (*replicas, *tp_groups),
            rank_stages=dict.fromkeys(range(world_size), 0), bucket_target_bytes=128,
            topology=ResourceTopology(dict.fromkeys(range(world_size), 0),
                (MemoryDomain("shared", tuple(range(world_size))),)),
            optimizer_parameter_shards=bindings, optimizer_configs=dict.fromkeys(shapes, config),
            optimizer_unit_layouts={name: OptimizerUnitLayout(axes[name], head_dim) for name in shapes},
            optimizer_shard_groups=partitions)
        plan = layout.optimizer_plan
        assert len(plan.tasks) == (2 if fallback else 2 * tp_degree * (2 if hsdp else 1))
        if fallback:
            assert all(not task.local and len(task.shards) == tp_degree for task in plan.tasks)
            assert collective_schedule(plan, 1)
        else:
            assert all(task.local and task.host_rank == task.shards[0].owner_rank for task in plan.tasks)
            assert collective_schedule(plan, 1) == ()
        if not hsdp and not fallback:
            assert all(task.host_rank == owners[task.unit_key, int(task.shards[0].key.rsplit("/", 1)[1])]
                       for task in plan.tasks)
        by_name = {group.name: group for group in (*replicas, *tp_groups, *layout.optimizer_groups)}
        groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world_size, tuple(by_name.values()))),
                                      backend="gloo", warmup=False)
        communicator = Communicator(groups)

        class Objective(nn.Module):
            def __init__(self):
                super().__init__()
                for name in shapes:
                    self.register_parameter(name, nn.Parameter(local_parameter(initial_value(name), shard_for(name, tp_rank))))

            def forward(self, coefficients):
                offset, outputs = 0, []
                for name in shapes:
                    parameter = getattr(self, name)
                    outputs.append((parameter.flatten() * coefficients.narrow(0, offset, parameter.numel())).sum())
                    offset += parameter.numel()
                return torch.stack(outputs).sum()

        module = Objective()
        declare_parameter_sharding(module, ParameterShardingContract(
            tp_groups[dp_rank], tp_rank, tuple(shard_for(name, tp_rank) for name in shapes)))
        names = {name: f"{name}/tp/{tp_rank}" for name in shapes}
        initial = {names[name]: value.detach().clone() for name, value in module.named_parameters()}
        specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.STREAMED, optimizer=config)
                 for key in initial}
        module.to("meta")
        block = FunctionalBlock(module, names, activation_policy="recompute")
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                                         communicator=communicator, max_pinned_bytes=1 << 20)
        expected = {name: initial_value(name) for name in shapes}
        states = {name: [algorithm.initial_state(unit, config) for unit in value.split(head_dim, dim=axes[name])]
                  for name, value in expected.items()}
        assert set(store.optimizer_unit_states) == {task.id for task in plan.tasks if task.host_rank == rank}

        def engine_for(backend):
            result = TrainingEngine(store, (Invocation("objective", block, activation_bytes=1024),), Executor(backend),
                communicator=communicator, parameter_groups={key: replicas[tp_rank].name for key in initial},
                config=EngineConfig(check_finite=True, max_grad_norm=.35, prefetch_depth=1, optimizer_window=1))
            result.register_phase("no_update", behavior=StepBehavior(update_parameters=False))
            return result

        def persistent_snapshot():
            tensors, steps = {}, {}
            for key, entry in store.entries.items():
                tensors[key, "backing"] = entry.backing.detach().clone()
                if entry.master is not None:
                    tensors[key, "master"] = entry.master.detach().clone()
                steps[key] = entry.optimizer_step
            for task_id, state in store.optimizer_unit_states.items():
                for field, value in state.states.items():
                    tensors[task_id, field] = value.detach().clone()
                steps[task_id] = state.optimizer_step
            return tensors, steps

        def assert_unchanged(snapshot, version):
            tensors, steps = persistent_snapshot()
            assert steps == snapshot[1]
            for key, value in tensors.items():
                torch.testing.assert_close(value, snapshot[0][key], rtol=0, atol=0)
            assert all(entry.version == version for entry in store.entries.values())
            assert all(state.version == version for state in store.optimizer_unit_states.values())
            assert not store._optimizer_task_candidates

        with ExitStack() as backends:
            backend = backends.enter_context(TorchBackend("cpu", cpu_workers=2))
            engine, version = engine_for(backend), 0
            guard = (patch.object(communicator, "all_to_all", wraps=communicator.all_to_all) if fallback else
                     patch.object(communicator, "all_to_all",
                                  side_effect=AssertionError("Complete head tasks only require DP communication")))
            with guard as assembly:
                for step in range(2):
                    coefficients = torch.cat([local_parameter(gradient(name, dp_rank, step),
                        shard_for(name, tp_rank)).flatten() for name in shapes])
                    batch = Microbatch(coefficients, torch.zeros(()))
                    if protocol and step == 1:
                        frozen = persistent_snapshot()
                        with patch.object(store, "compute_task",
                                          side_effect=AssertionError("No-update phase executed head math")):
                            engine.train_step([batch], lambda output, target: output - target,
                                loss_scale=1 / dp_size, control_group=dist.group.WORLD, phase="no_update")
                        version += 1
                        assert_unchanged(frozen, version)
                        checkpoint = store.state_dict()
                        invalid = coefficients.clone()
                        invalid[0] = float("nan")
                        try:
                            engine.train_step([Microbatch(invalid, torch.zeros(()))],
                                lambda output, target: output - target, loss_scale=1 / dp_size,
                                control_group=dist.group.WORLD)
                        except (FloatingPointError, RuntimeError) as error:
                            assert "Nonfinite" in str(error), str(error)
                        else:
                            raise AssertionError("Nonfinite local head gradient was accepted")
                        # Drain the failed executor before inspecting persistent
                        # tensors, then recover with the documented fresh backend.
                        try:
                            backend.close()
                        except FloatingPointError as error:
                            assert "Nonfinite" in str(error), str(error)
                        assert_unchanged(frozen, version)
                        store.load_state_dict(checkpoint)
                        backend = backends.enter_context(TorchBackend("cpu", cpu_workers=2))
                        engine = engine_for(backend)
                    gradients = {name: sum(gradient(name, member, step) for member in range(dp_size)) / dp_size
                                 for name in shapes}
                    expected_loss = sum((expected[name] * gradients[name]).sum() for name in shapes)
                    coefficient = min(1., .35 / (math.sqrt(sum(float(value.square().sum()) for value in gradients.values())) + 1e-6))
                    for name in shapes:
                        for index, (unit, grad) in enumerate(zip(expected[name].split(head_dim, dim=axes[name]),
                                                                gradients[name].split(head_dim, dim=axes[name]))):
                            direction, states[name][index] = algorithm.update_direction(
                                grad * coefficient, states[name][index], config, step + 1)
                            algorithm.apply_master_(unit, direction, config)
                    result = engine.train_step([batch], lambda output, target: output - target,
                                              loss_scale=1 / dp_size, control_group=dist.group.WORLD)
                    version += 1
                    actual_loss = torch.tensor(result.local_loss)
                    dist.all_reduce(actual_loss)
                    torch.testing.assert_close(actual_loss, expected_loss, rtol=3e-5, atol=3e-6)
                    for name, key in names.items():
                        entry = store.entries[key]
                        target = local_parameter(expected[name], shard_for(name, tp_rank))
                        torch.testing.assert_close(entry.backing, target, rtol=3e-5, atol=3e-6)
                        if entry.master is not None:
                            torch.testing.assert_close(entry.master, target, rtol=3e-5, atol=3e-6)
                        assert not entry.optimizer_state and entry.version == version
                        if entry.master is not None:
                            assert entry.optimizer_step == step + 1
                    for state in store.optimizer_unit_states.values():
                        assert state.task.host_rank == rank and state.optimizer_step == step + 1
                        assert state.version == version
                        indices = (range(len(states[state.task.unit_key])) if fallback else
                                   [index for start, stop in state.task.shards[0].shard.ranges
                                    for index in range(start // head_dim, stop // head_dim)])
                        expected_momentum = torch.stack([states[state.task.unit_key][index]["momentum"] for index in indices])
                        torch.testing.assert_close(state.states["momentum"], expected_momentum, rtol=3e-5, atol=3e-6)
                    assert not store._optimizer_task_candidates and store.pool.used_bytes == 0
                    # HSDP copies agree only with the same canonical head range;
                    # different TP shards must remain distinct checkpoint units.
                    store.load_state_dict(store.state_dict())
                if fallback:
                    assert assembly.call_count == 2 * len(collective_schedule(plan, 1))
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object certification")
class HeadwiseOptimizerTrainingTests(unittest.TestCase):
    def run_worker(self, world_size, tp_backend="native"):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-headwise-training-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(world_size)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_headwise_optimizer_training", "worker",
                 str(rank), str(world_size), rendezvous, tp_backend],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(world_size)]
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

    def test_headwise_muon_tp_one_matches_independent_heads(self):
        self.run_worker(1)

    def test_headwise_muon_tp_two_matches_independent_heads(self):
        self.run_worker(2)

    def test_headwise_muon_tp_four_matches_independent_heads(self):
        self.run_worker(4)

    def test_headwise_muon_torch_tp_two_matches_independent_heads(self):
        self.run_worker(2, "torch")

    def test_headwise_muon_tp_two_dp_two_uses_actual_zero_owners(self):
        self.run_worker(4, "dp")

    def test_headwise_muon_tp_two_dp_two_hsdp_copies_match(self):
        self.run_worker(4, "hsdp")

    def test_local_heads_skip_updates_reject_nonfinite_and_recover(self):
        self.run_worker(1, "protocol")

    def test_units_crossing_tp_boundary_assemble_before_muon(self):
        self.run_worker(2, "fallback")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        if sys.argv[5] in {"dp", "hsdp", "protocol", "fallback"}:
            _store_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
        else:
            _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
    else:
        unittest.main()

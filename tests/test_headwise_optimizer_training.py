"""Head-wise Muon storage tasks preserve ownership and transaction boundaries.

Direct store fixtures cover DP/HSDP owners, skipped and rejected updates, and
assembly when matrix units cross TP shards, against independent dense updates.
"""
from collections import Counter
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


def _store_worker(rank, world_size, rendezvous, mode, compile_optimizer):
    """Exercise DP ownership, transaction gates and cross-TP unit assembly."""
    import math
    import operator
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, ResourceTopology
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.runtime.backends import compilation as native_compilation
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.compilation.optimizer_tasks import collective_schedule, collective_token
    from tierweave.training.optimizers import OptimizerUnitLayout, eager, get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.policy.step_behavior import StepBehavior
    from tierweave.training.state.layout import ParameterLayoutSpec

    def local_shard(value, shard):
        if shard.axis is None:
            return value
        return torch.cat(tuple(value.narrow(shard.axis, start, stop - start)
                               for start, stop in shard.ranges), dim=shard.axis)

    torch.set_num_threads(1)
    hsdp, fallback, protocol = mode == "hsdp", mode == "fallback", mode == "protocol"
    assert world_size == (2 if fallback else 1 if protocol else 4)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    groups = store = None
    artifact_spies = ExitStack()
    try:
        tp_degree = min(world_size, 2)
        tp_rank, dp_rank, dp_size = rank % tp_degree, rank // tp_degree, world_size // tp_degree
        # The fallback units cross every TP boundary: each rank stores only
        # four rows/columns of each declared eight-row/eight-column unit.
        head_dim = 8 if fallback else 2
        # Two equal-shaped parameters per host, including when whole matrices
        # are assembled by all-to-all and assigned across both TP ranks.
        copies = 4 if fallback else 2
        window = 2 if fallback else 1
        shapes = {f"{kind}{index}": shape for kind, shape in (("qkv", (24, 8)), ("out", (8, 8)))
                  for index in range(copies)}
        axes = {name: 0 if name.startswith("qkv") else 1 for name in shapes}
        replicas = tuple(GroupSpec(f"dp/{member}", "replica", tuple(range(member, world_size, tp_degree)))
                         for member in range(tp_degree))
        tp_groups = tuple(GroupSpec(f"tp/{member}", "tp", tuple(range(tp_degree * member, tp_degree * (member + 1))))
                          for member in range(dp_size))
        # Different parameter owners deliberately cross the two model TP groups.
        dp_owners = {0: (2, 1), 1: (0, 3)} if world_size == 4 else {0: range(tp_degree), 1: range(tp_degree)}
        owners = {(name, member): dp_owners[axes[name]][member]
                  for name in shapes for member in range(tp_degree)}
        partitions = ({replica.name: tuple(GroupSpec(f"zero/{member}/{owner}", "optimizer_shard", (owner,))
                      for owner in replica.ranks) for member, replica in enumerate(replicas)} if hsdp else None)
        config = OptimizerConfig(kind="muon", lr=.015, weight_decay=.04, momentum=.8,
                                  ns_steps=3, orthogonal_dtype="float32")
        algorithm = get_optimizer(config)

        def shard_for(name, member):
            width = 8 // tp_degree
            ranges = (tuple((base + member * width, base + (member + 1) * width) for base in (0, 8, 16))
                      if axes[name] == 0 else ((member * width, (member + 1) * width),))
            return ParameterShard(name, shapes[name], axes[name], ranges)

        def initial_value(name):
            return torch.linspace(-.4, .6, math.prod(shapes[name])).reshape(shapes[name])

        def gradient(name, member, step):
            indices = torch.arange(math.prod(shapes[name]), dtype=torch.float32).reshape(shapes[name])
            return torch.sin(indices * .17 + member * .31 + step * .13 + int(name[-1]) * .47) * .2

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
            optimizer_group_bytes=4 * 24 * 8 * 4,  # Four full QKV tensors in the first assembled group.
            optimizer_shard_groups=partitions)
        plan = layout.optimizer_plan
        assert len(plan.tasks) == len(shapes) * (1 if fallback else tp_degree * (2 if hsdp else 1))
        if fallback:
            assert all(not task.local and len(task.shards) == tp_degree for task in plan.tasks)
            assert len(plan.microgroups) == 2
        else:
            assert all(task.local and task.host_rank == task.shards[0].owner_rank for task in plan.tasks)
            assert collective_schedule(plan, window) == ()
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
                    self.register_parameter(name, nn.Parameter(local_shard(initial_value(name), shard_for(name, tp_rank))))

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
        def create(options):
            return ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                communicator=communicator, max_pinned_bytes=1 << 20, optimizer_compile_options=options,
                optimizer_matrix_batch_bytes=1 << 16)

        exported = artifact_spies.enter_context(patch.object(native_compilation, "compile_artifact",
            wraps=native_compilation.compile_artifact))
        loaded = artifact_spies.enter_context(patch.object(native_compilation, "load_compile_artifact",
            wraps=native_compilation.load_compile_artifact))
        if compile_optimizer and hsdp:
            # These parameters have managed optimizer tasks: setup must compare
            # task hosts, rather than relying only on local entry state copies.
            victim = plan.tasks[-1].host_rank
            try:
                create(None if rank == victim else {"backend": "aot_eager"})
            except ValueError as error:
                assert "computation choices" in str(error), str(error)
            else:
                raise AssertionError("Replicated optimizer tasks accepted different compilation choices")
        compiled_stacks = []

        def observe_graph(graph, inputs):
            # The captured Newton–Schulz products must retain both the task
            # and head dimensions. Record the operand shapes on each execution.
            products = {tuple(node.args[0].meta["example_value"].shape[:-2])
                        for node in graph.graph.nodes if node.op == "call_function" and node.target is operator.matmul}
            stacked = [tuple(node.meta["example_value"].shape) for node in graph.graph.nodes
                       if node.op == "call_function" and node.target is torch.stack]
            def execute(*args):
                compiled_stacks.extend(shape for shape in stacked if shape[:-2] in products)
                return graph(*args)
            return execute

        store = create({"backend": "aot_eager" if hsdp else observe_graph} if compile_optimizer else None)
        source_tasks = {}
        for task in plan.tasks:
            previous = source_tasks.get(task.replica_key)
            if previous is None or (task.copy_index, task.group.ranks) < (previous.copy_index, previous.group.ranks):
                source_tasks[task.replica_key] = task
        source_ranks = {task.host_rank for task in source_tasks.values()}
        expected = {name: initial_value(name) for name in shapes}
        states = {name: [algorithm.initial_state(unit, config) for unit in value.split(head_dim, dim=axes[name])]
                  for name, value in expected.items()}
        assert set(store.optimizer_unit_states) == {task.id for task in plan.tasks if task.host_rank == rank}

        def engine_for(backend):
            result = TrainingEngine(store, (Invocation("objective", block, activation_bytes=1024),), Executor(backend),
                communicator=communicator, parameter_groups={key: replicas[tp_rank].name for key in initial},
                config=EngineConfig(check_finite=True, max_grad_norm=.35, prefetch_depth=1, optimizer_window=window))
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
                compiled_math = artifact_counts = None
                steps = 3 if compile_optimizer and hsdp else 2
                for step in range(steps):
                    coefficients = torch.cat([local_shard(gradient(name, dp_rank, step),
                        shard_for(name, tp_rank)).flatten() for name in shapes])
                    batch = Microbatch(coefficients, torch.zeros(()))
                    if protocol and step == 1:
                        frozen = persistent_snapshot()
                        with patch.object(store, "compute_task", side_effect=AssertionError("No-update math")), \
                             patch.object(store, "compute_task_group", side_effect=AssertionError("No-update math")):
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
                    compiled_stacks.clear()
                    with patch.object(eager, "_write_batch", wraps=eager._write_batch) as batches:
                        result = engine.train_step([batch], lambda output, target: output - target,
                                                  loss_scale=1 / dp_size, control_group=dist.group.WORLD)
                    actual_batches = sorted((len(items), tuple(items[0][0][0].shape))
                                            for (items, _, _), _ in batches.call_args_list)
                    if hsdp:
                        assert actual_batches == [], actual_batches
                    else:
                        # Both QKV and output head axes are present. Each input
                        # to a stack must already contain every local or gathered head.
                        expected_batches = []
                        for group in plan.microgroups:
                            hosted = Counter(task.math_shape for task in group.tasks if task.host_rank == rank)
                            expected_batches.extend((count, shape) for shape, count in hosted.items() if count > 1)
                        if compile_optimizer:
                            # One gradient stack and one momentum stack per batch.
                            assert sorted(compiled_stacks) == sorted(
                                (count, *shape) for count, shape in expected_batches for _ in range(2)), (
                                    rank, compiled_stacks, expected_batches)
                            assert not actual_batches
                        else:
                            assert expected_batches and actual_batches == sorted(expected_batches), (
                                rank, actual_batches, expected_batches)
                    version += 1
                    actual_loss = torch.tensor(result.local_loss)
                    dist.all_reduce(actual_loss)
                    torch.testing.assert_close(actual_loss, expected_loss, rtol=3e-5, atol=3e-6)
                    for name, key in names.items():
                        entry = store.entries[key]
                        target = local_shard(expected[name], shard_for(name, tp_rank))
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
                    if hsdp:
                        store.check_replicas()
                    if compile_optimizer and hsdp:
                        prepared = {key: id(value[1]) for key, value in store._compiled_optimizer_math.items()}
                        assert set(prepared) == {(("task", task_id), "update")
                                                 for task_id in store.optimizer_unit_states}
                        assert all(key[0] in store._replicated_optimizer_boundaries for key in prepared)
                        if compiled_math is not None:
                            assert prepared == compiled_math
                        counts = exported.call_count, loaded.call_count
                        assert (counts[0] > 0) == (rank in source_ranks)
                        assert counts[1] > 0
                        if artifact_counts is not None:
                            assert counts == artifact_counts
                        compiled_math = prepared
                        artifact_counts = counts
                    else:
                        assert exported.call_count == loaded.call_count == 0
                if fallback:
                    expected_order = [collective_token(group, phase) for group, phase in collective_schedule(plan, window)]
                    actual_order = [call.args[0].task_id.split("/", 1)[1] for call in assembly.call_args_list]
                    assert actual_order == expected_order * 2, actual_order
                if hsdp:
                    task = plan.tasks[-1]
                    previous = None
                    if rank == task.host_rank:
                        momentum = store.optimizer_unit_states[task.id].states["momentum"]
                        previous = momentum.clone()
                        value = momentum.flatten()
                        value[0] = torch.nextafter(value[0], value.new_tensor(float("inf")))
                    try:
                        store.check_replicas()
                    except ValueError as error:
                        assert "optimizer task replicas disagree" in str(error), str(error)
                    else:
                        raise AssertionError("Replica audit missed divergent managed optimizer state")
                    if previous is not None:
                        momentum.copy_(previous)
                    store.check_replicas()
    finally:
        if store is not None:
            store.close()
        if groups is not None:
            groups.close()
        artifact_spies.close()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object certification")
class HeadwiseOptimizerTrainingTests(unittest.TestCase):
    def run_worker(self, world_size, mode, *, compile_optimizer=False):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-headwise-training-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(world_size)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_headwise_optimizer_training", "worker",
                 str(rank), str(world_size), rendezvous, mode, str(int(compile_optimizer))],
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


    def test_headwise_muon_tp_two_dp_two_uses_actual_zero_owners(self):
        self.run_worker(4, "dp")

    def test_headwise_muon_tp_two_dp_two_hsdp_copies_match(self):
        self.run_worker(4, "hsdp")

    def test_compiled_hsdp_muon_checks_only_corresponding_head_replicas(self):
        from tierweave.runtime.backends.compilation import require_compile_artifact_support

        try:
            require_compile_artifact_support()
        except RuntimeError as error:
            self.skipTest(str(error))
        self.run_worker(4, "hsdp", compile_optimizer=True)

    def test_local_heads_skip_updates_reject_nonfinite_and_recover(self):
        self.run_worker(1, "protocol")

    def test_units_crossing_tp_boundary_assemble_before_muon(self):
        self.run_worker(2, "fallback")

    def test_compiled_muon_stacks_complete_local_heads_at_zero_owners(self):
        self.run_worker(4, "dp", compile_optimizer=True)

    def test_compiled_muon_stacks_complete_heads_after_all_to_all(self):
        self.run_worker(2, "fallback", compile_optimizer=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _store_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], bool(int(sys.argv[6])))
    else:
        unittest.main()

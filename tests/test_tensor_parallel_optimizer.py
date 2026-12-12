"""Complete-unit optimizer math over real TP/DP shards and Gloo transports."""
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


def _worker(rank, world_size, rendezvous, hsdp=False):
    import faulthandler
    import torch
    import torch.distributed as dist
    from torch import nn
    from tierweave.core import GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, ResourceTopology
    from tierweave.core.parameter_sharding import ParameterShard, ParameterShardingContract, declare_parameter_sharding
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.optimizers.distributed import OptimizerParameterShard
    from tierweave.training.planning.buckets import plan_bucket_layout
    from tierweave.training.policy.step_behavior import StepBehavior
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tests.test_optimizer_task_protocol import _FactoredOptimizer

    torch.set_num_threads(1)
    faulthandler.dump_traceback_later(40, repeat=True)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world_size,
                            timeout=timedelta(seconds=60))
    tp_rank, dp_rank, dp_size = rank % 2, rank // 2, world_size // 2
    assert not hsdp or world_size == 4
    shapes = {"row": (6, 4), "column": (4, 6), "qkv": (12, 4)}
    configs = {
        "row": OptimizerConfig(kind="muon", lr=.015, weight_decay=.04, momentum=.8,
                               ns_steps=2, orthogonal_dtype="float32"),
        "column": OptimizerConfig(kind="adamw", lr=.012, weight_decay=.03, beta1=.8, beta2=.95),
        "qkv": OptimizerConfig(kind=_FactoredOptimizer.kind, lr=.008, weight_decay=.02),
    }
    implementations = {key: get_optimizer(config) for key, config in configs.items()}
    replicas = tuple(GroupSpec(f"replica/tp{member}", "replica", tuple(range(member, world_size, 2)))
                     for member in range(2))
    tp_groups = tuple(GroupSpec(f"tp/dp{member}", "tp", (2 * member, 2 * member + 1))
                      for member in range(dp_size))
    topology = ResourceTopology(dict.fromkeys(range(world_size), 0),
                                (MemoryDomain("shared", tuple(range(world_size))),))
    optimizer_partitions = ({replica.name: tuple(
        GroupSpec(f"optimizer/tp{member}/dp{index}", "optimizer_shard", (owner,))
        for index, owner in enumerate(replica.ranks)) for member, replica in enumerate(replicas)}
        if hsdp else None)

    def shard_for(name, member):
        if name == "column":
            return ParameterShard(name, shapes[name], 1, ((member * 3, member * 3 + 3),))
        if name == "row":
            return ParameterShard(name, shapes[name], 0, ((member * 3, member * 3 + 3),))
        return ParameterShard(name, shapes[name], 0,
                              tuple((offset + member * 2, offset + member * 2 + 2)
                                    for offset in (0, 4, 8)))

    def local(value, shard):
        return torch.cat([value.narrow(shard.axis, start, stop - start)
                          for start, stop in shard.ranges], dim=shard.axis).contiguous()

    def initial_value(name):
        return torch.linspace(-.4, .6, math.prod(shapes[name])).reshape(shapes[name])

    def gradient(name, member, step, microbatch):
        # Every DP rank contributes a distinct gradient. TP only partitions it.
        values = torch.arange(math.prod(shapes[name]), dtype=torch.float32).reshape(shapes[name])
        return torch.sin(values * .17 + member * .31 + step * .13 + microbatch * .23) * .2

    def batches(step, *, nonfinite=False):
        result = []
        for index in range(2):
            coefficients = torch.cat([local(gradient(name, dp_rank, step, index),
                                             shard_for(name, tp_rank)).flatten() for name in shapes])
            if nonfinite and rank == 0 and index == 0:
                coefficients[0] = float("nan")
            result.append(Microbatch(coefficients, torch.zeros(())))
        return tuple(result)

    class LinearObjective(nn.Module):
        def __init__(self):
            super().__init__()
            for name in shapes:
                self.register_parameter(name, nn.Parameter(local(initial_value(name), shard_for(name, tp_rank))))

        def forward(self, coefficients):
            offset, values = 0, []
            for name in shapes:
                parameter = getattr(self, name)
                count = parameter.numel()
                values.append((parameter.flatten() * coefficients.narrow(0, offset, count)).sum())
                offset += count
            return torch.stack(values).sum()

    def loss(output, target):
        return output - target

    cases = (("streamed", "cpu", "device", "recompute"),
             ("resident", "device", "cpu", "retain")) if world_size == 2 else (
             ("streamed", "cpu", "cpu", "recompute"),
             ("streamed", "cpu", "device", "retain", "cpu"))
    try:
        for case, (residency, state_where, gradient_where, activation, *route) in enumerate(cases):
            reduction = route[0] if route else None
            print(f"rank={rank} case={case} preparing", flush=True)
            declarations = []
            bindings = []
            for name in shapes:
                for member in range(2):
                    shard = shard_for(name, member)
                    key = f"{name}/tp/{member}"
                    declarations.append(ParameterLayoutSpec(
                        key, shard.local_shape, 0, replicas[member].name, dtype="float32",
                        residency=residency, state_names=(), owner_rank=None if hsdp else member,
                        gradient_residency=gradient_where, master_weight_residency=state_where,
                        optimizer_state_residency=state_where, optimizer_unit=name,
                        gradient_reduction_device=reduction,
                    ))
                    for data_rank, group in enumerate(tp_groups):
                        bindings.append(OptimizerParameterShard(name, key, 2 * data_rank + member, group, shard))
            layout = plan_bucket_layout(
                declarations, (*replicas, *tp_groups), rank_stages=dict.fromkeys(range(world_size), 0),
                topology=topology, bucket_target_bytes=128,
                optimizer_parameter_shards=tuple(bindings), optimizer_configs=configs,
                optimizer_group_bytes=1 << 16, optimizer_shard_groups=optimizer_partitions,
            )
            assert len(layout.optimizer_plan.tasks) == len(shapes) * (2 if hsdp else 1)
            assert {task.host_rank for task in layout.optimizer_plan.tasks} == set(range(4 if hsdp else 2))
            assert all(task.math_plan.parameter_shape == shapes[task.unit_key]
                       for task in layout.optimizer_plan.tasks)
            groups_by_name = {group.name: group for group in (*replicas, *tp_groups, *layout.optimizer_groups)}
            groups = ProcessGroups.create(ParallelTopology(GroupRegistry(world_size, tuple(groups_by_name.values()))),
                                          backend="gloo", warmup=False)
            communicator = Communicator(groups)
            module = LinearObjective()
            declare_parameter_sharding(module, ParameterShardingContract(
                tp_groups[dp_rank], tp_rank, tuple(shard_for(name, tp_rank) for name in shapes)))
            names = {name: f"{name}/tp/{tp_rank}" for name in shapes}
            initial = {names[name]: parameter.detach().clone() for name, parameter in module.named_parameters()}
            specs = {names[name]: ParameterSpec(
                names[name], dtype="float32", residency=Residency(residency), optimizer=configs[name],
                gradient_residency=gradient_where, master_weight_residency=state_where,
                optimizer_state_residency=state_where, gradient_reduction_device=reduction,
            ) for name in shapes}
            module.to("meta")
            block = FunctionalBlock(module, names, activation_policy=activation)
            store = None
            try:
                store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                                                  communicator=communicator, max_pinned_bytes=1 << 20)
                expected = {name: initial_value(name) for name in shapes}
                expected_states = {name: implementations[name].initial_state(expected[name], configs[name])
                                   for name in shapes}
                host_ids = {task.id for task in layout.optimizer_plan.tasks if task.host_rank == rank}
                assert set(store.optimizer_unit_states) == host_ids
                assert all(not entry.optimizer_state for entry in store.entries.values())
                state_pointers = {task_id: {name: value.data_ptr() for name, value in state.states.items()}
                                  for task_id, state in store.optimizer_unit_states.items()}
                max_norm, update_count = .35, 0

                def reference(step, enabled):
                    nonlocal update_count
                    gradients = {name: sum(gradient(name, member, step, mb)
                                           for member in range(dp_size) for mb in range(2)) / (dp_size * 2)
                                 for name in shapes}
                    value = sum((expected[name] * gradients[name]).sum() for name in shapes)
                    if enabled:
                        norm = math.sqrt(sum(float(tensor.square().sum()) for tensor in gradients.values()))
                        coefficient = min(1., max_norm / (norm + 1e-6))
                        update_count += 1
                        for name in shapes:
                            direction, expected_states[name] = implementations[name].update_direction(
                                gradients[name] * coefficient, expected_states[name], configs[name], update_count)
                            implementations[name].apply_master_(expected[name], direction, configs[name])
                    return value, gradients

                def assert_state(version, gradients=None):
                    for name, key in names.items():
                        entry = store.entries[key]
                        target = local(expected[name], shard_for(name, tp_rank))
                        torch.testing.assert_close(entry.backing, target, rtol=3e-5, atol=3e-6)
                        if entry.master is not None:
                            torch.testing.assert_close(entry.master, target, rtol=3e-5, atol=3e-6)
                            assert entry.optimizer_step == update_count
                            if gradients is not None:
                                torch.testing.assert_close(store.optimizer_gradient(entry.spec.key) if route else entry.gradient,
                                    local(gradients[name], shard_for(name, tp_rank)), rtol=3e-5, atol=3e-6)
                        assert entry.version == version and entry.active_leases == 0
                        assert not entry.optimizer_state
                    for task_id, state in store.optimizer_unit_states.items():
                        assert state.version == version and state.optimizer_step == update_count
                        for name, value in state.states.items():
                            torch.testing.assert_close(value, expected_states[state.task.unit_key][name],
                                                       rtol=3e-5, atol=3e-6)
                            assert value.data_ptr() == state_pointers[task_id][name]
                    assert not store._optimizer_task_candidates
                    assert store.pool.active_leases == 0
                    assert store.weights.device_pool.active_leases == 0
                    if hsdp:
                        # Both complete-unit copies must receive the same global
                        # gradient and clipping factor, independent of ownership.
                        packets = [None] * world_size
                        packet = {state.task.unit_key: (state.task.copy_index,
                                  {name: value.detach().cpu().clone() for name, value in state.states.items()})
                                  for state in store.optimizer_unit_states.values()}
                        dist.all_gather_object(packets, packet)
                        for name in shapes:
                            copies = [packet[name] for packet in packets if name in packet]
                            assert len(copies) == 2 and {copy[0] for copy in copies} == {0, 1}
                            for field in copies[0][1]:
                                torch.testing.assert_close(copies[0][1][field], copies[1][1][field],
                                                           rtol=0, atol=0)

                with TorchBackend("cpu", cpu_workers=2) as backend:
                    def engine_for_store(execution_backend):
                        engine = TrainingEngine(store, (Invocation("objective", block, activation_bytes=1024),), Executor(execution_backend),
                            communicator=communicator,
                            parameter_groups={key: replicas[tp_rank].name for key in initial},
                            config=EngineConfig(check_finite=True, max_grad_norm=max_norm,
                                                prefetch_depth=1, optimizer_window=1, max_retained_bytes=1 << 16))
                        engine.register_phase("no_update", behavior=StepBehavior(update_parameters=False))
                        return engine

                    engine = engine_for_store(backend)
                    for epoch, enabled in enumerate((True, False, True, True)):
                        expected_loss, gradients = reference(epoch, enabled)
                        with ExitStack() as guards:
                            if epoch >= 2:
                                guards.enter_context(patch.object(engine, "_compile_step",
                                    side_effect=AssertionError("Warm optimizer step rebuilt its graph")))
                            if not enabled:
                                guards.enter_context(patch.object(store, "compute_task",
                                    side_effect=AssertionError("No-update phase executed optimizer math")))
                            result = engine.train_step(batches(epoch), loss, loss_scale=1 / (2 * dp_size),
                                control_group=dist.group.WORLD, phase="default" if enabled else "no_update")
                        actual_loss = torch.tensor(result.local_loss)
                        dist.all_reduce(actual_loss)
                        torch.testing.assert_close(actual_loss, expected_loss, rtol=3e-5, atol=3e-6)
                        assert_state(epoch + 1, gradients)
                        if epoch == 2:
                            checkpoint = store.state_dict()
                            assert checkpoint["format_version"] == 3
                            assert set(checkpoint["parameters"]) == set(initial)
                            store.load_state_dict(checkpoint)
                            assert_state(epoch + 1)
                            if hsdp:
                                corrupted = deepcopy(checkpoint)
                                victim = next(task for task in layout.optimizer_plan.tasks
                                              if task.unit_key == "qkv" and task.copy_index == 1)
                                if rank == victim.host_rank:
                                    corrupted["optimizer_tasks"][victim.id]["states"]["count"].add_(1)
                                try:
                                    store.load_state_dict(corrupted)
                                except ValueError as error:
                                    assert "optimizer task replicas disagree" in str(error), str(error)
                                else:
                                    raise AssertionError("Checkpoint accepted a damaged optimizer state copy")
                                # Collective validation rejects before any rank
                                # changes parameters, state, counters or pointers.
                                assert_state(epoch + 1)
                        print(f"rank={rank} case={case} epoch={epoch} verified", flush=True)

                    # A rejected global finite gate must leave both local masters
                    # and remote-host state unchanged. Restore and build a healthy
                    # engine to prove the subsequent gradient epoch is usable.
                    checkpoint = store.state_dict()
                    try:
                        engine.train_step(batches(4, nonfinite=True), loss,
                                          loss_scale=1 / (2 * dp_size), control_group=dist.group.WORLD)
                    except (FloatingPointError, RuntimeError) as error:
                        assert "Nonfinite" in str(error), str(error)
                    else:
                        raise AssertionError("Nonfinite TP gradient was accepted")
                    # Failed completions stay owned by their backend until it
                    # drains. Recovery must use a fresh backend as well as engine.
                    try:
                        backend.close()
                    except FloatingPointError as error:
                        assert "Nonfinite" in str(error), str(error)
                    assert_state(4)
                    store.load_state_dict(checkpoint)
                    with TorchBackend("cpu", cpu_workers=2) as recovered_backend:
                        engine = engine_for_store(recovered_backend)
                        reference(4, True)
                        engine.train_step(batches(4), loss, loss_scale=1 / (2 * dp_size),
                                          control_group=dist.group.WORLD)
                    assert_state(5)
                    dist.barrier()
            finally:
                if store is not None:
                    store.close()
                groups.close()
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy; no dependencies are installed")
class TensorParallelOptimizerTests(unittest.TestCase):
    def run_world(self, world_size, *, hsdp=False):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-optimizer-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(world_size)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tensor_parallel_optimizer", "worker",
                 str(rank), str(world_size), rendezvous, "hsdp" if hsdp else "single"],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(world_size)]
            try:
                deadline = time.monotonic() + 150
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

    def test_two_rank_hosts_match_complete_optimizer_units(self):
        self.run_world(2)

    def test_four_rank_dp_reduction_precedes_tp_optimizer_assembly(self):
        self.run_world(4)

    def test_four_rank_hsdp_copies_share_global_norm_and_validate_checkpoint(self):
        self.run_world(4, hsdp=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], len(sys.argv) > 5 and sys.argv[5] == "hsdp")
    else:
        unittest.main()

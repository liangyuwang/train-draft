"""Real four-rank optimizer replicas, shared CPU gradients and checkpoint fences."""
from copy import deepcopy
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


def _worker(rank, rendezvous):
    import faulthandler
    faulthandler.dump_traceback_later(30, repeat=True)
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, ResourceTopology
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import (
        EngineConfig, Invocation, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine,
    )
    from tierweave.training.adapters import FunctionalBlock, gpt_invocations
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tierweave.training.optimizers import get_optimizer
    import tierweave.training.optimizers.eager as eager_math
    from tierweave.training.planning import plan_bucket_layout

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    replica = GroupSpec("replicas", "replica", (0, 1, 2, 3))
    # One selected shared arena domain intentionally crosses every optimizer
    # partition. Planning must refine it, without altering the topology input.
    topology = ResourceTopology(dict.fromkeys(range(4), 0), (MemoryDomain("shared", (0, 1, 2, 3)),))

    def model(*, square=False, tied=False):
        torch.manual_seed(207)
        if tied:
            shared = torch.nn.Linear(2, 2, bias=False)
            return torch.nn.Sequential(shared, torch.nn.Linear(2, 2, bias=False), shared)
        if square:
            return torch.nn.Sequential(*(torch.nn.Linear(2, 2, bias=False) for _ in range(4)))
        return torch.nn.Sequential(torch.nn.Linear(2, 3, bias=False), torch.nn.Linear(3, 2, bias=False))

    def batch(member, step):
        value = torch.tensor([[0.2, 0.7], [0.4, -0.3]]) + member * 0.3 + step * 0.1
        return value, value.flip(-1) * 0.6

    def loss(output, target):
        return (output - target).square().sum()

    @torch.no_grad()
    def tied_adamw_step(reference, states, step):
        # Count each logical gradient once, after both uses of the shared
        # weight. Keep the expected policy independent of the store's configs.
        norm = sum(p.grad.double().square().sum().item() for p in reference.parameters()) ** 0.5
        coefficient = min(1.0, 0.15 / (norm + 1e-6))
        assert 0 < coefficient < 1
        for key, decay in (("0.weight", 0.0), ("1.weight", 0.03)):
            weight = reference.get_parameter(key)
            gradient = weight.grad * coefficient
            first = states[key]["first_moment"].mul_(0.9).add_(gradient, alpha=0.1)
            second = states[key]["second_moment"].mul_(0.999).add_(gradient.square(), alpha=0.001)
            direction = (first / (1 - 0.9 ** step)) / ((second / (1 - 0.999 ** step)).sqrt() + 1e-8)
            weight.mul_(1 - 0.012 * decay).add_(direction, alpha=-0.012)
        return coefficient

    cases = (
        ("device", "cpu", "streamed", "adamw", ((0, 1), (2, 3))),
        ("cpu", "cpu", "streamed", "adamw", ((0, 2), (1, 3))),
        ("device", "device", "resident", "muon", ((0, 1), (2, 3))),
        ("cpu", "device", "resident", "adamw", ((0,), (1,), (2,), (3,))),
        ("device", "cpu", "streamed", "adamw", ((0,), (1, 2, 3))),
        ("device", "device", "resident", "adamw", ((0,), (1,), (2,), (3,))),
        ("device", "cpu", "resident", "muon", ((0, 1, 2, 3),)),
        ("device", "cpu", "streamed", "adamw", ((0,), (1,), (2,), (3,))),
        ("device", "cpu", "streamed", "adamw", ((0, 1, 2, 3),)),
        ("cpu", "cpu", "streamed", "mixed", ((0,), (1,), (2,), (3,))),
        ("cpu", "cpu", "streamed", "mixed", ((0, 1, 2, 3),)),
        ("device", "cpu", "resident", "mixed", ((0,), (1,), (2,), (3,)), "cpu"),
        ("device", "cpu", "streamed", "mixed", ((0, 1, 2, 3),), "cpu"),
        ("device", "cpu", "streamed", "mixed", ((0, 2), (1, 3)), "cpu"),
        ("device", "cpu", "resident", "mixed", ((0, 2), (1, 3)), "both_routes"),
        ("device", "device", "resident", "tied_adamw", ((0, 1), (2, 3))),
    )
    try:
        for case, (gradient_where, state_where, residency, algorithm, partitions, *route) in enumerate(cases):
            reduction = route[0] if route else None
            print(f"rank={rank} case={case} setup", flush=True)
            batched_muon = len(partitions) == 1 and algorithm == "muon"
            square = batched_muon or algorithm == "mixed"
            tied = algorithm == "tied_adamw"
            module = model(square=square, tied=tied)
            reference = deepcopy(module)
            initial = {key: value.detach().clone() for key, value in module.named_parameters()}
            if tied:
                configs = {"0.weight": OptimizerConfig(kind="adamw", lr=0.012, weight_decay=0.0),
                           "1.weight": OptimizerConfig(kind="adamw", lr=0.012, weight_decay=0.03)}
            else:
                kinds = ("adamw", "muon") if algorithm == "mixed" else (algorithm,)
                configs = {key: OptimizerConfig(kind=kinds[i % len(kinds)], lr=0.012, weight_decay=0.03,
                                                orthogonal_dtype="float32") for i, key in enumerate(initial)}
            routes = {key: ("cpu" if i < 2 else "device") if reduction == "both_routes" else reduction
                      for i, key in enumerate(initial)}
            declarations = tuple(ParameterLayoutSpec(
                key, tuple(value.shape), 0, replica.name, dtype="float32", residency=residency,
                state_names=get_optimizer(configs[key]).plan(value.shape, configs[key]).state_names,
                gradient_residency=gradient_where, master_weight_residency=state_where,
                optimizer_state_residency=state_where, gradient_reduction_device=routes[key],
            ) for key, value in initial.items())
            subgroups = tuple(GroupSpec(f"optimizer/shard{index}", "optimizer_shard", ranks)
                             for index, ranks in enumerate(partitions))
            layout = plan_bucket_layout(
                declarations, (replica,), rank_stages=dict.fromkeys(range(4), 0),
                bucket_target_bytes=32 if square else 24, topology=topology,
                optimizer_shard_groups={replica.name: subgroups},
            )
            parallel = ParallelTopology(GroupRegistry(4, (replica, *layout.optimizer_groups)))
            groups = ProcessGroups.create(parallel, backend="gloo", warmup=False)
            communicator = Communicator(groups)
            specs = {key: ParameterSpec(
                key, dtype="float32", residency=Residency(residency), optimizer=configs[key],
                gradient_residency=gradient_where, master_weight_residency=state_where,
                optimizer_state_residency=state_where, gradient_reduction_device=routes[key],
            ) for key in initial}
            store = None
            try:
                if case == 0:
                    bad_initial = {key: value.clone() for key, value in initial.items()}
                    if rank == 3:
                        bad_initial["0.weight"].add_(1)
                    try:
                        ParameterStore.from_plan(layout, specs, bad_initial, device="cpu", rank=rank,
                                                 communicator=communicator)
                    except ValueError as error:
                        assert "initial values or recipe" in str(error), str(error)
                    else:
                        raise AssertionError("Divergent initial optimizer replicas were accepted")
                    implementation = get_optimizer(configs["0.weight"])
                    initialize = type(implementation).initialize_state_

                    def divergent(optimizer, master, state, settings):
                        initialize(optimizer, master, state, settings)
                        next(iter(state.values())).add_(rank)

                    with patch.object(type(implementation), "initialize_state_", divergent):
                        try:
                            ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                                                     communicator=communicator)
                        except ValueError as error:
                            assert "Initialized optimizer state replicas disagree" in str(error), str(error)
                        else:
                            raise AssertionError("Divergent optimizer initialization was accepted")
                if algorithm == "adamw" and state_where == "cpu" and all(len(group) == 1 for group in partitions):
                    with patch("tierweave.training.optimizers.adamw.has_fused_cpu_adamw", return_value=rank != 3):
                        try:
                            ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                                                     communicator=communicator)
                        except ValueError as error:
                            assert "Replicated optimizer computation choices disagree" in str(error), str(error)
                        else:
                            raise AssertionError("DDP owners with different CPU AdamW kernels were accepted")
                store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                    communicator=communicator, optimizer_matrix_batch_bytes=4096 if square else 0)
                print(f"rank={rank} case={case} allocated", flush=True)
                for key, entry in store.entries.items():
                    bucket = layout.bucket_for_parameter(key)
                    assert all(len(set(group).intersection(bucket.owner_ranks)) == 1 for group in partitions)
                    assert bucket.optimizer_group_for(rank) == next(group for group in subgroups if rank in group.ranks)
                    assert (entry.master is not None) == (rank in bucket.owner_ranks)
                    assert entry.spec.owner_rank == bucket.owner_for(rank)
                    assert tuple(entry.backing.shape) == tuple(initial[key].shape)
                if gradient_where == "cpu":
                    for hierarchy in layout.hierarchies:
                        assert all(any(set(local.ranks) <= set(shard.ranks) for shard in subgroups)
                                   for local in hierarchy.local_groups)
                if tied:
                    # Separate invocations exercise last-contribution tracking across a shared key.
                    calls = tuple(Invocation(f"layer{i}", FunctionalBlock(module[i], {"weight": key}))
                                  for i, key in enumerate(("0.weight", "1.weight", "0.weight")))
                    states = {key: {name: torch.zeros_like(value) for name in ("first_moment", "second_moment")}
                              for key, value in initial.items()}
                else:
                    calls = gpt_invocations(module, activation_policy="retain" if case % 2 else "recompute")
                    states = {key: get_optimizer(configs[key]).initial_state(value, configs[key])
                              for key, value in reference.named_parameters()}
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    engine = TrainingEngine(
                        store, calls,
                        Executor(backend), communicator=communicator,
                        config=EngineConfig(max_grad_norm=0.15, coalescing_mode=("off", "safe", "ready")[case % 3],
                                            **({"grad_transfer_window": 1} if reduction else {})),
                    )
                    for step in range(2):
                        reference.zero_grad(set_to_none=True)
                        samples = (2 * step, 2 * step + 1) if tied else (step,) * (2 if reduction else 1)
                        inputs = [[batch(member, sample) for sample in samples] for member in range(4)]
                        microbatches = [Microbatch(*pair) for pair in inputs[rank]]
                        losses = (loss(reference(x), y) for local in inputs for x, y in local)
                        expected_loss = sum(losses) / (4 * len(samples))
                        expected_loss.backward()
                        expected_grads = {key: p.grad.clone() for key, p in reference.named_parameters()}
                        if tied:
                            coefficient = tied_adamw_step(reference, states, step + 1)
                        else:
                            torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.15)
                            for key, value in reference.named_parameters():
                                config = configs[key]
                                implementation = get_optimizer(config)
                                direction, states[key] = implementation.update_direction(
                                    value.grad, states[key], config, step + 1)
                                implementation.apply_master_(value, direction, config)
                        print(f"rank={rank} case={case} step={step} training", flush=True)
                        with ExitStack() as observed:
                            staged = observed.enter_context(patch.object(store, "stage_gradient_reduction",
                                wraps=store.stage_gradient_reduction))
                            copied = observed.enter_context(patch.object(store, "copy_cpu_adamw_gradients",
                                wraps=store.copy_cpu_adamw_gradients))
                            fused = observed.enter_context(patch.object(torch, "_fused_adamw_",
                                wraps=torch._fused_adamw_))
                            if batched_muon:
                                math = observed.enter_context(patch.object(
                                    eager_math, "_write_batch", wraps=eager_math._write_batch))
                            if tied:
                                updates = observed.enter_context(patch.object(store, "stage_component_update",
                                    wraps=store.stage_component_update))
                                certify = observed.enter_context(patch.object(engine, "_certify_pipeline",
                                    wraps=engine._certify_pipeline))
                            result = engine.train_step(microbatches, loss, loss_scale=0.25 / len(microbatches),
                                                       control_group=dist.group.WORLD)
                            assert result.version == engine.version == step + 1
                            owned = [b for b in layout.buckets if rank in b.owner_ranks]
                            if tied:
                                assert certify.call_count == (1 if step == 0 else 0)
                                updated_ids = sorted(call.args[0] for call in updates.call_args_list)
                                assert updated_ids == sorted(b.id for b in owned)
                                for call in updates.call_args_list:
                                    torch.testing.assert_close(call.args[1], coefficient, rtol=2e-5, atol=1e-7)
                            staged_ids = sorted(call.args[0] for call in staged.call_args_list)
                            assert staged_ids == sorted(b.id for b in layout.buckets if b.host_gradient_reduction)
                            fused_buckets = [b for b in owned if state_where == "cpu"
                                             and any(configs[key].kind == "adamw" for key in b.keys)]
                            fused_sizes = [len(call.args[0]) for call in fused.call_args_list]
                            adamw_keys = [key for b in fused_buckets for key in b.keys if configs[key].kind == "adamw"]
                            assert sum(fused_sizes) == len(adamw_keys), (rank, case, fused_sizes)
                            if algorithm == "mixed" and len(partitions) == 4:
                                assert fused_sizes == [2], (rank, fused_sizes)
                            expected_copies = [b.id for b in fused_buckets if b.effective_gradient_reduction_device == "device"]
                            copies = [getattr(call.args[0], "id", call.args[0]) for call in copied.call_args_list]
                            assert sorted(copies) == sorted(expected_copies), (rank, case, copies)
                            if batched_muon:
                                batches = [len(args[0]) for args, _ in math.call_args_list]
                                assert batches == [2] * len(owned), (rank, batches)
                        assert engine.coalescing_policy["selected"] == "off"
                        assert engine.coalescing_policy["batches"] == 0
                        print(f"rank={rank} case={case} step={step} trained", flush=True)
                        actual_loss = torch.tensor(result.local_loss)
                        dist.all_reduce(actual_loss)
                        torch.testing.assert_close(actual_loss, expected_loss.detach(), rtol=2e-5, atol=2e-6)
                        for key, expected in reference.named_parameters():
                            entry = store.entries[key]
                            if layout.bucket_for_parameter(key).device_publication:
                                # Every replica keeps its actual compute value
                                # current; the last snapshot's host mirror stays
                                # stale until the next explicit checkpoint.
                                assert entry.weight.backing_version == step
                                torch.testing.assert_close(entry.gpu_weight, expected, rtol=3e-5, atol=3e-6)
                            else:
                                torch.testing.assert_close(entry.backing, expected, rtol=3e-5, atol=3e-6)
                            if entry.master is not None:
                                assert entry.master_version == entry.optimizer_step == step + 1
                                torch.testing.assert_close(store.optimizer_gradient(key), expected_grads[key])
                                torch.testing.assert_close(entry.master, expected, rtol=3e-5, atol=3e-6)
                                for name, expected_state in states[key].items():
                                    torch.testing.assert_close(entry.optimizer_state[name], expected_state,
                                                               rtol=3e-5, atol=1e-9 if tied else 3e-6)
                            assert entry.version == step + 1 and entry.active_leases == 0
                        checkpoint = store.state_dict()
                        assert checkpoint["format_version"] == 2
                        for key, expected in reference.named_parameters():
                            assert store.entries[key].weight.backing_version == step + 1
                            torch.testing.assert_close(checkpoint["parameters"][key]["backing"], expected,
                                                       rtol=3e-5, atol=3e-6)
                        store.load_state_dict(checkpoint)
                        print(f"rank={rank} case={case} step={step} restored", flush=True)
                        if step == 0 and len(partitions) > 1:
                            corrupted = deepcopy(checkpoint)
                            bucket = layout.bucket_for_parameter("0.weight")
                            if rank == bucket.owner_ranks[-1]:
                                state = next(iter(corrupted["parameters"]["0.weight"]["optimizer_state"].values()))
                                state.add_(1)
                            try:
                                store.load_state_dict(corrupted)
                            except ValueError as error:
                                assert "state replicas disagree" in str(error), str(error)
                            else:
                                raise AssertionError("Divergent checkpoint state replicas were accepted")
                            # A rejected collective restore cannot partially alter any owner.
                            for key, entry in store.entries.items():
                                for name, state in entry.optimizer_state.items():
                                    torch.testing.assert_close(state, checkpoint["parameters"][key]["optimizer_state"][name])
                            if case == 0:
                                topology_changed = deepcopy(checkpoint)
                                if rank == 0:
                                    topology_changed["optimizer_ownership"] = {}
                                try:
                                    store.load_state_dict(topology_changed)
                                except ValueError as error:
                                    assert "shard groups or owners changed" in str(error), str(error)
                                else:
                                    raise AssertionError("Checkpoint accepted changed optimizer groups")
                        assert store.pool.active_leases == 0
            finally:
                if store is not None:
                    store.close()
                groups.close()
    finally:
        faulthandler.cancel_dump_traceback_later()
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy for distributed certification")
class OptimizerShardingTrainingTests(unittest.TestCase):
    def test_four_rank_training_and_collective_checkpoint_consistency(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-optimizer-sharding-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(4)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            print(f"Worker logs: {directory}", flush=True)
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_optimizer_sharding_training", "worker", str(rank), rendezvous],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(4)]
            try:
                deadline = time.monotonic() + 120
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Worker timeout:\n" + "\n".join(path.read_text() for path in paths))
                    time.sleep(0.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

"""Four-rank DDP/HSDP optimizer choices and independent checkpoint audits."""
from contextlib import ExitStack, closing
from copy import deepcopy
from dataclasses import replace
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


def _artifact_support():
    from tierweave.runtime.backends.compilation import require_compile_artifact_support

    try:
        require_compile_artifact_support()
    except RuntimeError:
        return False
    return True


def _equal(actual, expected):
    import torch

    if isinstance(expected, torch.Tensor):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    elif isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            _equal(actual[key], value)
    elif isinstance(expected, (tuple, list)):
        assert type(actual) is type(expected) and len(actual) == len(expected)
        for value, other in zip(actual, expected):
            _equal(value, other)
    else:
        assert actual == expected, (actual, expected)


def _rejected(call, message):
    try:
        call()
    except (ValueError, RuntimeError) as error:
        assert message in str(error).lower(), str(error)
    else:
        raise AssertionError(f"Expected rejection containing {message!r}")


def _check_recipe_admission(module, layout, specs, initial, communicator, rank, loss, directory):
    """Reject a local change before execution, including on a certified cache hit."""
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Executor, TorchBackend
    from tierweave.training import (
        Microbatch, ParameterStore, RuntimeOptimizerConfig, StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import gpt_invocations
    from tierweave.training.checkpointing import CheckpointManager, ParameterStoreState

    key, scheduled = "0.weight", "1.weight"
    victim = layout.bucket_for_parameter(key).owner_ranks[-1]
    # A different parameter may have its own agreed schedule.
    dynamic = RuntimeOptimizerConfig(kind="adamw", bindings={"lr": "rate"})
    specs = {**specs, scheduled: replace(specs[scheduled], optimizer=dynamic)}
    value = torch.tensor([[.2, .7], [.4, -.3]]) + rank * .3
    batch = Microbatch(value, value.flip(-1) * .6)
    for case in ("cold", "warm", "gradient"):
        store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank, communicator=communicator)
        with closing(store), TorchBackend("cpu") as backend:
            engine = TrainingEngine(store, gpt_invocations(module), Executor(backend),
                communicator=communicator, behavior=StepBehavior(runtime={"rate": StepField("float", .01)}))

            def step(rate):
                return engine.train_step([batch], loss, control_group=dist.group.WORLD, controls={"rate": rate})

            entry = store.entries[key]
            original = entry.spec
            if case != "cold":
                if rank == victim:
                    entry.spec = replace(original, optimizer=replace(original.optimizer))
                step(0.)
                _equal(store.state_dict()["parameters"][scheduled]["backing"], initial[scheduled])
                step(.02)
                assert not torch.equal(store.state_dict()["parameters"][scheduled]["backing"], initial[scheduled])
                store.check_replicas()
            before = store.state_dict()
            version = engine.version
            gradient = entry.gradient
            before_gradient = gradient.clone()
            reason = "gradient" if case == "gradient" else "replicated optimizer"
            if rank == victim:
                if case == "gradient":
                    entry.gradient = gradient.clone()
                else:
                    entry.spec = replace(original, optimizer=replace(original.optimizer, lr=.2))
            with patch.object(engine.executor, "run", wraps=engine.executor.run) as execute:
                _rejected(lambda: step(.02), reason)
                execute.assert_not_called()
            # Storage and recipe checks still apply with tensor comparisons off.
            _rejected(store.check_replicas, reason)
            policy = "exact" if case == "cold" else "off"
            with CheckpointManager(directory / case, rank=rank, world_size=dist.get_world_size(),
                                   control_group=dist.group.WORLD) as manager:
                states = {"store": ParameterStoreState(store, replica_validation=policy)}
                _rejected(lambda: manager.save(step=version, states=states, compatibility={}), reason)
            _equal(entry.gradient, before_gradient)
            _equal(gradient, before_gradient)
            entry.spec = original
            entry.gradient = gradient
            assert engine.version == version
            _equal(store.state_dict(), before)


def _worker(rank, rendezvous, directory, compile_optimizer):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.runtime.backends import compilation as native_compilation
    from tierweave.training import (
        EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine,
    )
    from tierweave.training.adapters import gpt_invocations
    from tierweave.training.checkpointing import CheckpointManager, ParameterStoreState
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    replica = GroupSpec("replicas", "replica", (0, 1, 2, 3))
    config = OptimizerConfig(kind="adamw", lr=.012, beta1=.8, beta2=.95, weight_decay=.03)
    algorithm = get_optimizer(config)

    def loss(output, target):
        return (output - target).square().sum()

    try:
        for mode, partitions in (("ddp", ((0,), (1,), (2,), (3,))),
                                 ("hsdp", ((0, 3), (1, 2)))):
            torch.manual_seed(731)
            module = torch.nn.Sequential(torch.nn.Linear(2, 3, bias=False), torch.nn.Linear(3, 2, bias=False))
            initial = {key: value.detach().clone() for key, value in module.named_parameters()}
            declarations = tuple(ParameterLayoutSpec(
                key, tuple(value.shape), 0, replica.name, dtype="float32", residency="resident",
                state_names=algorithm.plan(value.shape, config).state_names,
                gradient_residency="device", master_weight_residency="device", optimizer_state_residency="device",
            ) for key, value in initial.items())
            subgroups = tuple(GroupSpec(f"optimizer/shard{index}", "optimizer_shard", members)
                             for index, members in enumerate(partitions))
            layout = plan_bucket_layout(declarations, (replica,), rank_stages=dict.fromkeys(range(4), 0),
                bucket_target_bytes=24, optimizer_shard_groups={replica.name: subgroups})
            groups = ProcessGroups.create(ParallelTopology(GroupRegistry(4, (replica, *layout.optimizer_groups))),
                                          backend="gloo", warmup=False)
            communicator = Communicator(groups)
            specs = {key: ParameterSpec(key, dtype="float32", residency=Residency.RESIDENT, optimizer=config,
                gradient_residency="device", master_weight_residency="device", optimizer_state_residency="device")
                for key in initial}
            victim = layout.bucket_for_parameter("0.weight").owner_ranks[-1]
            store = None
            artifact_spies = ExitStack()

            def create(options):
                return ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                    communicator=communicator, optimizer_compile_options=options)

            try:
                if not compile_optimizer:
                    _check_recipe_admission(module, layout, specs, initial, communicator, rank, loss,
                                            Path(directory) / mode / "recipe")
                # Training still selects fixed choices for replicated state,
                # independently of the generic artifact export mechanism.
                _rejected(lambda: create({"options": {"max_autotune": True}}), "fixed compile choices")
                # Replicas of the same state cannot silently mix eager updates
                # and compiled updates. Every rank must retire setup together.
                if compile_optimizer:
                    _rejected(lambda: create(None if rank == victim else {"backend": "aot_eager"}), "computation choices")
                    # Matching Python options alone do not establish matching
                    # native calculation settings for the replicated owners.
                    torch.set_num_threads(2 if rank == victim else 1)
                    try:
                        _rejected(lambda: create({"backend": "aot_eager"}), "computation choices")
                    finally:
                        torch.set_num_threads(1)
                elif not _artifact_support():
                    # Older Torch must fail collectively instead of compiling
                    # a separate numerical implementation on each replica.
                    _rejected(lambda: create({"backend": "aot_eager"}), "shared compiled functions")
                exported = artifact_spies.enter_context(patch.object(native_compilation, "compile_artifact",
                    wraps=native_compilation.compile_artifact))
                loaded = artifact_spies.enter_context(patch.object(native_compilation, "load_compile_artifact",
                    wraps=native_compilation.load_compile_artifact))
                # HSDP's two different parameter shards may choose different
                # implementations; only corresponding owners must agree.
                first_owners = layout.bucket_for_parameter("0.weight").owner_ranks
                backend_name = "aot_eager" if rank in first_owners else "eager"
                store = create({"backend": backend_name} if compile_optimizer else None)
                store.check_replicas()
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    engine = TrainingEngine(store, gpt_invocations(module), Executor(backend),
                        communicator=communicator, config=EngineConfig(check_finite=True, max_grad_norm=.2))
                    prepared_counts = prepared_calls = None
                    sources = {min(bucket.optimizer_owners, key=lambda owner: owner.group.ranks).owner_rank
                               for bucket in layout.buckets}
                    assert sources == ({0} if mode == "ddp" else {0, 3})
                    for step in range(3):
                        value = torch.tensor([[.2, .7], [.4, -.3]]) + rank * .3 + step * .1
                        engine.train_step([Microbatch(value, value.flip(-1) * .6)], loss,
                                          loss_scale=.25, control_group=dist.group.WORLD)
                        store.check_replicas()
                        assert store.pool.active_leases == 0
                        assert all(entry.active_leases == 0 for entry in store.entries.values())
                        if compile_optimizer:
                            counts = exported.call_count, loaded.call_count
                            calls = {key: id(value[1]) for key, value in store._compiled_optimizer_math.items()}
                            assert (counts[0] > 0) == (rank in sources)
                            assert counts[1] > 0 and calls
                            if prepared_counts is not None:
                                assert counts == prepared_counts
                                assert calls == prepared_calls
                            prepared_counts, prepared_calls = counts, calls
                        else:
                            assert exported.call_count == loaded.call_count == 0
                            assert not store._compiled_optimizer_math

                clean = store.state_dict()
                # This controlled corruption is one representable FP32 step,
                # not a claim that the compiled update naturally diverged.
                if rank == victim:
                    moment = store.entries["0.weight"].optimizer_state["first_moment"].flatten()
                    moment[0] = torch.nextafter(moment[0], moment.new_tensor(float("inf")))
                divergent = store.state_dict()
                _rejected(store.check_replicas, "replica")
                _equal(store.state_dict(), divergent)

                with CheckpointManager(Path(directory) / mode / "strict", rank=rank, world_size=4,
                                       control_group=dist.group.WORLD) as manager:
                    _rejected(lambda: manager.save(step=3, states={"store": ParameterStoreState(store)},
                                                   compatibility={}), "replica")
                with CheckpointManager(Path(directory) / mode / "off", rank=rank, world_size=4,
                                       control_group=dist.group.WORLD) as manager:
                    states = {"store": ParameterStoreState(store, replica_validation="off")}
                    manager.save(step=3, states=states, compatibility={})
                    store.load_state_dict(clean)
                    store.check_replicas()
                    before = store.state_dict()
                    _rejected(lambda: manager.load(states={"store": ParameterStoreState(store)},
                                                   expected_compatibility={}), "replica")
                    _equal(store.state_dict(), before)
                    manager.load(states=states, expected_compatibility={})
                    _equal(store.state_dict(), divergent)
                    _rejected(store.check_replicas, "replica")

                # Disabling the numerical audit must not accept mismatched
                # epochs, bad tensor schemas, or inconsistent collective policy.
                for field in ("optimizer_step", "version"):
                    broken = deepcopy(divergent)
                    if rank == victim:
                        broken["parameters"]["0.weight"][field] += 1
                    _rejected(lambda: store.load_state_dict(broken, replica_validation="off"),
                              "step" if field == "optimizer_step" else "version")
                    _equal(store.state_dict(), divergent)
                broken = deepcopy(divergent)
                if rank == victim:
                    broken["parameters"]["0.weight"]["master"] = torch.zeros(99)
                _rejected(lambda: store.load_state_dict(broken, replica_validation="off"), "shape")
                _equal(store.state_dict(), divergent)
                _rejected(lambda: store.validate_state_dict(divergent, collective=True,
                    replica_validation="off" if rank == victim else "exact"), "replica")
                _equal(store.state_dict(), divergent)
                store.load_state_dict(clean)
                store.check_replicas()
                print(f"rank={rank} mode={mode} compiled={compile_optimizer}: updates, explicit audit, checkpoint policies passed", flush=True)
            finally:
                if store is not None:
                    store.close()
                artifact_spies.close()
                groups.close()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy for Gloo certification")
class OptimizerReplicaDistributedTests(unittest.TestCase):
    def run_worker(self, *, compile_optimizer):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-optimizer-replicas-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(4)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_optimizer_replica_distributed", "worker",
                str(rank), rendezvous, directory, str(int(compile_optimizer))], cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(4)]
            try:
                deadline = time.monotonic() + 180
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

    def test_four_rank_ddp_hsdp_independent_replica_checks(self):
        self.run_worker(compile_optimizer=False)

    def test_four_rank_ddp_hsdp_share_native_optimizer_artifacts(self):
        if not _artifact_support():
            self.skipTest("Installed Torch cannot share native compiled function artifacts")
        self.run_worker(compile_optimizer=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4], bool(int(sys.argv[5])))
    else:
        unittest.main()

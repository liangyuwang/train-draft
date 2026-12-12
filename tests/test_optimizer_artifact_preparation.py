"""Distributed artifact protocol tests using serialized eager math test doubles.

These tests exercise real Gloo coordination and optimizer state transitions.
Pickled Python calculations replace native compiler artifacts deliberately; they
do not validate Torch AOT compilation, native serialization or numerical kernels.
"""
from contextlib import ExitStack, contextmanager
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch


def _tensor_schema(args):
    import torch
    from torch.utils._pytree import tree_leaves

    values = [value for value in tree_leaves(args) if isinstance(value, torch.Tensor)]
    storages, offsets, groups = {}, {}, []
    for value in values:
        # Native identities only label this invocation's alias classes. Neither
        # identities nor tensors survive in the serializable schema.
        storage = value.untyped_storage()._cdata
        group = storages.setdefault(storage, len(storages))
        groups.append(group)
        offsets[group] = min(offsets.get(group, value.storage_offset()), value.storage_offset())
    return tuple((tuple(value.shape), str(value.dtype), value.device.type, tuple(value.stride()), group,
                  value.storage_offset() - offsets[group]) for value, group in zip(values, groups))


class _GuardedMath:
    def __init__(self, call, schema):
        self.call, self.schema = call, schema

    def __call__(self, *args):
        actual = _tensor_schema(args)
        if actual != self.schema:
            differences = tuple((index, expected, observed) for index, (expected, observed)
                                in enumerate(zip(self.schema, actual)) if expected != observed)
            raise RuntimeError(f"Math artifact tensor schema changed: {differences}; "
                               f"tensor counts {len(self.schema)} != {len(actual)}")
        return self.call(*args)


def _serialize_math(call, args, options):
    # Export only the owner's calculation. Current input tensors are not saved
    # in this stand-in artifact and followers do not construct another graph.
    return pickle.dumps(_GuardedMath(call, _tensor_schema(args)))


@contextmanager
def _math_artifact_double():
    from tierweave.runtime.backends import compilation as native
    from tierweave.training.state import optimizer_compilation

    with ExitStack() as stack:
        stack.enter_context(patch.object(native, "require_compile_artifact_support", return_value=None))
        stack.enter_context(patch.object(optimizer_compilation, "require_compile_artifact_support", return_value=None))
        stack.enter_context(patch.object(native, "compile_artifact", side_effect=_serialize_math))
        stack.enter_context(patch.object(native, "load_compile_artifact", side_effect=pickle.loads))
        yield


def _worker(rank, rendezvous, directory, mode):
    with _math_artifact_double():
        if mode == "ordinary":
            from tests.test_optimizer_replica_distributed import _worker as run
            run(rank, rendezvous, directory, True)
        elif mode == "managed":
            from tests.test_headwise_optimizer_training import _store_worker
            _store_worker(rank, 4, rendezvous, "hsdp", True)
        elif mode in ("placements", "mixed_cpu", "mixed_device", "mixed_cpu_reduction"):
            _placement_worker(rank, rendezvous, mode)
        else:
            raise ValueError(mode)


def _placement_worker(rank, rendezvous, mode):
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.runtime.backends import compilation as native
    from tierweave.training import (
        EngineConfig, Microbatch, ParameterSpec, ParameterStore, StepBehavior, StepField, TrainingEngine,
    )
    from tierweave.training.adapters import gpt_invocations
    from tierweave.training.optimizers import RuntimeOptimizerConfig, get_optimizer
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4,
                            timeout=timedelta(seconds=60))
    with ExitStack() as cleanup:
        cleanup.callback(dist.destroy_process_group)
        torch.manual_seed(731)
        mixed = mode != "placements"
        module = (torch.nn.Sequential(*(torch.nn.Linear(2, 2, bias=False) for _ in range(4))) if mixed else
                  torch.nn.Sequential(torch.nn.Linear(2, 3, bias=False), torch.nn.Linear(3, 2, bias=False)))
        initial = {key: value.detach().clone() for key, value in module.named_parameters()}
        config = RuntimeOptimizerConfig(kind="muon", lr=.03, momentum=.8, ns_steps=2,
            orthogonal_dtype="float32", bindings={"lr": "optim.lr", "ns_steps": "optim.ns_steps"})
        configs = dict.fromkeys(initial, config)
        if mixed:
            adam = RuntimeOptimizerConfig(kind="adamw", lr=.03, bindings={"lr": "optim.lr"})
            configs.update({"0.weight": adam, "2.weight": adam})
        replica = GroupSpec("replicas", "replica", tuple(range(4)))
        subgroups = tuple(GroupSpec(f"optimizer/{member}", "optimizer_shard", (member,)) for member in range(4))
        placements = {"0.weight": (Residency.STREAMED, "cpu", "cpu", "cpu"),
                      "1.weight": (Residency.RESIDENT, "device", "device", "cpu")}
        if mixed:
            placement = ((Residency.STREAMED, "cpu", "cpu", "cpu") if mode == "mixed_cpu" else
                         (Residency.RESIDENT, "device", "device", "device"))
            if mode == "mixed_cpu_reduction":
                placement = (Residency.RESIDENT, "device", "cpu", "cpu")
            placements = dict.fromkeys(initial, placement)
        specs, declarations = {}, []
        reduced = (dict(gradient_reduction_device="cpu", grad_storage_dtype="bfloat16")
                   if mode == "mixed_cpu_reduction" else {})
        for key, value in initial.items():
            residency, gradient, master, state = placements[key]
            config = configs[key]
            specs[key] = ParameterSpec(key, dtype="float32", optimizer=config, residency=residency,
                gradient_residency=gradient, master_weight_residency=master, optimizer_state_residency=state, **reduced)
            declarations.append(ParameterLayoutSpec(key, tuple(value.shape), 0, replica.name,
                dtype="float32", residency=residency.value,
                state_names=get_optimizer(config).plan(value.shape, config).state_names,
                gradient_residency=gradient, master_weight_residency=master, optimizer_state_residency=state, **reduced))
        layout = plan_bucket_layout(declarations, (replica,), rank_stages=dict.fromkeys(range(4), 0),
            rank_hosts={member: member for member in range(4)}, bucket_target_bytes=65536 if mixed else 24,
            optimizer_shard_groups={replica.name: subgroups})
        if mixed:
            assert len(layout.buckets) == 1
            assert layout.buckets[0].keys == tuple(initial)
        groups = ProcessGroups.create(ParallelTopology(GroupRegistry(4, (replica, *layout.optimizer_groups))),
                                      backend="gloo", warmup=False)
        cleanup.callback(groups.close)
        communicator = Communicator(groups)
        exported = cleanup.enter_context(patch.object(native, "compile_artifact", wraps=native.compile_artifact))
        loaded = cleanup.enter_context(patch.object(native, "load_compile_artifact", wraps=native.load_compile_artifact))
        backend = cleanup.enter_context(TorchBackend("cpu", cpu_workers=2))
        engines = []
        for compiled in (False, True):
            store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                communicator=communicator, max_pinned_bytes=1 << 20,
                # Both Muon matrices must keep their shared artifact on every replica.
                optimizer_matrix_batch_bytes=0 if rank == 0 else 1 << 16,
                optimizer_compile_options={"backend": "aot_eager"} if compiled else None)
            cleanup.callback(store.close)
            if mixed:
                # Muon has no first_moment: both Adam states share a compact
                # arena, without a hole for the intervening Muon parameter.
                first = store.entries["0.weight"].optimizer_state["first_moment"]
                last = store.entries["2.weight"].optimizer_state["first_moment"]
                assert first.untyped_storage()._cdata == last.untyped_storage()._cdata
                assert last.storage_offset() - first.storage_offset() == first.numel()
            engines.append(TrainingEngine(store, gpt_invocations(module), Executor(backend),
                communicator=communicator, config=EngineConfig(check_finite=True, max_grad_norm=.2),
                behavior=StepBehavior(runtime={"optim.lr": StepField("float", .03),
                                               "optim.ns_steps": StepField("int", 2)})))
        for step, ns_steps in enumerate((2, 2, 3, 3)):
            value = torch.tensor([[.2, .7], [.4, -.3]]) + rank * .3 + step * .1
            for engine in engines:
                engine.train_step([Microbatch(value, value.flip(-1) * .6)],
                    lambda output, target: (output - target).square().sum(), loss_scale=.25,
                    controls={"optim.lr": .03 / (step + 1), "optim.ns_steps": ns_steps},
                    control_group=dist.group.WORLD)
                engine.store.check_replicas()
                engine.store.weights.require_drained()
                assert engine.store.pool.used_bytes == 0
            expected, actual = (engine.store for engine in engines)
            # Fused CPU AdamW rounds its elementwise arithmetic differently
            # from the compiled phase formula. Subsequent gradients depend on
            # those weights. check_replicas() above still compares exact bytes.
            cpu_math = mode in {"mixed_cpu", "mixed_cpu_reduction"}
            tolerances = dict(rtol=2e-6, atol=1e-7) if cpu_math else dict(rtol=0, atol=0)
            for key, entry in actual.entries.items():
                torch.testing.assert_close(entry.master, expected.entries[key].master, **tolerances)
                torch.testing.assert_close(dict(entry.optimizer_state), dict(expected.entries[key].optimizer_state),
                                           **tolerances)
            # Changing lr remains a live scalar input. Changing ns_steps changes
            # the static math once, at the coordinated preparation boundary.
            versions = 1 if step < 2 else 2
            phases = ({"prepare", "finish"} if cpu_math else {"update"} if mode == "mixed_device"
                      else {"prepare", "finish", "update"})
            assert exported.call_count == (len(phases) * versions if rank == 0 else 0)
            assert loaded.call_count == len(phases) * versions
            assert {phase for _, phase in actual._compiled_optimizer_math} == phases
        if not mixed:
            _failed_preparation_preserves_state(actual, rank)


def _failed_preparation_preserves_state(store, rank):
    from tierweave.core import StepContext
    from tierweave.runtime.backends import compilation as native
    from tierweave.training.state import optimizer_compilation
    from tests.test_optimizer_replica_distributed import _equal, _rejected

    original_key = store._optimizer_artifact_key
    original_calls = {key: id(value[1]) for key, value in store._compiled_optimizer_math.items()}
    original_state = store.state_dict()
    context = StepContext(4, "train", {"optim.lr": .01, "optim.ns_steps": 4})
    export, load, pool_type = native.compile_artifact, native.load_compile_artifact, optimizer_compilation.PinnedPool
    for failure in ("export", "load", "numerics"):
        pools = []

        def allocate(*args, **kwargs):
            pool = pool_type(*args, **kwargs)
            pools.append(pool)
            return pool

        def failed_export(call, args, options):
            # Fail after the prepare phase has already produced pending math,
            # with finish-phase scratch slots leased on every owner.
            if failure == "export" and rank == 0 and call.args[3] == "finish":
                raise RuntimeError("injected source export failure")
            return export(call, args, options)

        def failed_load(artifact):
            calculation = load(artifact)
            if rank == 1 and calculation.call.args[3] == "finish":
                if failure == "load":
                    raise RuntimeError("injected follower load failure")
                if failure == "numerics":
                    def divergent(*args):
                        result = calculation(*args)
                        result[0][0].add_(.01)
                        return result
                    return divergent
            return calculation

        with patch.object(optimizer_compilation, "PinnedPool", side_effect=allocate), \
                patch.object(native, "compile_artifact", side_effect=failed_export), \
                patch.object(native, "load_compile_artifact", side_effect=failed_load):
            message = "validation outputs disagree" if failure == "numerics" else f"{failure} failure"
            _rejected(lambda: store.prepare_optimizer_artifacts(context), message)
        assert pools and all(pool.active_leases == 0 and pool.used_bytes == 0 for pool in pools)
        assert store._optimizer_artifact_key == original_key
        assert {key: id(value[1]) for key, value in store._compiled_optimizer_math.items()} == original_calls
        _equal(store.state_dict(), original_state)
        store.weights.require_drained()
        assert store.pool.active_leases == 0


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy for Gloo protocol tests")
class OptimizerArtifactPreparationTests(unittest.TestCase):
    def run_worker(self, mode):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-artifact-protocol-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(4)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen([sys.executable, "-B", "-m", "tests.test_optimizer_artifact_preparation",
                "worker", str(rank), rendezvous, directory, mode], cwd=Path(__file__).resolve().parents[1],
                env=environment, stdout=logs[rank], stderr=subprocess.STDOUT, text=True) for rank in range(4)]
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

    def test_four_rank_source_selection_and_reuse_with_math_double(self):
        self.run_worker("ordinary")

    def test_four_rank_managed_head_replica_preparation_with_math_double(self):
        self.run_worker("managed")

    def test_cpu_transform_state_offload_and_static_controls_with_math_double(self):
        self.run_worker("placements")

    def test_mixed_algorithm_state_arenas_match_prepared_aliases(self):
        for mode in ("mixed_cpu", "mixed_device", "mixed_cpu_reduction"):
            with self.subTest(mode=mode):
                self.run_worker(mode)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        unittest.main()

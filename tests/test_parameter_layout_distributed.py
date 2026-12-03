"""Two-rank packed compute storage with independent logical optimizer owners."""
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
    import torch
    import torch.distributed as dist
    from tierweave.core import GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, ResourceTopology
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore, TrainingEngine
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.adapters.functional import FunctionalBlock
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning.buckets import plan_bucket_layout
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tests.test_parameter_layout_training import _projection_module

    torch.set_num_threads(1)
    faulthandler.dump_traceback_later(30, repeat=True)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    replicas = GroupSpec("replicas", "dense_dp", (0, 1))
    topology = ResourceTopology({0: 0, 1: 0}, (MemoryDomain("shared", (0, 1)),))

    def model():
        torch.manual_seed(904)
        return _projection_module()

    def batches(member, step):
        generator = torch.Generator().manual_seed(1000 + member * 10 + step)
        return [Microbatch(torch.randn(4, 3, generator=generator),
                           torch.randn(4, 3, generator=generator)) for _ in range(2)]

    def loss(output, target):
        return (output - target).square().sum()

    try:
        for algorithm, residency, state_where, policy in (
            ("adamw", "streamed", "cpu", "recompute"),
            ("muon", "resident", "device", "retain"),
        ):
            print(f"rank={rank} optimizer={algorithm} setup", flush=True)
            settings = OptimizerConfig(kind=algorithm, lr=0.012, weight_decay=0.03,
                                       orthogonal_dtype="float32")
            implementation = get_optimizer(settings)
            module, reference = model(), model()
            names = {name: f"block.{name}" for name, _ in module.named_parameters()}
            values = {names[name]: parameter.detach().clone()
                      for name, parameter in module.named_parameters()}
            module.to("meta")
            block = FunctionalBlock(module, names, activation_policy=policy)
            specs = {key: ParameterSpec(
                key, dtype="float32", residency=Residency(residency), optimizer=settings,
                gradient_residency="cpu", master_weight_residency=state_where,
                optimizer_state_residency=state_where,
            ) for key in values}
            declarations = tuple(ParameterLayoutSpec(
                key, tuple(value.shape), 0, replicas.name, dtype="float32", residency=residency,
                state_names=implementation.plan(value.shape, settings).state_names,
                owner_rank=1 if key == "block.second.weight" else 0,
                gradient_residency="cpu", master_weight_residency=state_where,
                optimizer_state_residency=state_where,
            ) for key, value in values.items())
            plan = plan_bucket_layout(
                declarations, (replicas,), rank_stages={0: 0, 1: 0}, topology=topology,
                bucket_target_bytes=36, parameter_layouts=block.parameter_layouts,
            )
            assert plan.bucket_for_parameter("block.first.weight").owner_rank == 0
            assert plan.bucket_for_parameter("block.second.weight").owner_rank == 1
            parallel = ParallelTopology(GroupRegistry(2, (replicas,)))
            groups = ProcessGroups.create(parallel, backend="gloo", warmup=False)
            communicator = Communicator(groups)
            store = None
            try:
                store = ParameterStore.from_plan(plan, specs, values, device="cpu", rank=rank,
                                                 communicator=communicator, max_pinned_bytes=1 << 20)
                first, second = (store.entries[key] for key in block.parameter_layouts[0].keys)
                assert first.gradient.untyped_storage().data_ptr() == second.gradient.untyped_storage().data_ptr()
                assert second.gradient.storage_offset() - first.gradient.storage_offset() == 9
                assert all(key in store._gradient_arenas for key in block.parameter_layouts[0].keys)
                states = {name: implementation.initial_state(parameter, settings)
                          for name, parameter in reference.named_parameters()}
                optimizer = (torch.optim.AdamW(
                    reference.parameters(), lr=settings.lr, weight_decay=settings.weight_decay,
                    betas=(settings.beta1, settings.beta2), eps=settings.eps, foreach=False,
                ) if algorithm == "adamw" else None)
                with TorchBackend("cpu", cpu_workers=2) as backend:
                    engine = TrainingEngine(
                        store, (Invocation("projection", block, activation_bytes=4096),), Executor(backend),
                        communicator=communicator,
                        config=EngineConfig(prefetch_depth=1, optimizer_window=1, max_retained_bytes=1 << 16),
                    )
                    for step in (1, 2):
                        reference.zero_grad(set_to_none=True)
                        expected_loss = sum(
                            loss(reference.reference(batch.input), batch.target)
                            for member in range(2) for batch in batches(member, step)
                        ) / 48
                        expected_loss.backward()
                        gradients = {name: parameter.grad.detach().clone()
                                     for name, parameter in reference.named_parameters()}
                        if optimizer is not None:
                            optimizer.step()
                            states = {
                                name: {"first_moment": optimizer.state[parameter]["exp_avg"],
                                       "second_moment": optimizer.state[parameter]["exp_avg_sq"]}
                                for name, parameter in reference.named_parameters()
                            }
                        else:
                            for name, parameter in reference.named_parameters():
                                direction, states[name] = implementation.update_direction(
                                    parameter.grad, states[name], settings, step,
                                )
                                implementation.apply_master_(parameter, direction, settings)
                        print(f"rank={rank} optimizer={algorithm} step={step}", flush=True)
                        with patch.object(module, "_fallback_pack", side_effect=AssertionError("Unexpected pack")):
                            result = engine.train_step(batches(rank, step), loss, loss_scale=1 / 48,
                                                       control_group=dist.group.WORLD)
                        global_loss = torch.tensor(result.local_loss)
                        dist.all_reduce(global_loss)
                        torch.testing.assert_close(global_loss, expected_loss.detach(), rtol=3e-5, atol=3e-6)
                        for name, parameter in reference.named_parameters():
                            entry = store.entries[names[name]]
                            owner = 1 if name == "second.weight" else 0
                            assert (entry.master is not None) == (rank == owner)
                            assert tuple(entry.backing.shape) == (3, 3)
                            torch.testing.assert_close(entry.backing, parameter, rtol=3e-5, atol=3e-6)
                            torch.testing.assert_close(entry.gradient, gradients[name], rtol=3e-5, atol=3e-6)
                            if rank == owner:
                                torch.testing.assert_close(entry.master, parameter, rtol=3e-5, atol=3e-6)
                                for state_name, expected in states[name].items():
                                    assert tuple(entry.optimizer_state[state_name].shape) == (3, 3)
                                    torch.testing.assert_close(entry.optimizer_state[state_name], expected,
                                                               rtol=3e-5, atol=3e-6)
                            assert entry.version == step and entry.active_leases == 0
                        snapshot = store.state_dict()
                        assert set(snapshot["parameters"]) == set(values)
                        store.load_state_dict(snapshot)
                        assert store.pool.active_leases == 0
                        assert store.weights.device_pool.active_leases == 0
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
class ParameterLayoutDistributedTests(unittest.TestCase):
    def test_pack_spans_owners_with_shared_cpu_gradients(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-packed-training-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(2)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_parameter_layout_distributed", "worker", str(rank), rendezvous],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                deadline = time.monotonic() + 90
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

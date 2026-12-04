"""Real DP control agreement and no-update epochs with shared CPU gradients."""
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
    import torch
    import torch.distributed as dist
    from tierweave.core import (GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology,
                               ResourceTopology, StepContext, bind_step_context, current_step_context)
    from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
    from tierweave.training import (EngineConfig, Microbatch, OptimizerConfig, ParameterLayoutSpec,
                                   ParameterSpec, ParameterStore, StepBehavior, StepField, TrainingEngine)
    from tierweave.training.adapters import gpt_invocations
    from tierweave.training.optimizers import get_optimizer
    from tierweave.training.planning import plan_bucket_layout

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=45))
    replicas = GroupSpec("replicas", "dp", (0, 1))
    topology = ResourceTopology({0: 0, 1: 0}, (MemoryDomain("shared", (0, 1)),))

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.first = torch.nn.Linear(2, 2, bias=False)
            self.second = torch.nn.Linear(2, 2, bias=False)

        def forward(self, value):
            context = current_step_context()
            gain = 1.0 if context is None else context.values["gain"]
            return self.second(self.first(value)) * gain

    def model():
        torch.manual_seed(341)
        return Projection()

    def batch(member, step):
        value = torch.tensor([[0.2, -0.3], [0.7, 0.4]]) + member * 0.2 + step * 0.1
        return Microbatch(value, value.flip(-1) * 0.3)

    def loss(output, target):
        return (output - target).square().sum()

    try:
        for residency, state_where, activation in (("streamed", "cpu", "recompute"),
                                                  ("resident", "device", "retain")):
            module, reference = model(), model()
            config = OptimizerConfig(kind="adamw", lr=0.012, weight_decay=0.1)
            algorithm = get_optimizer(config)
            initial = {name: value.detach().clone() for name, value in module.named_parameters()}
            specs = {key: ParameterSpec(key, dtype="float32", residency=Residency(residency), optimizer=config,
                                        gradient_residency="cpu", master_weight_residency=state_where,
                                        optimizer_state_residency=state_where) for key in initial}
            declarations = tuple(ParameterLayoutSpec(
                key, tuple(value.shape), 0, replicas.name, dtype="float32", residency=residency,
                owner_rank=owner, state_names=algorithm.plan(value.shape, config).state_names,
                gradient_residency="cpu", master_weight_residency=state_where,
                optimizer_state_residency=state_where,
            ) for owner, (key, value) in enumerate(initial.items()))
            layout = plan_bucket_layout(declarations, (replicas,), rank_stages={0: 0, 1: 0},
                                        topology=topology, bucket_target_bytes=16)
            groups = ProcessGroups.create(ParallelTopology(GroupRegistry(2, (replicas,))),
                                          backend="gloo", warmup=False)
            communicator = Communicator(groups)
            store = None
            try:
                store = ParameterStore.from_plan(layout, specs, initial, device="cpu", rank=rank,
                                                 communicator=communicator, max_pinned_bytes=1 << 20)
                assert all(key in store._gradient_arenas for key in initial)
                optimizer = torch.optim.AdamW(reference.parameters(), lr=config.lr, weight_decay=config.weight_decay,
                                              betas=(config.beta1, config.beta2), eps=config.eps, foreach=False)
                observations = []
                execute = algorithm.execute_phase

                def observed(name, value, state, settings, step):
                    context = current_step_context()
                    assert context is not None
                    observations.append((context.step_index, context.phase, context.values["gain"], step))
                    return execute(name, value, state, settings, step)

                with TorchBackend("cpu", cpu_workers=2) as backend, patch.object(algorithm, "execute_phase", observed):
                    behavior = StepBehavior({"gain": StepField("float", 1.0)})
                    engine = TrainingEngine(store, gpt_invocations(module, activation_policy=activation),
                                            Executor(backend), communicator=communicator,
                                            config=EngineConfig(), behavior=behavior)
                    engine.register_phase("no_update", behavior=StepBehavior(
                        behavior.runtime, update_parameters=False))
                    for step, gain in enumerate((1.0, 0.4, 2.0)):
                        phase = "no_update" if step == 1 else "default"
                        reference.zero_grad(set_to_none=True)
                        with bind_step_context(StepContext(step, phase, {"gain": gain})):
                            expected_loss = sum(loss(reference(batch(member, step).input), batch(member, step).target)
                                                for member in range(2)) / 2
                            expected_loss.backward()
                        gradients = {key: value.grad.detach().clone() for key, value in reference.named_parameters()}
                        if step != 1:
                            optimizer.step()
                        result = engine.train_step((batch(rank, step),), loss, phase=phase,
                                                   controls={"gain": gain}, loss_scale=0.5,
                                                   control_group=dist.group.WORLD)
                        actual_loss = torch.tensor(result.local_loss)
                        dist.all_reduce(actual_loss)
                        torch.testing.assert_close(actual_loss, expected_loss.detach(), rtol=3e-5, atol=3e-6)
                        for key, expected in reference.named_parameters():
                            entry = store.entries[key]
                            torch.testing.assert_close(entry.backing, expected, rtol=3e-5, atol=3e-6)
                            torch.testing.assert_close(entry.gradient, gradients[key], rtol=3e-5, atol=3e-6)
                            assert entry.version == step + 1 and entry.active_leases == 0
                            if entry.master is not None:
                                assert entry.optimizer_step == (1 if step < 2 else 2)
                                torch.testing.assert_close(entry.master, expected, rtol=3e-5, atol=3e-6)
                                for name, state in (("first_moment", "exp_avg"), ("second_moment", "exp_avg_sq")):
                                    torch.testing.assert_close(entry.optimizer_state[name], optimizer.state[expected][state],
                                                               rtol=3e-5, atol=3e-6)
                        assert store.pool.active_leases == 0
                        assert store.weights.device_pool.active_leases == 0
                    assert len(engine._plan_cache) == 2
                    assert set(observations) == {(0, "default", 1.0, 1), (2, "default", 2.0, 2)}
                    with patch.object(engine.executor, "run", side_effect=AssertionError("Divergent controls executed")):
                        try:
                            engine.train_step((batch(rank, 3),), loss, controls={"gain": float(rank + 1)})
                        except ValueError as error:
                            assert "step behavior" in str(error), str(error)
                        else:
                            raise AssertionError("Divergent controls were accepted")
                    assert engine.version == 3 and all(entry.version == 3 for entry in store.entries.values())
            finally:
                if store is not None:
                    store.close()
                groups.close()
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "Requires existing PyTorch/NumPy; no dependencies are installed")
class StepBehaviorDistributedTests(unittest.TestCase):
    def test_shared_gradient_epochs_controls_and_optimizer_counts(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-step-behavior-") as directory, ExitStack() as stack:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            paths = [Path(directory) / f"rank{rank}.log" for rank in range(2)]
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_step_behavior_distributed", "worker", str(rank), rendezvous],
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

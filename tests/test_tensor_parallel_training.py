"""TP/SP attention and complete EP experts through the training engine."""
from collections import OrderedDict
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def _dense_model(config, num_experts):
    import torch
    from torch import nn
    from tierweave.modeling.gpt.components import gelu_mlp, sdpa_attention
    from examples.train_tensor_parallel import initialize_parameters

    class DenseMoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.router = nn.Linear(config.hidden_size, num_experts, bias=False)
            self.experts = nn.ModuleDict({str(index): gelu_mlp(config) for index in range(num_experts)})

        def forward(self, hidden):
            flat = hidden.reshape(-1, config.hidden_size)
            scores, choices = self.router(flat).topk(2, dim=-1)
            gates = scores.softmax(dim=-1)
            result = torch.zeros_like(flat)
            for index, expert in self.experts.items():
                rows, slots = (choices == int(index)).nonzero(as_tuple=True)
                if rows.numel():
                    result = result.index_add(0, rows, expert(flat[rows]) * gates[rows, slots, None])
            return result.reshape_as(hidden)

    model = nn.Sequential(OrderedDict((
        ("attention", sdpa_attention(config)), ("moe", DenseMoE()),
    )))
    initialize_parameters(model)
    return model


def _worker(rank, rendezvous, optimizer_kind="adamw", tp_backend="native"):
    import torch
    import torch.distributed as dist
    from examples.train_parallel_modules import loss_sum, synthetic_batch
    from examples.train_tensor_parallel import local_parameter, training_session
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.training import Microbatch, OptimizerConfig
    from tierweave.training.optimizers import get_optimizer

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, num_layers=1, bias=False)
        all_placements = optimizer_kind == "adamw" or tp_backend == "torch"
        policies = ("retain", "recompute") if all_placements else ("recompute",)
        residencies = ("resident", "streamed") if all_placements else ("streamed",)
        for policy in policies:
            for residency in residencies:
                reference = _dense_model(config, 4)
                reference_parameters = dict(reference.named_parameters())
                optimizer = (torch.optim.AdamW(reference.parameters(), lr=0.003, weight_decay=0.02)
                             if optimizer_kind == "adamw" else None)
                settings = {name: OptimizerConfig(kind="muon" if parameter.ndim >= 2 else "adamw",
                                                  lr=.003, weight_decay=.02)
                            for name, parameter in reference_parameters.items()}
                states = ({name: get_optimizer(settings[name]).initial_state(parameter, settings[name])
                           for name, parameter in reference_parameters.items()} if optimizer is None else {})
                with training_session(config, num_experts=4, activation_policy=policy,
                    residency=residency, optimizer=optimizer_kind,
                    muon_unit="whole" if optimizer_kind == "muon" else None,
                    tp_backend=tp_backend) as (engine, control, parameter_names, sharding):
                    by_key = {key: name for name, key in parameter_names.items()}
                    # Different TP slices never share a parameter replica key;
                    # complete EP experts retain their canonical global names.
                    assert parameter_names["attention.qkv.weight"].endswith(f"/tp/{rank}")
                    assert parameter_names["attention.projection.weight"].endswith(f"/tp/{rank}")
                    assert all("/tp/" not in key for key in engine.store.entries if key.startswith("moe."))
                    if optimizer is None:
                        assert {task.unit_key for task in engine.store.optimizer_plan.tasks} == {
                            "attention.qkv.weight", "attention.projection.weight"}
                    cached_template = None
                    for step in range(2):
                        hidden, target = synthetic_batch(config, 2, step)
                        reference.zero_grad(set_to_none=True)
                        expected_loss = loss_sum(reference(hidden), target) / target.numel()
                        expected_loss.backward()
                        for parameter in reference.parameters():
                            if parameter.grad is None:
                                parameter.grad = torch.zeros_like(parameter)
                        if optimizer is not None:
                            optimizer.step()
                        else:
                            # Complete global matrices are the reference optimizer
                            # units, including fused QKV and output projection.
                            for name, parameter in reference_parameters.items():
                                algorithm = get_optimizer(settings[name])
                                direction, states[name] = algorithm.update_direction(
                                    parameter.grad, states[name], settings[name], step + 1)
                                algorithm.apply_master_(parameter, direction, settings[name])
                        shard = slice(4 * rank, 4 * (rank + 1))
                        batch = Microbatch(hidden[:, shard].contiguous(), target[:, shard].contiguous())
                        result = engine.train_step([batch], loss_sum, control_group=control,
                                                   loss_scale=1 / target.numel())
                        assert len(engine._plan_cache) == 1
                        template = next(iter(engine._plan_cache.values())).template
                        if cached_template is not None:
                            assert template is cached_template, "Second update rebuilt the training template"
                        cached_template = template
                        actual_loss = torch.tensor(result.local_loss, dtype=torch.float64)
                        dist.all_reduce(actual_loss)
                        torch.testing.assert_close(actual_loss, expected_loss.double(), rtol=2e-5, atol=2e-6)
                        for key, entry in engine.store.entries.items():
                            name = by_key[key]
                            expected = reference_parameters[name]
                            if name in sharding:
                                expected = local_parameter(expected, sharding[name][1])
                            torch.testing.assert_close(entry.backing, expected, rtol=2e-5, atol=3e-6)
                            if entry.master is not None:
                                torch.testing.assert_close(entry.master, expected, rtol=2e-5, atol=3e-6)
                                if optimizer is None and key not in engine.store.optimizer_task_keys:
                                    for field, value in entry.optimizer_state.items():
                                        torch.testing.assert_close(value, states[name][field], rtol=2e-5, atol=3e-6)
                            assert entry.version == step + 1 and entry.active_leases == 0
                        if optimizer is None:
                            for state in engine.store.optimizer_unit_states.values():
                                assert state.task.host_rank == rank
                                assert state.optimizer_step == step + 1
                                for field, value in state.states.items():
                                    torch.testing.assert_close(value, states[state.task.unit_key][field],
                                                               rtol=2e-5, atol=3e-6)
                            assert not engine.store._optimizer_task_candidates
                        assert engine.store.pool.used_bytes == 0
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object certification")
class TensorParallelTrainingTests(unittest.TestCase):
    def run_worker(self, optimizer_kind, tp_backend="native"):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-tp-training-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_tensor_parallel_training", "worker",
                 str(rank), rendezvous, optimizer_kind, tp_backend],
                cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                results = [(worker.wait(timeout=90), worker.stdout.read()) for worker in workers]
                self.assertTrue(all(code == 0 for code, _ in results), "\n".join(output for _, output in results))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)

    def test_tp_sp_ep_two_steps_match_dense_for_both_policies_and_residencies(self):
        self.run_worker("adamw")

    def test_tp_attention_muon_matches_complete_matrix_reference(self):
        self.run_worker("muon")

    def test_torch_tp_sp_ep_two_steps_match_dense_for_both_policies_and_residencies(self):
        self.run_worker("adamw", "torch")

    def test_torch_tp_muon_matches_complete_matrix_for_both_policies_and_residencies(self):
        self.run_worker("muon", "torch")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "adamw",
                sys.argv[5] if len(sys.argv) > 5 else "native")
    else:
        unittest.main()

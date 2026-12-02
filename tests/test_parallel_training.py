"""Actual certified CP + EP training versus a dense PyTorch reference."""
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
    from examples.train_parallel_modules import initialize_parameters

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


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from examples.train_parallel_modules import loss_sum, synthetic_batch, training_session
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.training import Microbatch

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=40))
    try:
        config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, num_layers=1, bias=False)
        for policy in ("retain", "recompute"):
            for residency in ("resident", "streamed"):
                reference = _dense_model(config, 4)
                optimizer = torch.optim.AdamW(reference.parameters(), lr=0.003, weight_decay=0.02)
                with training_session(config, strategy="both", num_experts=4,
                    activation_policy=policy, residency=residency) as (engine, control):
                    for step in range(2):
                        hidden, target = synthetic_batch(config, 2, step)
                        optimizer.zero_grad(set_to_none=True)
                        expected_loss = loss_sum(reference(hidden), target) / target.numel()
                        expected_loss.backward()
                        for parameter in reference.parameters():
                            if parameter.grad is None:
                                parameter.grad = torch.zeros_like(parameter)
                        optimizer.step()
                        shard = slice(4 * rank, 4 * (rank + 1))
                        batch = Microbatch(hidden[:, shard].contiguous(), target[:, shard].contiguous())
                        result = engine.train_step([batch], loss_sum, control_group=control,
                                                   loss_scale=1 / target.numel())
                        actual_loss = torch.tensor(result.local_loss, dtype=torch.float64)
                        dist.all_reduce(actual_loss)
                        torch.testing.assert_close(actual_loss, expected_loss.double(), rtol=2e-5, atol=2e-6)
                        for name, entry in engine.store.entries.items():
                            expected = dict(reference.named_parameters())[name]
                            torch.testing.assert_close(entry.backing, expected, rtol=2e-5, atol=3e-6)
                            if entry.master is not None:
                                torch.testing.assert_close(entry.master, expected, rtol=2e-5, atol=3e-6)
                            assert entry.version == step + 1 and entry.active_leases == 0
                        assert engine.store.pool.used_bytes == 0
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"),
                     "PyTorch and NumPy are required for distributed object certification")
class ParallelTrainingTests(unittest.TestCase):
    def test_cp_ep_two_steps_match_dense_reference_for_both_policies_and_residencies(self):
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-parallel-training-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_parallel_training", "worker", str(rank), rendezvous],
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


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _worker(int(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()

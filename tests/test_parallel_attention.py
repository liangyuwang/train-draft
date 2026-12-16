"""Two-rank numerical and shard-contract tests for context-parallel attention."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    from tierweave.core import GroupSpec
    from tierweave.modeling.gpt import GPTConfig
    from tierweave.modeling.gpt.components import sdpa_attention
    from tierweave.modeling.gpt.components import build_context_parallel_attention

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        handle = dist.new_group(ranks=(1, 2), backend="gloo", timeout=timedelta(seconds=30))
        group = GroupSpec("cp", "module", (1, 2))
        config = GPTConfig(vocab_size=17, hidden_size=8, num_heads=2, num_layers=1)
        if rank == 0:
            try:
                build_context_parallel_attention(config, group, handle)
            except ValueError:
                pass
            else:
                raise AssertionError("CP accepted a nonmember process")
            dist.barrier()
            return
        rank = dist.get_rank(handle)
        torch.manual_seed(718)
        full = sdpa_attention(config)
        local = build_context_parallel_attention(config, group, handle)
        assert local.parallel_group is group and local.parallel_process_group is handle
        local.load_state_dict(full.state_dict())
        assert not list(local.named_buffers())
        assert tuple(local.state_dict()) == tuple(full.state_dict())
        tokens = torch.randn(2, 6, 8)
        cotangent = torch.randn(2, 6, 8)
        reference_input = tokens.clone().requires_grad_(True)
        local_input = tokens[:, rank * 3:(rank + 1) * 3].clone().requires_grad_(True)
        expected = full(reference_input)
        with patch.object(dist, "get_process_group_ranks", side_effect=AssertionError("Warm CP membership scan")):
            actual = local(local_input)
        torch.testing.assert_close(actual, expected[:, rank * 3:(rank + 1) * 3], rtol=2e-5, atol=2e-6)
        (expected * cotangent).sum().backward()
        (actual * cotangent[:, rank * 3:(rank + 1) * 3]).sum().backward()
        torch.testing.assert_close(local_input.grad, reference_input.grad[:, rank * 3:(rank + 1) * 3],
                                   rtol=2e-4, atol=2e-6)
        for name, parameter in local.named_parameters():
            gradient = parameter.grad.clone()
            dist.all_reduce(gradient, group=handle)
            torch.testing.assert_close(gradient, dict(full.named_parameters())[name].grad,
                                       rtol=2e-4, atol=3e-6)

        # Rank 0 cannot see later tokens from rank 1; rank 1 must see rank 0's
        # history. Both properties require the global rather than local mask.
        changed = tokens.clone()
        changed[:, 3:] += 9
        with torch.no_grad():
            after = local(changed[:, rank * 3:(rank + 1) * 3])
        if rank == 0:
            torch.testing.assert_close(after, actual)
        else:
            assert not torch.allclose(after, actual)
        changed = tokens.clone()
        changed[:, :3] += 9
        with torch.no_grad():
            after = local(changed[:, rank * 3:(rank + 1) * 3])
        if rank == 1:
            assert not torch.allclose(after, actual)

        # Functional injection into a meta blueprint must not depend on numeric
        # weights retained by the original module constructor.
        weights = {name: value.detach().clone() for name, value in local.named_parameters()}
        local.to("meta")
        with torch.no_grad():
            injected = torch.func.functional_call(local, weights, (local_input.detach(),), strict=True)
        torch.testing.assert_close(injected, actual)

        for invalid in (torch.randn(2, 2 + rank, 8),
                        torch.randn(2, 3, 8, dtype=torch.float64 if rank else torch.float32),
                        torch.empty(2, 0, 8), torch.randn(2, 3, 7)):
            try:
                local(invalid)
            except ValueError:
                pass
            else:
                raise AssertionError("CP accepted incompatible Tensor shards")
        dist.barrier()
    finally:
        dist.destroy_process_group()


class ContextParallelConfigurationTests(unittest.TestCase):
    def test_dropout_is_rejected_before_distributed_initialization(self):
        from tierweave.core import GroupSpec
        from tierweave.modeling.gpt import GPTConfig
        from tierweave.modeling.gpt.components import build_context_parallel_attention

        group = GroupSpec("cp", "module", (0, 1))
        with self.assertRaisesRegex(ValueError, "dropout=0"):
            build_context_parallel_attention(GPTConfig(vocab_size=17, dropout=0.1), group, None)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class ContextParallelAttentionTests(unittest.TestCase):
    def test_two_member_subgroup_outputs_gradients_causality_and_shard_validation(self):
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-cp-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_parallel_attention", "worker", str(rank), rendezvous],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(3)]
            try:
                results = [(worker.wait(timeout=50), worker.stdout.read()) for worker in workers]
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

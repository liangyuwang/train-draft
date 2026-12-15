"""Project one full eager forward and backward onto real TP, CP and SP shards."""
from datetime import timedelta
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tierweave.modeling.gpt.components.attention.softmax import attention_reference_tokens


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.benchmarking import get_benchmark, project_parameters, project_reference
    from tierweave.core import GroupSpec
    from tierweave.modeling import gpt
    from tierweave.modeling.gpt.components.attention import (
        build_context_parallel_attention, build_tensor_context_parallel_attention, build_tensor_parallel_attention,
        eager_attention,
    )
    from tests.test_tensor_parallel_cached_components import _DenseState

    torch.set_num_threads(1)
    timeout = timedelta(seconds=30)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timeout)
    try:
        participants = GroupSpec("participants", "module", (0, 1, 2, 3))
        groups = {}
        for ranks in ((0, 1), (2, 3), (0, 2), (1, 3)):
            groups[ranks] = dist.new_group(ranks=ranks, backend="gloo", timeout=timeout)
        row, column = divmod(rank, 2)
        tp = GroupSpec("tp", "module", participants.ranks[2 * row:2 * row + 2])
        cp = GroupSpec("cp", "module", participants.ranks[column::2])
        tp_handle, cp_handle = groups[tp.ranks], groups[cp.ranks]
        benchmark = get_benchmark(gpt, "attention.causal.training")
        for bias in (True, False):
            config = gpt.GPTConfig(vocab_size=17, hidden_size=16, num_heads=4, num_layers=1, bias=bias)
            torch.manual_seed(375)
            weights = eager_attention(config).state_dict()
            hidden = torch.randn(2, 12, 16)
            cotangent = torch.randn_like(hidden)
            full = benchmark.reference_outputs(hidden, weights, output_gradient=cotangent, dtype="float64",
                                               num_heads=config.num_heads, bias=bias)
            for tensor, context, sp in ((False, True, False), (True, False, False), (True, False, True),
                                        (True, True, False), (True, True, True)):
                if tensor and context:
                    module = build_tensor_context_parallel_attention(
                        config, group=participants, process_group=dist.group.WORLD,
                        tp_group=tp, tp_process_group=tp_handle, cp_group=cp, cp_process_group=cp_handle,
                        sequence_parallel=sp,
                    )
                elif tensor:
                    module = build_tensor_parallel_attention(config, tp, tp_handle, sequence_parallel=sp)
                else:
                    module = build_context_parallel_attention(config, cp, cp_handle)
                tokens = attention_reference_tokens(
                    hidden.shape[1], tp_size=tp.size if tensor else 1, tp_rank=column if tensor else 0,
                    cp_size=cp.size if context else 1, cp_rank=row if context else 0, sequence_parallel=sp,
                )
                module.load_state_dict(project_parameters(module, weights))
                expected = project_reference(module, full, tokens=tokens)
                inputs = hidden[:, tokens].clone().requires_grad_()
                output = module(inputs)
                output.backward(cotangent[:, tokens])
                actual = {"output": output, "input_gradient": inputs.grad}
                for name, parameter in module.named_parameters():
                    gradient = parameter.grad.clone()
                    if context:
                        dist.all_reduce(gradient, group=cp_handle)
                    if sp and name == "projection.bias":
                        dist.all_reduce(gradient, group=tp_handle)
                    actual[f"{name}_gradient"] = gradient
                assert expected.keys() == actual.keys()
                for name, value in actual.items():
                    torch.testing.assert_close(value.double(), expected[name], rtol=3e-4, atol=3e-5,
                                               msg=lambda message: f"{name} on rank {rank}: {message}")
                if tensor and not sp and not context:
                    # Compare real head-sharded KV appends with a fresh complete history.
                    module.eval()
                    cache = _DenseState(module.cache_spec("layer"), 2, hidden.shape[1], hidden.dtype)
                    with torch.no_grad():
                        for start, stop in ((0, 10), (10, 11), (11, 12)):
                            cache.positions = torch.arange(start, stop).expand(2, -1)
                            observed = module(hidden[:, start:stop], positions=cache.positions, cache=cache)
                            prefix = benchmark.reference_outputs(
                                hidden[:, :stop], weights, num_heads=config.num_heads, bias=bias,
                                mode="prefill" if start == 0 else "decode",
                            )
                            assert prefix.keys() == {"output"}
                            torch.testing.assert_close(prefix["output"], observed, rtol=3e-4, atol=3e-5)
                            torch.testing.assert_close(prefix["output"].double(), full["output"][:, start:stop],
                                                       rtol=3e-4, atol=3e-5)
    finally:
        dist.destroy_process_group()


class AttentionReferenceTests(unittest.TestCase):
    def test_global_positions_follow_cp_then_sp_and_mirrored_context_chunks(self):
        for row in range(2):
            for column in range(3):
                axes = dict(tp_size=3, tp_rank=column, cp_size=2, cp_rank=row)
                self.assertEqual(attention_reference_tokens(12, **axes), slice(6 * row, 6 * row + 6))
                start = (3 * row + column) * 2
                self.assertEqual(attention_reference_tokens(12, **axes, sequence_parallel=True),
                                 slice(start, start + 2))
        for rank, indices in enumerate(((0, 1, 10, 11), (2, 3, 8, 9), (4, 5, 6, 7))):
            self.assertEqual(attention_reference_tokens(12, cp_size=3, cp_rank=rank, layout="dual_chunk_swap"),
                             indices)

    def test_invalid_coordinates_and_partial_chunks_fail_before_tensor_setup(self):
        for length, options in ((0, {}), (True, {}), (8, {"tp_size": False}), (8, {"tp_rank": 1}),
                                (8, {"cp_size": 0}), (8, {"cp_rank": -1}), (8, {"sequence_parallel": 1}),
                                (8, {"layout": "other"}), (9, {"cp_size": 2}),
                                (9, {"tp_size": 2, "sequence_parallel": True}),
                                (9, {"cp_size": 3, "layout": "dual_chunk_swap"}),
                                (8, {"sequence_parallel": True, "layout": "dual_chunk_swap"})):
            with self.subTest(length=length, options=options), self.assertRaises((TypeError, ValueError)):
                attention_reference_tokens(length, **options)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_eager_reference_covers_tp_cp_and_sequence_shards_with_all_gradients(self):
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo unavailable")
        root = Path(__file__).resolve().parents[1]
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="tierweave-attention-reference-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_attention_parallel_reference", "worker",
                 str(rank), rendezvous],
                cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            ) for rank in range(4)]
            try:
                outputs = [worker.communicate(timeout=60)[0] for worker in workers]
                self.assertTrue(all(worker.returncode == 0 for worker in workers), "\n".join(outputs))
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

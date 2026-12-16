"""Logical projections and real borrowed-group component comparisons."""
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    test = unittest.TestCase()
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        def compare(workload, *names, **options):
            item = get_benchmark(gpt, workload)
            with torch.inference_mode(), torch.autocast("cpu"):
                report = run_benchmark(item.case(**options), ["functional", *names],
                                       warmup=0, repeats=2, verify_timed=True)
            expected = ["reference"] + ["passed"] * (1 + len(names))
            test.assertEqual([result.status for result in report.results], expected,
                             [(result.candidate, result.reason) for result in report.results])
            test.assertTrue(all(len(result.seconds) == 2 for result in report.results[1:]))
            return {check.name for check in report.results[-1].checks}

        rng = torch.get_rng_state()
        groups = [dist.new_group(ranks) for ranks in ([0, 1], [2, 3], [0, 2], [1, 3])]
        axes = {"tp_group": groups[rank // 2], "cp_group": groups[2 + rank % 2]}
        checks = compare("attention.parallel", "tensor_context_parallel", layout="tp_cp",
                         tp_size=2, sequence_parallel=True, resources=axes)
        test.assertIn("projection.bias_gradient", checks)
        checks = compare("attention.parallel", "context_parallel", layout="cp", mode="prefill")
        test.assertEqual(checks, {"output"})
        tp = ["tensor_parallel"]
        if importlib.util.find_spec("torch.distributed.tensor.parallel") is not None:
            tp.append("torch_tensor_parallel")
        compare("attention.parallel", *tp, sequence_parallel=True, process_group=axes["tp_group"])
        for activation in ("gelu", "swiglu"):
            checks = compare(f"ffn.dense.parallel.{activation}", f"tensor_parallel_{activation}", bias=False)
            test.assertIn("input_gradient", checks)
            test.assertEqual("gate.weight_gradient" in checks, activation == "swiglu")
        checks = compare("ffn.moe.parallel.gelu", "expert_parallel", batch_size=1, sequence_length=7)
        test.assertIn("router.weight_gradient", checks)
        compare("ffn.moe.parallel.gelu", "expert_parallel", routing="hot", batch_size=1, sequence_length=1)
        compare("ffn.moe.parallel.gelu", "expert_parallel", routing="spread", batch_size=1, sequence_length=9)
        checks = compare("ffn.moe.parallel.gelu", "replicated_expert_parallel", replicated=True,
                         mode="decode", batch_size=1, sequence_length=1)
        test.assertEqual(checks, {"output"})
        moe = get_benchmark(gpt, "ffn.moe.parallel.gelu")
        report = run_benchmark(moe.case(), moe.candidates, warmup=0, repeats=1, mode="both")
        results = {row.candidate: row for row in report.results}
        test.assertTrue(report.passed)
        test.assertEqual(results["replicated_expert_parallel"].status, "not_applicable")
        test.assertIn("logical_expert_load", results["expert_parallel"].metadata)

        item = get_benchmark(gpt, "attention.parallel")
        resources = axes if rank else {}
        case = item.case(layout="tp_cp", tp_size=2, resources=resources)
        report = run_benchmark(case, ["context_parallel", "tensor_context_parallel"], warmup=0, repeats=1)
        test.assertEqual([r.status for r in report.results], ["reference", "not_applicable", "not_applicable"])
        test.assertIn("caller-owned", report.results[-1].reason)
        test.assertTrue(torch.equal(rng, torch.get_rng_state()))
        dist.barrier(group=axes["cp_group"])
    finally:
        dist.destroy_process_group()


class ParallelComponentTests(unittest.TestCase):
    def test_declarations_are_lazy_and_select_matching_mathematics(self):
        for activation in ("gelu", "swiglu"):
            for family in ("dense", "moe"):
                item = get_benchmark(gpt, f"ffn.{family}.parallel.{activation}")
                self.assertTrue(item.distributed)
                self.assertEqual(item.logical.workload, f"ffn.{family}.{activation}")
                self.assertEqual(item.declaration.requires_buffer, family == "moe" and activation == "swiglu")
        item = get_benchmark(gpt, "attention.parallel")
        for options in (dict(layout="ep"), dict(layout="cp", sequence_parallel=True), dict(mode="decode"),
                        dict(layout="tp_cp"), dict(tp_size=2), dict(resources="group"), dict(batch_size=0)):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                item.case(**options)
        with self.assertRaisesRegex(ValueError, "Replicated"):
            get_benchmark(gpt, "ffn.moe.parallel.gelu").case(replicated=True)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_full_history_and_global_experts_without_a_process_group(self):
        import torch

        item = get_benchmark(gpt, "attention.parallel")
        full = item.reference_outputs(size=3)
        cp = item.reference_outputs(size=3, rank=1, layout="dual_chunk_swap")
        torch.testing.assert_close(cp["output"], full["output"][:, (2, 3, 8, 9)])
        torch.testing.assert_close(cp["input_gradient"], full["input_gradient"][:, (2, 3, 8, 9)])
        self.assertEqual(full["qkv.weight_gradient"].shape, (96, 96))
        self.assertEqual(cp["qkv.weight_gradient"].shape, (288, 96))
        with self.assertRaisesRegex(ValueError, "rectangle"):
            item.reference_outputs(size=3, layout="tp_cp", tp_size=2)
        item = get_benchmark(gpt, "ffn.moe.parallel.swiglu")
        local = item.reference_outputs(size=3, rank=1, routing="hot")
        self.assertEqual(local["output"].dtype, torch.float32)
        self.assertNotIn("experts.0.up.weight_gradient", local)
        self.assertFalse(local["experts.4.up.weight_gradient"].count_nonzero())
        spread = item.reference_outputs(size=3, rank=1, routing="spread")
        self.assertTrue(spread["experts.4.up.weight_gradient"].count_nonzero())
        self.assertFalse(spread["experts.7.up.weight_gradient"].count_nonzero())
        with self.assertRaisesRegex(ValueError, "Spread"):
            item.reference_outputs(size=3, num_experts=3, routing="spread")
        with self.assertRaisesRegex(ValueError, "num_experts"):
            item.reference_outputs(size=3, num_experts=4)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_group_training_inference_and_unavailable_layouts(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "group").as_uri(),), nprocs=4)

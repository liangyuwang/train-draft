"""Check the same global nanoGPT update through the manifest and group runner."""
from datetime import timedelta
import importlib.util
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import parallel_training
from tierweave.benchmarking import BenchmarkRegistry, run_benchmark, run_manifest


_MANIFEST = Path(__file__).resolve().parents[1] / "examples/benchmarking/parallel_training.json"


def _registry():
    registry = BenchmarkRegistry()
    parallel_training.register_parallel_training(registry)
    return registry


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist

    test = unittest.TestCase()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        python_rng, torch_rng = random.getstate(), torch.get_rng_state()
        with torch.inference_mode(), torch.autocast("cpu"):
            suite = run_manifest(_MANIFEST, registry=_registry(), warmup=0, repeats=2, verify_timed=True)
        for report in suite.reports:
            test.assertEqual([r.status for r in report.results], ["reference", "passed", "passed"],
                             [(r.candidate, r.reason) for r in report.results])
            test.assertEqual(report.conditions["sample_duration"], "maximum across group ranks")
            test.assertEqual(report.performance_baseline, "torch_adamw")
            test.assertEqual(len(report.results[-1].seconds), 2)
            test.assertEqual({check.name for check in report.results[-1].checks},
                             {"loss", "weight", "master", "first_moment", "second_moment"})
        test.assertTrue(suite.passed)
        test.assertTrue(torch.equal(torch_rng, torch.get_rng_state()))
        test.assertEqual(python_rng, random.getstate())
        published = parallel_training._published

        def corrupt(*args):
            values = published(*args)
            if rank:
                values["second_moment"][0] += 1
            return values

        with patch.object(parallel_training, "_published", corrupt):
            case = parallel_training.parallel_training_case(optimizer_shard_size=1)
            report = run_benchmark(case, ["torch_adamw", "tierweave"], warmup=0, repeats=1)
        result = report.results[-1]
        test.assertEqual(result.status, "mismatch")
        test.assertEqual(result.metadata["failed_ranks"], [1])
        test.assertEqual([c.name for c in result.checks if not c.passed], ["second_moment"])
        case = parallel_training.parallel_training_case(dp=4)
        report = run_benchmark(case, ["torch_adamw", "tierweave"], warmup=0, repeats=1)
        test.assertEqual([r.status for r in report.results], ["not_applicable", "not_run", "not_run"])
        dist.barrier()
    finally:
        dist.destroy_process_group()


class ParallelTrainingBenchmarkTests(unittest.TestCase):
    def test_manifest_validation_needs_no_runtime(self):
        registry = _registry()
        self.assertEqual(registry.distributed_workloads, {"training.nanogpt.parallel"})
        with patch.object(parallel_training, "make_session", side_effect=AssertionError):
            self.assertTrue(registry.resolve(_MANIFEST, name="training_tp_sp",
                                            overrides={"parameters": {"cp": 2, "num_layers": 2}}))
            for bad in ({"global_batch_size": 3}, {"microbatches": 0}, {"tp": True}, {"dp": 0},
                        {"sequence_parallel": True}, {"ep": 2}, {"optimizer_shard_size": 3},
                        {"tp": 2, "ep": 2, "num_experts": 4}, {"cp": 3}, {"tp": 3, "num_heads": 2}):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    registry.resolve(_MANIFEST, name="training_dp", overrides={"parameters": bad})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_parallel_steps_reset_ownership_and_failure_reporting(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, ((Path(directory) / "group").as_uri(),), nprocs=2)

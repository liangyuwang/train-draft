"""Compare completed runtime schedules without assuming a hardware speedup."""
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from examples.benchmarking.catalog import build_registry
from examples.benchmarking.workloads import overlap
from tierweave.benchmarking import run_manifest


_MANIFEST = Path(overlap.__file__).parents[1] / "overlap.json"


def _worker(rank, rendezvous):
    import torch
    import torch.distributed as dist
    from tierweave.runtime import Communicator

    test = unittest.TestCase()
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        rng = torch.get_rng_state()
        registry = build_registry()
        suite = run_manifest(_MANIFEST, registry=registry, warmup=1, repeats=2, verify_timed=True)
        test.assertTrue(suite.passed)
        anchor, serial, concurrent, queues = suite.reports[0].results
        test.assertEqual([r.status for r in (anchor, serial, concurrent, queues)],
                         ["reference", "passed", "passed", "not_applicable"])
        test.assertFalse(serial.metadata["independent_compute"])
        test.assertTrue(concurrent.metadata["independent_compute"])
        test.assertEqual({c.name for c in concurrent.checks}, {"left", "right", "projection"})
        test.assertEqual(len(concurrent.seconds), 2)
        test.assertTrue(torch.equal(rng, torch.get_rng_state()))

        original = Communicator.all_reduce

        def corrupt(self, context, tensor, *, group):
            if rank and group == "right":
                tensor.add_(1)
            return original(self, context, tensor, group=group)

        with patch.object(Communicator, "all_reduce", corrupt):
            failed = run_manifest(_MANIFEST, registry=registry, warmup=0, repeats=1, verify_timed=True)
        test.assertFalse(failed.passed)
        for result in failed.reports[0].results[1:3]:
            test.assertEqual([check.name for check in result.checks if not check.passed], ["right"])
        dist.barrier()
    finally:
        dist.destroy_process_group()


class OverlapBenchmarkTests(unittest.TestCase):
    def test_invalid_dimensions_are_rejected_without_setup(self):
        registry = build_registry()
        self.assertIn("runtime.communication_overlap", registry.distributed_workloads)
        for options in ({"elements": 0}, {"rows": False}, {"width": -1}):
            with self.assertRaises(ValueError):
                registry.resolve(_MANIFEST, name="communication_overlap", overrides={"parameters": options})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "Requires PyTorch")
    def test_completed_schedules_and_independent_reduction_checks(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Requires Gloo")
        with TemporaryDirectory() as directory:
            mp.spawn(_worker, args=((Path(directory) / "group").as_uri(),), nprocs=2)

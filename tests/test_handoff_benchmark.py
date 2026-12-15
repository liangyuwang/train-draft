"""Staging budget comparisons exercise the real publication and fresh inference stores."""
from dataclasses import replace
from datetime import timedelta
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from examples.benchmarking.workloads import handoff
from tierweave.benchmarking import BenchmarkRegistry, run_manifest


MANIFEST = Path(handoff.__file__).parents[1] / "handoff.json"


def _registry():
    registry = BenchmarkRegistry()
    handoff.register_handoff(registry)
    return registry


def _worker(rank, size, rendezvous):
    import torch
    import torch.distributed as dist

    test = unittest.TestCase()
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=size, init_method=rendezvous, timeout=timedelta(seconds=45))
    try:
        suite = run_manifest(MANIFEST, registry=_registry(), warmup=1, repeats=2, verify_timed=True)
        test.assertTrue(suite.passed)
        reference, full, bounded = suite.reports[0].results
        test.assertEqual(reference.seconds, ())
        test.assertEqual(full.metadata["target_count"], size - 1)
        test.assertLess(bounded.metadata["staging_bytes"], full.metadata["staging_bytes"])
        for result in (full, bounded):
            test.assertEqual(result.metadata["checked_rank"], 1)
            test.assertLessEqual(result.metadata["staging_bytes"], result.metadata["max_staging_bytes"])
            test.assertEqual(len(result.seconds), 2)
            test.assertIn("blocks.0.attention.qkv.weight", {c.name for c in result.checks})
            test.assertTrue(all(check.passed for check in result.checks))

        # One receiver reporting an old generation must invalidate the same sample everywhere.
        bind = handoff.weight_handoff.bind

        def stale(**kwargs):
            link = bind(**kwargs)
            if rank == size - 1:
                receive = link.receive
                link.receive = lambda: replace(receive(), version=0)
            return link

        with patch.object(handoff.weight_handoff, "bind", stale):
            failure = run_manifest(MANIFEST, registry=_registry(), warmup=0, repeats=1, verify_timed=True)
        test.assertFalse(failure.passed)
        for result in failure.reports[0].results[1:]:
            test.assertEqual(result.status, "mismatch")
            test.assertEqual(result.metadata["failed_ranks"], [size - 1])
            test.assertIn("fresh version", result.reason)
    finally:
        dist.destroy_process_group()


class HandoffBenchmarkTests(unittest.TestCase):
    def test_manifest_requires_distributed_execution_and_real_fp32_capacity(self):
        with patch.dict("sys.modules", {"torch": None}):
            registry = _registry()
            self.assertEqual(registry.distributed_workloads, {"inference.weight_handoff"})
            self.assertEqual(len(registry.resolve(MANIFEST)), 1)
            for value in (0, 3, True):
                with self.assertRaises(ValueError):
                    registry.resolve(MANIFEST, name="weight_handoff", overrides={
                        "parameters": {"max_staging_bytes": value}})

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is unavailable")
    def test_real_published_generations_across_gloo(self):
        import torch.distributed as dist
        import torch.multiprocessing as mp

        if not dist.is_available() or not dist.is_gloo_available():
            self.skipTest("Gloo is unavailable")
        with tempfile.TemporaryDirectory(prefix="tierweave-benchmark-handoff-") as directory:
            rendezvous = (Path(directory) / "rendezvous").as_uri()
            mp.spawn(_worker, args=(3, rendezvous), nprocs=3, join=True)

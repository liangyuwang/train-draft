"""Metadata-only and selective DCP reads across saved/current rank layouts."""
from contextlib import ExitStack
from dataclasses import FrozenInstanceError, replace
from datetime import timedelta
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import warnings

from tierweave.training.checkpointing import dcp_backend
from tierweave.training.checkpointing.contracts import CheckpointError
from tierweave.training.checkpointing.tensor_references import TensorRead, TensorReference


def _read_worker(rank, rendezvous, directory):
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        catalogue = dcp_backend.prepare_catalogue(directory, world_size=3)
        sources = dcp_backend.load_catalogue(catalogue, process_group=dist.group.WORLD)
        assert set(sources) == {0, 1, 2}
        request = ({"from_old_rank_two": TensorRead(sources[2]["weight"], (1, 2), (2, 3))}
                   if rank == 0 else {})
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Detected mismatched keys in state dict")
            loaded = dcp_backend.load_reads(dcp_backend.prepare_reads(catalogue, request),
                                            process_group=dist.group.WORLD)
        if rank == 0:
            expected = (torch.arange(20).reshape(4, 5) + 200)[1:3, 2:5]
            torch.testing.assert_close(loaded["from_old_rank_two"], expected, rtol=0, atol=0)
        else:
            assert loaded == {}
        # Every reader can have an empty request in an audit round as well.
        assert dcp_backend.load_reads(dcp_backend.prepare_reads(catalogue, {}),
                                      process_group=dist.group.WORLD) == {}
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class CheckpointReshardIOTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-reshard-io-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def save_world(self, count):
        import torch.distributed.checkpoint as dcp

        payloads = {rank: {"rank": rank, "weight": self.torch.arange(20).reshape(4, 5) + rank * 100,
                          "other": self.torch.ones(1000), "nested": ({"a.b": self.torch.tensor(3.)}, [], ())}
                    for rank in range(count)}
        # The persisted format is identical whether ranks save independently
        # or one CPU writer produces this small deterministic test fixture.
        dcp.save({"rank_state": {f"rank_{rank:05d}": dcp_backend._encode(payload)
                                 for rank, payload in payloads.items()}}, checkpoint_id=self.root)
        return payloads

    def test_catalogue_reads_only_structure_and_preserves_tensor_identity(self):
        from torch.distributed.checkpoint.planner import LoadItemType

        self.save_world(3)
        with patch.object(self.torch, "empty", side_effect=AssertionError("metadata allocated tensor payload")):
            catalogue = dcp_backend.prepare_catalogue(self.root, world_size=3)
        read_plans = []
        read = catalogue.reader.read_data

        def observe(plan, planner):
            read_plans.extend(plan.items)
            return read(plan, planner)

        with patch.object(catalogue.reader, "read_data", side_effect=observe):
            sources = dcp_backend.load_catalogue(catalogue)
        self.assertEqual(len(read_plans), 3)
        self.assertTrue(all(item.type == LoadItemType.BYTE_IO for item in read_plans))
        for rank, source in sources.items():
            ref = source["weight"]
            self.assertEqual(ref, TensorReference(rank, "00000000", (4, 5), "int64"))
            self.assertEqual(ref.nbytes, 160)
            self.assertEqual(source["nested"][1:], ([], ()))
            self.assertIsInstance(source["nested"][0]["a.b"], TensorReference)
            with self.assertRaises(FrozenInstanceError):
                ref.rank = 9
        self.assertEqual(len({source["weight"] for source in sources.values()}), 3)

    def test_selected_reads_use_requested_sources_regions_and_independent_targets(self):
        from torch.distributed.checkpoint.planner import LoadItemType

        expected = self.save_world(2)
        catalogue = dcp_backend.prepare_catalogue(self.root, world_size=2)
        sources = dcp_backend.load_catalogue(catalogue)
        requests = {
            "upper": TensorRead(sources[1]["weight"], (0, 1), (2, 3)),
            "lower": TensorRead(sources[1]["weight"], (2, 0)),
            "scalar": TensorRead(sources[0]["nested"][0]["a.b"]),
        }
        staging = dcp_backend.prepare_reads(catalogue, requests)
        self.assertEqual(staging.state["upper"].shape, (2, 3))
        self.assertEqual(requests["upper"].nbytes, 48)
        observed = []
        read = catalogue.reader.read_data

        def observe(plan, planner):
            observed.extend(plan.items)
            return read(plan, planner)

        with patch.object(catalogue.reader, "read_data", side_effect=observe):
            loaded = dcp_backend.load_reads(staging)
        self.assertEqual(len(observed), 3)
        self.assertTrue(all(item.type == LoadItemType.TENSOR for item in observed))
        self.assertEqual({item.storage_index.fqn for item in observed},
                         {request.reference.fqn for request in requests.values()})
        self.torch.testing.assert_close(loaded["upper"], expected[1]["weight"][:2, 1:4], rtol=0, atol=0)
        self.torch.testing.assert_close(loaded["lower"], expected[1]["weight"][2:, :], rtol=0, atol=0)
        self.torch.testing.assert_close(loaded["scalar"], expected[0]["nested"][0]["a.b"], rtol=0, atol=0)
        loaded["upper"].zero_()
        self.assertEqual(loaded["lower"][0, 0].item(), 110)

    def test_empty_tensor_and_empty_requests_are_valid(self):
        dcp_backend.save(self.root, {"empty": self.torch.empty(0, 3)}, rank=0)
        catalogue = dcp_backend.prepare_catalogue(self.root, world_size=1)
        sources = dcp_backend.load_catalogue(catalogue)
        loaded = dcp_backend.load_reads(dcp_backend.prepare_reads(catalogue, {
            "empty": TensorRead(sources[0]["empty"])}))
        self.assertEqual(loaded["empty"].shape, (0, 3))
        self.assertEqual(dcp_backend.load_reads(dcp_backend.prepare_reads(catalogue, {})), {})

    def test_invalid_coordinates_and_forged_sources_fail_before_allocating(self):
        self.save_world(1)
        catalogue = dcp_backend.prepare_catalogue(self.root, world_size=1)
        ref = dcp_backend.load_catalogue(catalogue)[0]["weight"]
        for offsets, lengths in (((-1, 0), None), ((4, 0), (1, 1)), ((0,), None), ((0, 0), (4, 6))):
            with self.subTest(offsets=offsets, lengths=lengths), self.assertRaises(ValueError):
                TensorRead(ref, offsets, lengths)
        for forged in (replace(ref, rank=7), replace(ref, shape=(3, 5)), replace(ref, dtype="float32")):
            with self.subTest(forged=forged), patch.object(self.torch, "empty", side_effect=AssertionError("allocated")):
                with self.assertRaisesRegex(ValueError, "source catalogue"):
                    dcp_backend.prepare_reads(catalogue, {"forged": TensorRead(forged)})
        with self.assertRaisesRegex(ValueError, "rank state"):
            dcp_backend.prepare_catalogue(self.root, world_size=2)

    def test_catalogue_rejects_unreferenced_tensor_slots_and_nonfinite_scalars(self):
        import torch.distributed.checkpoint as dcp

        for index, structure in enumerate((["dict", []], ["scalar", float("nan")])):
            directory = self.root / str(index)
            dcp.save({"rank_state": {"rank_00000": {
                "structure": json.dumps(structure), "tensors": {"00000000": self.torch.ones(2)},
            }}}, checkpoint_id=directory)
            with self.subTest(structure=structure), self.assertRaises(CheckpointError):
                dcp_backend.load_catalogue(dcp_backend.prepare_catalogue(directory, world_size=1))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy is required for Gloo object planning")
    def test_saved_three_rank_catalogue_loads_on_two_ranks_with_empty_requests(self):
        self.save_world(3)
        environment = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        rendezvous = (self.root / "rendezvous").as_uri()
        paths = [self.root / f"rank{rank}.log" for rank in range(2)]
        with ExitStack() as stack:
            logs = [stack.enter_context(path.open("w")) for path in paths]
            workers = [subprocess.Popen(
                [sys.executable, "-B", "-m", "tests.test_checkpoint_reshard_io", "worker", str(rank),
                 rendezvous, str(self.root)], cwd=Path(__file__).resolve().parents[1], env=environment,
                stdout=logs[rank], stderr=subprocess.STDOUT, text=True,
            ) for rank in range(2)]
            try:
                deadline = time.monotonic() + 60
                while any(worker.poll() is None for worker in workers):
                    if any(worker.returncode not in (None, 0) for worker in workers):
                        break
                    if time.monotonic() >= deadline:
                        self.fail("Worker timeout:\n" + "\n".join(path.read_text() for path in paths))
                    time.sleep(.05)
                self.assertTrue(all(worker.returncode == 0 for worker in workers),
                                "\n".join(path.read_text() for path in paths))
            finally:
                for worker in workers:
                    if worker.poll() is None:
                        worker.kill()
                    worker.communicate(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        _read_worker(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    else:
        unittest.main()

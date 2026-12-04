"""PyTorch-owned asynchronous writes of already isolated CPU checkpoints."""
from concurrent.futures import Future
import importlib.util
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from tierweave.training.checkpointing import dcp_backend
from tierweave.training.checkpointing.contracts import CheckpointError


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires an existing PyTorch runtime")
class DCPAsyncBackendTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tierweave-dcp-async-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_real_async_save_returns_while_writer_is_blocked_and_keeps_staged_storage(self):
        import torch
        import torch.distributed.checkpoint as dcp

        entered, release = threading.Event(), threading.Event()
        payload = {"weight": torch.arange(12).reshape(3, 4).T, "progress": (4, {})}
        original_write = dcp.FileSystemWriter.write_data
        original_async = dcp.async_save
        main_thread = threading.get_ident()
        observed = {}

        def submit(state_dict, *, storage_writer, **kwargs):
            staged = storage_writer.stage(state_dict)
            self.assertIs(staged, state_dict)
            self.assertIs(staged["rank_state"], payload)
            self.assertEqual(staged["rank_state"]["weight"].data_ptr(), payload["weight"].data_ptr())
            self.assertFalse(storage_writer.should_synchronize_after_execute)
            return original_async(state_dict, storage_writer=storage_writer, **kwargs)

        def delayed_write(writer, plan, planner):
            observed["thread"] = threading.get_ident()
            observed["tensor"] = planner.state_dict["rank_state.rank_00000.tensors.00000000"]
            entered.set()
            if not release.wait(10):
                raise TimeoutError("Test did not release the DCP writer")
            return original_write(writer, plan, planner)

        future = None
        try:
            with patch.object(dcp, "async_save", side_effect=submit) as async_call, \
                 patch.object(dcp.FileSystemWriter, "write_data", delayed_write):
                future = dcp_backend.async_save(self.root, payload, rank=0)
                self.assertTrue(entered.wait(10))
                self.assertFalse(future.done())
                self.assertNotEqual(observed["thread"], main_thread)
                self.assertEqual(observed["tensor"].data_ptr(), payload["weight"].data_ptr())
                async_call.assert_called_once()
                release.set()
                metadata = dcp_backend.wait_save(future)
                self.assertIsInstance(metadata, dcp.Metadata)
        finally:
            release.set()
            if future is not None:
                future.result(timeout=10)
        restored = dcp_backend.load(dcp_backend.prepare_load(self.root, rank=0))
        torch.testing.assert_close(restored["weight"], payload["weight"], rtol=0, atol=0)
        self.assertEqual(restored["progress"], payload["progress"])

    def test_background_write_failure_is_normalized(self):
        import torch
        import torch.distributed.checkpoint as dcp

        with patch.object(dcp.FileSystemWriter, "write_data", side_effect=OSError("injected async disk failure")):
            future = dcp_backend.async_save(self.root, {"weight": torch.ones(2)}, rank=0)
            with self.assertRaisesRegex(CheckpointError, "injected async disk failure"):
                dcp_backend.wait_save(future)
        self.assertFalse((self.root / ".metadata").exists())

    def test_submission_errors_are_normalized_without_swallowing_interrupts(self):
        import torch.distributed.checkpoint as dcp

        for error in (OSError("submit failed"), dcp.CheckpointException("submit failed", {})):
            with self.subTest(error=type(error)), patch.object(dcp, "async_save", side_effect=error):
                with self.assertRaisesRegex(CheckpointError, "submission failed"):
                    dcp_backend.async_save(self.root, {}, rank=0)
        with patch.object(dcp, "async_save", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                dcp_backend.async_save(self.root, {}, rank=0)

    def test_completion_errors_are_normalized_without_swallowing_interrupts(self):
        import torch.distributed.checkpoint as dcp

        for error in (OSError("future failed"), dcp.CheckpointException("future failed", {})):
            with self.subTest(error=type(error)):
                future = Future()
                future.set_exception(error)
                with self.assertRaisesRegex(CheckpointError, "DCP async save failed"):
                    dcp_backend.wait_save(future)
        future = Future()
        future.set_exception(KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            dcp_backend.wait_save(future)


if __name__ == "__main__":
    unittest.main()

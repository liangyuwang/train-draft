"""Bounded control protocol, rank agreement and borrowed-group lifetime."""
from importlib import util
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


BACKEND = "tierweave.inference.backends.distributed"


class DistributedBackendImportTests(unittest.TestCase):
    def test_import_is_inert(self):
        script = """
import sys
class Guard:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch':
            raise AssertionError(fullname)
sys.meta_path.insert(0, Guard())
from tierweave.inference.backends.distributed import DistributedInferenceBackend
"""
        result = subprocess.run([sys.executable, "-B", "-c", script], capture_output=True,
                                text=True, cwd=Path(__file__).resolve().parents[1], timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class DistributedBackendTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.communication import GroupSpec

        self.torch = torch
        self.group = GroupSpec("tp", "tp", (2, 5))
        self.handle = object()
        self.dist = SimpleNamespace(group=SimpleNamespace(WORLD=object()),
            is_initialized=mock.Mock(return_value=True), get_rank=mock.Mock(return_value=0),
            get_process_group_ranks=mock.Mock(side_effect=AssertionError("membership scan")),
            destroy_process_group=mock.Mock(side_effect=AssertionError("borrowed group destroyed")))
        self.packets = []
        self.peer = None
        self.binding = SimpleNamespace(process_group=self.handle, dist=self.dist,
            local_rank=0, backend="gloo", all_gather=mock.Mock(side_effect=self.gather))

    def gather(self, outputs, value):
        self.packets.append(value.tolist())
        for output in outputs:
            output.copy_(value)
        if self.peer is not None:
            peer = list(self.peer)
            peer[0] = value[0].item()
            outputs[1].copy_(self.torch.tensor(peer, dtype=self.torch.int64))

    def backend(self, *, cleanup=True):
        from tierweave.inference.backends.distributed import DistributedInferenceBackend

        with mock.patch(f"{BACKEND}.bind_communication", return_value=self.binding) as bind, \
                mock.patch.object(self.torch.cuda, "current_device", side_effect=AssertionError("CUDA probe")):
            backend = DistributedInferenceBackend(self.group, self.handle,
                SimpleNamespace(device=self.torch.device("cpu")))
        bind.assert_called_once_with(self.handle, group_spec=self.group, operations=("all_gather",))
        if cleanup:
            self.addCleanup(backend.close)
        return backend

    def test_storage_reuse_and_borrowed_group_lifetime(self):
        backend = self.backend()
        storage, outputs = backend._storage, backend._outputs
        expected_bytes = (self.group.size + 1) * 48
        self.assertEqual(backend.rank, 0)
        self.assertFalse(backend.failed)
        self.assertEqual(backend.nbytes, expected_bytes)
        self.assertEqual(storage.pool.allocated_bytes, expected_bytes)
        with mock.patch(f"{BACKEND}.bind_communication", side_effect=AssertionError("rediscovery")):
            backend.agree("configuration", ("gpt", "tp", 2))
            backend.agree("prefill", (("first",), (0,), 3), tokens=self.torch.tensor([[1, 7]]))
            backend.agree("decode", (("first",), (2,), 3), tokens=self.torch.tensor([[9]]))
        self.assertIs(backend._storage, storage)
        self.assertIs(backend._outputs, outputs)
        self.assertEqual([row[0] for row in self.packets], [0, 1, 2])
        self.assertEqual(backend.nbytes, expected_bytes)
        self.dist.get_process_group_ranks.assert_not_called()
        backend.close()
        backend.close()
        self.assertEqual(backend.nbytes, 0)
        self.assertTrue(storage.released)
        self.assertEqual(storage.pool.allocated_bytes, 0)
        self.dist.destroy_process_group.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            backend.check()

    def test_different_phase_ids_lengths_version_or_tokens_rejected(self):
        backend = self.backend()
        base = ("decode", (("s",), (3,), 8), self.torch.tensor([[7]]))
        backend.agree(base[0], base[1], tokens=base[2])

        self.peer = self.packets[-1]
        cases = (("prefill", base[1], base[2]),
                 ("decode", (("other",), (3,), 8), base[2]),
                 ("decode", (("s",), (4,), 8), base[2]),
                 ("decode", (("s",), (3,), 9), base[2]),
                 ("decode", base[1], self.torch.tensor([[11]])))
        for stage, descriptor, tokens in cases:
            with self.subTest(stage=stage, descriptor=descriptor, tokens=tokens):
                with self.assertRaisesRegex(RuntimeError, "on ranks \\[5\\]"):
                    backend.agree(stage, descriptor, tokens=tokens)
        # Input mismatch completed its vote; it does not poison the transport.
        backend.agree(base[0], base[1], tokens=base[2])

    def test_static_configuration_mismatch_is_rejected(self):
        backend = self.backend()
        backend.agree("configuration", ("gpt", ("tp", 2), "float32", 64))
        self.peer = self.packets[-1]
        with self.assertRaisesRegex(RuntimeError, "configuration differs"):
            backend.agree("configuration", ("gpt", ("tp", 2), "float32", 128))

    def test_local_and_remote_failures_are_collectively_visible(self):
        backend = self.backend()
        cause = ValueError("cache capacity exhausted")
        with self.assertRaisesRegex(RuntimeError, "ranks \\[2, 5\\]") as caught:
            backend.agree("preflight", error=cause)
        self.assertIs(caught.exception.__cause__, cause)
        self.peer = [0, 1, 0, 0, 0, 0]
        with self.assertRaisesRegex(RuntimeError, "ranks \\[5\\]"):
            backend.agree("completed")

    def test_invalid_descriptor_and_token_types_enter_failure_vote(self):
        backend = self.backend()
        cases = ((object(), None), ((), self.torch.tensor([[1.0]])),
                 ((), self.torch.tensor([1])))
        for descriptor, tokens in cases:
            with self.subTest(descriptor=descriptor):
                before = self.binding.all_gather.call_count
                with self.assertRaisesRegex(RuntimeError, "failed on ranks"):
                    backend.agree("preflight", descriptor, tokens=tokens)
                self.assertEqual(self.binding.all_gather.call_count, before + 1)

    def test_group_lifecycle_guard_is_bounded(self):
        backend = self.backend()
        world = self.dist.group.WORLD
        self.dist.group.WORLD = object()
        with self.assertRaisesRegex(RuntimeError, "lifecycle changed"):
            backend.check()
        self.dist.group.WORLD = world
        self.dist.get_rank.return_value = -1
        with self.assertRaisesRegex(RuntimeError, "no longer registered"):
            backend.check()
        self.dist.get_process_group_ranks.assert_not_called()
        self.binding.all_gather.assert_not_called()

    def test_transport_failure_keeps_unconfirmed_storage_owned(self):
        backend = self.backend(cleanup=False)
        self.binding.all_gather.side_effect = RuntimeError("collective timed out")
        with self.assertRaisesRegex(RuntimeError, "collective timed out"):
            backend.agree("completed")
        self.assertTrue(backend.failed)
        with self.assertRaisesRegex(RuntimeError, "buffers remain retained"):
            backend.close()
        self.assertFalse(backend._storage.released)
        self.assertGreater(backend.nbytes, 0)
        with self.assertRaisesRegex(RuntimeError, "transport failed"):
            backend.agree("next")
        self.dist.destroy_process_group.assert_not_called()

    def test_native_context_checks_protocol_and_retains_owner(self):
        from tierweave.core.fused import FusedOpContract
        from tierweave.core.graph import Lane
        from tierweave.inference.backends.distributed import (
            NATIVE_DISTRIBUTED_FORWARD, NATIVE_PIPELINE_TRANSFER, native_distributed_fused_implementations)

        backend = self.backend()
        context = SimpleNamespace(lane=Lane.COMPUTE, communication_order=0,
            fused=FusedOpContract(NATIVE_DISTRIBUTED_FORWARD, self.group.name, "model-signature"),
            retain=mock.Mock())
        backend.validate_context(context, signature="model-signature")
        context.retain.assert_called_once_with(backend, self.handle)
        with self.assertRaisesRegex(ValueError, "prepared compute communication contract"):
            backend.validate_context(context, signature="changed")
        implementation, transfer = native_distributed_fused_implementations()
        self.assertEqual(implementation.protocol, NATIVE_DISTRIBUTED_FORWARD)
        self.assertEqual(implementation.lanes, (Lane.COMPUTE,))
        self.assertIsNone(implementation.launch_domain)
        self.assertIsNone(implementation.finalize(context))
        self.assertEqual(transfer.protocol, NATIVE_PIPELINE_TRANSFER)
        self.assertEqual(transfer.lanes, (Lane.COMM,))


if __name__ == "__main__":
    unittest.main()

"""Shared storage version access does not prescribe payload initialization."""
import importlib.util
import mmap
import os
import threading
import unittest
from unittest.mock import patch

from tierweave.runtime.host_memory import HostArena


@unittest.skipUnless(os.name == "posix" and importlib.util.find_spec("torch"),
                     "Requires POSIX shared memory and existing PyTorch")
class HostArenaTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        self.arena = HostArena.create(4, torch.float32)
        self.addCleanup(self.arena.close)

    def test_size_uses_dtype_metadata_without_allocating_a_temporary_tensor(self):
        with patch.object(self.torch, "empty", side_effect=AssertionError("Unexpected allocation")):
            arena = HostArena.create(7, "bfloat16")
        self.addCleanup(arena.close)
        self.assertEqual(arena._mapping.size(), HostArena._HEADER_BYTES + 14)
        self.assertEqual(arena.tensor.device.type, "cpu")

    def test_version_publication_and_rewind_preserve_payload(self):
        arena = self.arena
        with arena.lock():
            self.assertEqual(arena.read_version(), -1)
            self.torch.testing.assert_close(arena.tensor, self.torch.zeros(4))
            arena.tensor.copy_(self.torch.tensor([1.0, -2.0, 3.0, 4.0]))
            expected = arena.tensor.clone()
            for version in (0, 7, 7, 2, -1, 2 ** 63 - 1):
                with self.subTest(version=version):
                    arena.write_version(version)
                    self.assertEqual(arena.read_version(), version)
                    self.torch.testing.assert_close(arena.tensor, expected, rtol=0, atol=0)

    def test_invalid_versions_leave_header_and_payload_unchanged(self):
        arena = self.arena
        with arena.lock():
            arena.write_version(8)
            arena.tensor.fill_(3)
            for version in (True, False, None, 1.0, "1", -2, 2 ** 63):
                with self.subTest(version=version), self.assertRaises(ValueError):
                    arena.write_version(version)
                self.assertEqual(arena.read_version(), 8)
                self.torch.testing.assert_close(arena.tensor, self.torch.full((4,), 3.0))

    def test_version_access_requires_lock_and_rejects_closed_arena(self):
        arena = self.arena
        for access in (arena.read_version, lambda: arena.write_version(0)):
            with self.assertRaisesRegex(RuntimeError, "open, locked"):
                access()
        with arena.lock():
            with arena.lock():
                arena.write_version(4)
            self.assertEqual(arena.read_version(), 4)
            with self.assertRaisesRegex(RuntimeError, "locked host arena"):
                arena.close()
        arena.close()
        for access in (arena.read_version, lambda: arena.write_version(0)):
            with self.assertRaisesRegex(RuntimeError, "open, locked"):
                access()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            with arena.lock():
                pass

    def test_another_threads_lock_does_not_authorize_version_access(self):
        arena = self.arena
        started, finished = threading.Event(), threading.Event()
        errors = []

        def access_without_lock():
            started.set()
            for access in (arena.read_version, lambda: arena.write_version(9)):
                try:
                    access()
                except RuntimeError as error:
                    errors.append(str(error))
            finished.set()

        with arena.lock():
            arena.write_version(2)
            worker = threading.Thread(target=access_without_lock)
            worker.start()
            self.assertTrue(started.wait(2))
            self.assertFalse(finished.wait(0.02))
            self.assertEqual(arena.read_version(), 2)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(errors, ["Version access requires an open, locked host arena"] * 2)
        with arena.lock():
            self.assertEqual(arena.read_version(), 2)

    def test_separate_mapping_observes_published_payload_and_version(self):
        arena = self.arena
        descriptor = os.dup(arena._descriptor)
        mapping = mmap.mmap(descriptor, arena._mapping.size(), access=mmap.ACCESS_WRITE)
        peer = HostArena(self.torch.frombuffer(mapping, dtype=self.torch.float32,
                                             count=4, offset=HostArena._HEADER_BYTES),
                         mapping, descriptor)
        try:
            with arena.lock():
                arena.tensor.fill_(6)
                arena.write_version(12)
            with peer.lock():
                self.assertEqual(peer.read_version(), 12)
                self.torch.testing.assert_close(peer.tensor, self.torch.full((4,), 6.0))
                peer.write_version(-1)
            with arena.lock():
                self.assertEqual(arena.read_version(), -1)
                self.torch.testing.assert_close(arena.tensor, self.torch.full((4,), 6.0))
        finally:
            peer.close()


if __name__ == "__main__":
    unittest.main()

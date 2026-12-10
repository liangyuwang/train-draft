"""Bounded leader commands over the shared distributed inference binding."""
from collections import deque
from importlib import util
from types import SimpleNamespace
import unittest
from unittest import mock

from tierweave.inference.contracts import GenerationRows

BACKEND = "tierweave.inference.backends.distributed"


@unittest.skipUnless(util.find_spec("torch"), "PyTorch is unavailable")
class ServingTransportTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.communication import GroupSpec

        self.torch = torch
        self.group = GroupSpec("tp", "tensor", (2, 5))
        self.messages = deque()
        self.bindings = []
        self.store = mock.Mock(set=mock.Mock(), wait=mock.Mock(), delete_key=mock.Mock())

    def backend(self, rank, *, cleanup=True, max_query_length=3):
        from tierweave.inference.backends.distributed import DistributedInferenceBackend

        handle = object()
        dist = SimpleNamespace(group=SimpleNamespace(WORLD=object()),
            is_initialized=mock.Mock(return_value=True), get_rank=mock.Mock(return_value=rank),
            get_process_group_ranks=mock.Mock(side_effect=AssertionError("warm group discovery")),
            destroy_process_group=mock.Mock(side_effect=AssertionError("destroyed borrowed group")))

        def gather(outputs, tensor):
            for output in outputs:
                output.copy_(tensor)

        def broadcast(tensor, *, src):
            self.assertEqual(src, self.group.ranks[0])
            if rank == 0:
                self.messages.append(tensor.clone())
            else:
                tensor.copy_(self.messages.popleft())

        binding = SimpleNamespace(process_group=handle, dist=dist, local_rank=rank,
            backend="gloo", all_gather=mock.Mock(side_effect=gather),
            broadcast=mock.Mock(side_effect=broadcast))
        with mock.patch(f"{BACKEND}.bind_communication", return_value=binding):
            backend = DistributedInferenceBackend(self.group, handle,
                SimpleNamespace(device=self.torch.device("cpu")))
            backend.prepare_commands(2, max_query_length, control_store=self.store,
                                     max_tokens=6 if rank == 0 else None, metadata_bytes=64)
        self.bindings.append(binding)
        if cleanup:
            self.addCleanup(backend.close)
        return backend

    def exchange(self, leader, follower, operation, ids=(), tokens=None, **kwargs):
        if tokens is not None:
            kwargs.setdefault("output_rows", GenerationRows(tuple(range(len(ids))), ()))
        sent = leader.exchange_command(operation, ids, tokens, **kwargs)
        received = follower.exchange_command()
        self.assertEqual(sent[:2], received[:2])
        self.assertEqual(sent[3:], received[3:])
        self.assertEqual(sent[3], kwargs.get("output_rows"))
        if tokens is None:
            self.assertIsNone(sent[2])
            self.assertIsNone(received[2])
        else:
            self.torch.testing.assert_close(sent[2], tokens)
            self.torch.testing.assert_close(received[2], tokens)
        self.assertFalse(self.messages)
        return sent, received

    def test_commands_roundtrip_and_scratch_never_escapes(self):
        leader, follower = self.backend(0), self.backend(1)
        expected_bytes = (self.group.size + 1) * 48 + 7 * 8 + 64 + 2 + 2 * 3 * 8
        self.assertEqual(leader.nbytes, expected_bytes)
        storage = leader._commands
        self.exchange(leader, follower, "create", ("会话",))
        tokens = self.torch.tensor([[1, 2, 3], [4, 5, 6]])
        with mock.patch(f"{BACKEND}.bind_communication", side_effect=AssertionError("warm binding")):
            sent, received = self.exchange(leader, follower, "prefill", ("会话", "other"), tokens,
                                           output_rows=GenerationRows((), (1,)))
            tokens.zero_()
            for result in (sent, received):
                self.torch.testing.assert_close(result[2], self.torch.tensor([[1, 2, 3], [4, 5, 6]]))
            self.exchange(leader, follower, "decode", ("会话",), self.torch.tensor([[7]]))
        for result in (sent, received):
            self.torch.testing.assert_close(result[2], self.torch.tensor([[1, 2, 3], [4, 5, 6]]))
        self.exchange(leader, follower, "release", ("会话",))
        self.exchange(leader, follower, "stop", close_engine=False)
        self.assertIs(leader._commands, storage)
        leader.prepare_commands(2, 3, control_store=self.store, max_tokens=6, metadata_bytes=64)
        follower.prepare_commands(2, 3, control_store=self.store, metadata_bytes=64)
        self.assertIs(leader._commands, storage)
        self.exchange(leader, follower, "stop", close_engine=True)
        self.assertEqual(leader.nbytes, expected_bytes)
        leader.close()
        self.assertTrue(storage.released)
        self.assertEqual(leader.nbytes, 0)
        self.assertEqual(self.store.set.call_count, self.store.wait.call_count)
        self.assertEqual(self.store.set.call_count, self.store.delete_key.call_count)
        keys = [call.args[0] for call in self.store.set.call_args_list]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual([call.args[0] for call in self.store.delete_key.call_args_list], keys)

    def test_invalid_leader_commands_notify_followers_and_allow_stop(self):
        from tierweave.inference.backends.distributed import CommandRejected

        leader, follower = self.backend(0), self.backend(1)
        cases = (
            ("unknown", (), None, {}),
            ("create", ("x" * 65,), None, {}),
            ("create", ("x",), None, {"close_engine": True}),
            ("create", (), None, {}),
            ("decode", ("x",), self.torch.tensor([[1, 2]]), {}),
            ("prefill", ("x",), self.torch.tensor([[1, 2, 3, 4]]), {}),
            ("prefill", ("x",), self.torch.tensor([[1.0]]), {}),
            ("prefill", ("x",), self.torch.tensor([[1]]), {}),
            ("decode", ("x",), self.torch.tensor([[1]]), {"output_rows": GenerationRows((1,), ())}),
            ("release", ("x",), None, {"output_rows": GenerationRows((), ())}),
            ("stop", ("x",), None, {}),
        )
        for operation, ids, tokens, kwargs in cases:
            with self.subTest(operation=operation, ids=ids):
                for call in (lambda: leader.exchange_command(operation, ids, tokens, **kwargs),
                             follower.exchange_command):
                    with self.assertRaisesRegex(CommandRejected, "serving.command failed"):
                        call()
                self.assertFalse(leader.failed)
                self.assertFalse(follower.failed)
                self.assertFalse(self.messages)
        self.exchange(leader, follower, "stop")

    def test_command_bounds_cannot_change_after_preparation(self):
        backend = self.backend(0)
        owner, size = backend._commands, backend.nbytes
        with self.assertRaisesRegex(RuntimeError, "serving.setup failed"):
            backend.prepare_commands(3, 3, control_store=self.store, max_tokens=6, metadata_bytes=64)
        self.assertIs(backend._commands, owner)
        self.assertEqual(backend.nbytes, size)
        with self.assertRaisesRegex(RuntimeError, "serving.setup failed"):
            backend.prepare_commands(0, 3, control_store=self.store, max_tokens=6, metadata_bytes=64)
        self.assertFalse(backend.failed)

    def test_serving_admission_error_joins_setup_without_starting_commands(self):
        backend = self.backend(0)
        self.messages.clear()
        owner, size = backend._commands, backend.nbytes
        admission = ValueError("Invalid serving policy")
        votes = self.bindings[0].all_gather.call_count
        with self.assertRaisesRegex(RuntimeError, "serving.setup failed") as caught:
            backend.prepare_commands(2, 3, control_store=self.store, max_tokens=6,
                                     metadata_bytes=64, admission_error=admission)
        self.assertIs(caught.exception.__cause__, admission)
        self.assertEqual(self.bindings[0].all_gather.call_count, votes + 1)
        self.assertFalse(self.messages)
        self.assertIs(backend._commands, owner)
        self.assertEqual(backend.nbytes, size)
        self.assertFalse(backend.failed)

    def test_long_context_capacity_does_not_size_command_token_storage(self):
        leader = self.backend(0, max_query_length=1_000_000)
        follower = self.backend(1, max_query_length=1_000_000)
        self.assertEqual(leader._commands.tensors["tokens"].numel(), 6)
        self.assertEqual(leader.nbytes, (self.group.size + 1) * 48 + 7 * 8 + 64 + 2 + 6 * 8)
        for call in (lambda: leader.exchange_command("prefill", ("a", "b"),
                    self.torch.ones((2, 4), dtype=self.torch.int64)), follower.exchange_command):
            with self.assertRaisesRegex(RuntimeError, "serving.command failed"):
                call()
        self.exchange(leader, follower, "decode", ("a",), self.torch.tensor([[1]]))

    def test_inference_mode_command_buffers_are_ordinary_tensors(self):
        with self.torch.inference_mode():
            leader, follower = self.backend(0), self.backend(1)
            self.exchange(leader, follower, "prefill", ("x",), self.torch.tensor([[1]]))
        for tensor in leader._commands.tensors.values():
            self.assertFalse(tensor.is_inference())

    def test_native_broadcast_failure_retains_both_control_allocations(self):
        backend = self.backend(0, cleanup=False)
        self.bindings[0].broadcast.side_effect = RuntimeError("native broadcast failed")
        with self.assertRaisesRegex(RuntimeError, "native broadcast failed"):
            backend.exchange_command("stop")
        self.assertTrue(backend.failed)
        with self.assertRaisesRegex(RuntimeError, "buffers remain retained"):
            backend.close()
        self.assertFalse(backend._commands.released)
        self.assertFalse(backend._storage.released)
        self.assertGreater(backend.nbytes, (self.group.size + 1) * 48)

    def test_idle_store_failure_does_not_enter_a_model_group_collective(self):
        leader, follower = self.backend(0), self.backend(1, cleanup=False)
        self.store.wait.side_effect = RuntimeError("idle store unavailable")
        binding = self.bindings[1]
        broadcasts, votes = binding.broadcast.call_count, binding.all_gather.call_count
        with self.assertRaisesRegex(RuntimeError, "idle store unavailable"):
            follower.exchange_command()
        self.assertTrue(follower.failed)
        self.assertEqual(binding.broadcast.call_count, broadcasts)
        self.assertEqual(binding.all_gather.call_count, votes)
        with self.assertRaisesRegex(RuntimeError, "buffers remain retained"):
            follower.close()

    def test_lifecycle_error_is_not_a_recoverable_command_rejection(self):
        from tierweave.inference.backends.distributed import CommandRejected

        backend = self.backend(0)
        self.bindings[0].dist.is_initialized.return_value = False
        with self.assertRaisesRegex(RuntimeError, "lifecycle changed") as caught:
            backend.exchange_command("stop")
        self.assertNotIsInstance(caught.exception, CommandRejected)
        self.store.set.assert_not_called()

    def test_interrupted_command_is_not_a_recoverable_rejection(self):
        backend = self.backend(0, cleanup=False)
        self.store.set.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            backend.exchange_command("stop")
        self.assertTrue(backend.failed)


if __name__ == "__main__":
    unittest.main()

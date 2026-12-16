"""Bounded leader commands over the shared distributed inference binding."""
from collections import deque
from functools import partial
from importlib import util
from threading import Event
from types import SimpleNamespace
import unittest
from unittest import mock

from tests.test_inference_serving import _Engine
from tierweave.inference.backends.distributed import CommandRejected
from tierweave.inference.contracts import GenerationRows
from tierweave.inference.serving.generation import SamplingParams
from tierweave.inference.serving.scheduler import InferenceServing
from tierweave.inference.serving.worker import run_serving_worker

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

    def service(self, *, gate=None, cleanup=True):
        engine = _Engine(batch=2, gate=gate)
        engine.parallel = SimpleNamespace(rank=0)
        engine._drain_error = None
        backend = self.backend(0, max_query_length=engine.limits.max_seq_len, cleanup=cleanup)
        # Use the fixture's small transport budget for the real serving loop.
        backend.prepare_commands = partial(backend.prepare_commands, metadata_bytes=64)
        engine._distributed = backend
        return InferenceServing(engine, token_budget=6, control_store=self.store)

    def test_single_identity_must_fit_before_queue_or_engine_admission(self):
        params = SamplingParams(max_new_tokens=1)
        with self.service() as service:
            exact = "界" * 20  # 60 UTF-8 bytes plus quotes and brackets.
            for invalid in (exact + "x", "a" * 65, "\ud800"):
                with self.subTest(identity=invalid), self.assertRaises(ValueError):
                    service.submit([1], params, request_id=invalid)
            self.assertEqual(service.engine.created, [])
            self.assertEqual(service.generate([1], params, request_id=exact, timeout=5).token_ids, (2,))
            # A retained session has its own bounded cache ID.
            session = service.create_session("retained")
            self.assertEqual(service.generate([1], params, request_id="x" * 80,
                                               session_id=session, timeout=5).token_ids, (2,))
            service.release_session(session, timeout=5)

    def test_identity_bytes_bound_prefill_and_decode_with_unicode_and_escaping(self):
        for extra in ("", "z"):
            gate = Event()
            with self.subTest(extra=extra), self.service(gate=gate) as service:
                # JSON list overhead is seven bytes for two strings. The
                # escaped quotes below put the pair at 64 or 65 bytes.
                names = ("界" * 10, "a" + '"' * 13 + extra)
                prime = service.submit([1], SamplingParams(max_new_tokens=1))
                try:
                    self.assertTrue(service.engine.started.wait(5))
                    handles = [service.submit([2], SamplingParams(max_new_tokens=4), request_id=name)
                               for name in names]
                finally:
                    gate.set()
                prime.result(5)
                for handle in handles:
                    self.assertEqual(handle.result(5).token_ids, (3, 4, 5, 6))
                    handle.retired.result(5)
                for phase in ("prefill", "decode"):
                    batches = [ids for kind, ids, *_ in service.engine.calls[1:] if kind == phase]
                    self.assertEqual(max(map(len, batches)), 1 if extra else 2)
                self.assertTrue(service.available)
                self.assertEqual(service.engine.cache.num_free_pages, service.engine.pages)

    def test_completed_rejection_fails_only_the_command_and_allows_later_work(self):
        for phase in ("create", "prefill", "decode"):
            with self.subTest(phase=phase), self.service() as service:
                transport = service.engine._distributed
                exchange = transport.exchange_command

                def reject(operation, sequence_ids=(), *args, **kwargs):
                    if operation == phase:
                        sequence_ids = ("x" * 65,)
                    return exchange(operation, sequence_ids, *args, **kwargs)

                with mock.patch.object(transport, "exchange_command", reject):
                    failed = service.submit([1], SamplingParams(max_new_tokens=2))
                    with self.assertRaises(CommandRejected):
                        failed.result(5)
                    failed.retired.result(5)
                self.assertFalse(transport.failed)
                self.assertTrue(service.available)
                self.assertFalse(service.engine.histories)
                self.assertEqual(service.generate([2], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (3,))

    def test_store_failure_cannot_be_mistaken_for_a_completed_rejection(self):
        service = self.service(cleanup=False)
        transport = service.engine._distributed
        self.store.set.side_effect = CommandRejected("store failure")
        try:
            failed = service.submit([1], SamplingParams(max_new_tokens=1))
            with self.assertRaisesRegex(RuntimeError, "store failure"):
                failed.result(5)
            self.assertTrue(transport.failed)
            self.assertFalse(service.available)
        finally:
            with self.assertRaisesRegex(RuntimeError, "Failed to release inference resources"):
                service.close()
        with self.assertRaisesRegex(RuntimeError, "buffers remain retained"):
            transport.close()

    def test_follower_propagates_store_failure_without_retrying_commands(self):
        self.backend(0)
        follower = self.backend(1, cleanup=False)
        engine = _Engine(batch=2)
        engine.parallel = SimpleNamespace(rank=1)
        engine._distributed = follower
        failure = CommandRejected("store wait failed")
        self.store.wait.side_effect = failure
        with mock.patch.object(follower, "prepare_commands"), self.assertRaises(CommandRejected) as caught:
            run_serving_worker(engine, control_store=self.store)
        self.assertIs(caught.exception, failure)
        self.assertTrue(follower.failed)
        with self.assertRaisesRegex(RuntimeError, "buffers remain retained"):
            follower.close()

    def test_rejected_release_never_reports_successful_retirement(self):
        service = self.service()
        transport = service.engine._distributed
        exchange = transport.exchange_command

        def reject_release(operation, sequence_ids=(), *args, **kwargs):
            if operation == "release":
                sequence_ids = ()
            return exchange(operation, sequence_ids, *args, **kwargs)

        with mock.patch.object(transport, "exchange_command", reject_release):
            try:
                handle = service.submit([1], SamplingParams(max_new_tokens=1), request_id="held")
                with self.assertRaises(CommandRejected):
                    handle.retired.result(5)
                with self.assertRaises(CommandRejected):
                    handle.result(5)
                self.assertFalse(service.available)
            finally:
                with self.assertRaisesRegex(RuntimeError, "Failed to release inference resources"):
                    service.close()
        self.assertFalse(transport.failed)
        self.assertEqual(service.engine.histories, {"held": [1]})
        self.assertFalse(service.engine.released)

    def test_rejected_idle_session_release_is_reported_without_replay(self):
        service = self.service()
        transport = service.engine._distributed
        exchange = transport.exchange_command
        releases = []

        def reject_first_release(operation, sequence_ids=(), *args, **kwargs):
            if operation == "release":
                releases.append(sequence_ids)
                if len(releases) == 1:
                    sequence_ids = ()
            return exchange(operation, sequence_ids, *args, **kwargs)

        with mock.patch.object(transport, "exchange_command", reject_first_release):
            try:
                session = service.create_session()
                service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
                with self.assertRaises(CommandRejected):
                    service.release_session(session, timeout=5)
                self.assertFalse(service.available)
            finally:
                with self.assertRaisesRegex(RuntimeError, "Failed to release inference resources"):
                    service.close()
        self.assertEqual(len(releases), 1)
        self.assertFalse(service.engine.released)
        self.assertEqual(len(service.engine.histories), 1)

    def test_retention_failure_before_release_still_frees_the_session_once(self):
        service = self.service()
        try:
            session = service.create_session()
            with mock.patch.object(service.engine, "cached_length", side_effect=RuntimeError("length failed")):
                handle = service.submit([1], SamplingParams(max_new_tokens=1), session_id=session)
                with self.assertRaisesRegex(RuntimeError, "length failed"):
                    handle.retired.result(5)
                with self.assertRaisesRegex(RuntimeError, "length failed"):
                    handle.result(5)
        finally:
            with self.assertRaisesRegex(RuntimeError, "Failed to release inference resources"):
                service.close()
        self.assertEqual(len(service.engine.released), 1)
        self.assertFalse(service.engine.histories)

    def test_command_setup_and_metadata_ignore_default_device(self):
        with self.torch.device("meta"):
            leader, follower = self.backend(0), self.backend(1)
            self.exchange(leader, follower, "create", ("会话",))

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

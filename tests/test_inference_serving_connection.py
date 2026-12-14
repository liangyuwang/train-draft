"""Real byte-connection serving with streamed and completion-safe handles."""
import asyncio
from concurrent.futures import CancelledError
import importlib.util
from multiprocessing import Pipe
from threading import Event, Thread
import unittest
from unittest.mock import Mock, patch

from tierweave.inference.backends.connection import ServingClient, serve_connection, _encode, _MAX_MESSAGE_BYTES
from tierweave.inference.serving.routing import InferenceRouter
from tierweave.inference.serving.scheduler import InferenceServing
from tierweave.inference.serving.generation import SamplingParams, SessionNotFoundError
from test_inference_serving import _Engine


class _ConnectionTestCase(unittest.TestCase):
    def connect(self, service):
        client_side, server_side = Pipe()
        errors = []

        def serve():
            try:
                serve_connection(service, server_side)
            except BaseException as error:
                errors.append(error)
        worker = Thread(target=serve, daemon=True)
        worker.start()
        client = ServingClient(client_side)

        def cleanup():
            try:
                client.close()
            except (EOFError, OSError, RuntimeError):
                # Negative tests explicitly inspect transport/cleanup failures.
                pass
            worker.join(10)
            self.assertFalse(worker.is_alive(), "Serving connection did not shut down")
        self.addCleanup(cleanup)
        return client, worker, server_side, errors


class SessionControlTests(_ConnectionTestCase):
    """Exercise the real transport with a controllable, tensor-free service."""

    def setUp(self):
        self.service = Mock(limits=_Engine().limits, model_version=1, max_pending=1,
                            max_batch_size=1, max_sessions=1, available=True)
        self.service.create_session.side_effect = lambda session_id: session_id
        self.client, _, self.server_side, _ = self.connect(self.service)

    def pause_release(self):
        entered, proceed = Event(), Event()

        def release(session_id):
            # The service has freed the name, but its reply is still in flight.
            entered.set()
            assert proceed.wait(5), "Test did not release the reply"

        self.service.release_session.side_effect = release
        self.addCleanup(proceed.set)
        return entered, proceed

    def test_release_retries_share_pending_reply_and_reserve_name(self):
        entered, proceed = self.pause_release()
        self.client.create_session("user")
        for _ in range(3):
            with self.assertRaises(TimeoutError):
                self.client.release_session("user", timeout=0)
        self.assertTrue(entered.wait(5))
        with self.assertRaisesRegex(ValueError, "already in use"):
            self.client.create_session("user")
        self.assertEqual(self.client.create_session("other"), "other")
        proceed.set()
        self.client.close()
        self.service.release_session.assert_called_once_with("user")
        self.assertFalse(self.client._controls)

    def test_only_plain_session_names_participate_in_pending_release_lookup(self):
        class CustomName(str):
            def __eq__(self, other):
                raise AssertionError("Session lookup invoked user code")

        self.pause_release()
        with self.assertRaises(TimeoutError):
            self.client.release_session("user", timeout=0)
        for operation in (self.client.create_session, self.client.release_session):
            with self.assertRaises(TypeError):
                operation(CustomName("user"))
        with self.assertRaises(TypeError):
            self.client.release_session(None)
        self.client.create_session()
        self.service.create_session.assert_called_once_with(None)

    def test_error_and_success_replies_allow_independent_releases(self):
        self.service.release_session.side_effect = [KeyError("user"), None, None]
        with self.assertRaises(KeyError):
            self.client.release_session("user", timeout=5)
        for _ in range(2):
            self.client.create_session("user")
            self.client.release_session("user", timeout=5)
        self.assertEqual(self.service.release_session.call_count, 3)
        self.assertFalse(self.client._controls)

    def test_create_failure_disables_admission_despite_late_successful_release(self):
        entered, proceed = self.pause_release()
        with self.assertRaises(TimeoutError):
            self.client.release_session("user", timeout=0)
        self.assertTrue(entered.wait(5))
        self.service.available = False
        self.service.create_session.side_effect = RuntimeError("service stopped")
        with self.assertRaisesRegex(RuntimeError, "service stopped"):
            self.client.create_session("another")
        self.assertFalse(self.client.available)
        # A different outstanding RPC can still deliver an older status.
        self.service.available = True
        pending, = (future for _, future in self.client._controls.values())
        proceed.set()
        pending.result(5)
        self.assertFalse(self.client.available)
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            self.client.submit([1])
        self.service.submit.assert_not_called()

    def test_malformed_error_fails_the_current_release_and_connection(self):
        def malformed(message):
            if message["op"] == "reply":
                message["error"].pop("type")
            return _encode(message)

        self.service.release_session.side_effect = KeyError("storage")
        with patch("tierweave.inference.backends.connection._encode", side_effect=malformed):
            with self.assertRaisesRegex(RuntimeError, "Invalid serving error"):
                self.client.release_session("user", timeout=5)
        self.assertFalse(self.client.available)
        self.assertFalse(self.client._controls)

    def test_invalid_availability_cannot_acknowledge_release(self):
        self.service.available = "false"
        with self.assertRaisesRegex(RuntimeError, "availability"):
            self.client.release_session("user", timeout=5)
        self.assertFalse(self.client.available)

    def test_disconnect_clears_pending_release_after_timeout(self):
        entered, _ = self.pause_release()
        with self.assertRaises(TimeoutError):
            self.client.release_session("user", timeout=0)
        self.assertTrue(entered.wait(5))
        self.server_side.close()
        self.client._reader.join(5)
        self.assertFalse(self.client._reader.is_alive())
        self.assertFalse(self.client._controls)
        self.assertFalse(self.client.available)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class ServingConnectionTests(_ConnectionTestCase):
    def pair(self, engine=None, **options):
        engine = _Engine() if engine is None else engine
        service = InferenceServing(engine, **options)
        client, worker, server_side, errors = self.connect(service)
        if engine.gate is not None:
            self.addCleanup(engine.gate.set)
        return client, service, engine, worker, server_side, errors

    def test_streamed_session_turns_and_async_generation_keep_kv_affinity(self):
        client, service, engine, _, _, errors = self.pair(prefill_chunk_size=2)
        self.assertEqual((client.limits.vocab_size, client.limits.max_seq_len),
                         (service.limits.vocab_size, service.limits.max_seq_len))
        self.assertEqual(client.model_version, engine.model_version)
        self.assertTrue(client.available)
        session = client.create_session("agent")
        first = client.submit([1, 2, 3], SamplingParams(max_new_tokens=3),
                              request_id="first", session_id=session)
        self.assertEqual([event.token_id for event in first.stream(5)], [4, 5, 6])
        self.assertEqual(first.result(5).token_ids, (4, 5, 6))
        self.assertTrue(first.retired.done())
        first.retired.result(5)
        sequence = engine.created[0]
        self.assertEqual(engine.histories[sequence], [1, 2, 3, 4, 5])
        second = asyncio.run(client.generate_async([0, 1], SamplingParams(max_new_tokens=2),
                                                   request_id="second", session_id=session))
        self.assertEqual(second.token_ids, (2, 3))
        client.release_session(session, timeout=5)
        self.assertEqual(engine.histories, {})
        self.assertEqual(engine.created, [sequence])
        client.close()
        self.assertFalse(client.available)
        self.assertFalse(engine.closed, "Borrowed engine ownership changed")
        self.assertEqual(errors, [])

    def test_future_cancellation_does_not_announce_early_retirement(self):
        gate = Event()
        client, _, engine, _, _, _ = self.pair(_Engine(gate=gate))
        handle = client.submit([1, 2, 3], SamplingParams(max_new_tokens=4))
        self.assertTrue(engine.started.wait(5))
        self.assertTrue(handle.future.cancel())
        self.assertFalse(handle.retired.done())
        self.assertTrue(engine.histories)
        gate.set()
        with self.assertRaises(CancelledError):
            handle.result(5)
        handle.retired.result(5)
        self.assertEqual(engine.histories, {})
        self.assertEqual(client._handles, {})

    def test_session_release_wait_does_not_block_commands_or_cancel(self):
        gate = Event()
        client, _, engine, _, _, _ = self.pair(_Engine(gate=gate), max_pending=4)
        session = client.create_session("blocked")
        handle = client.submit([1], SamplingParams(max_new_tokens=4), session_id=session)
        self.assertTrue(engine.started.wait(5))
        released, failures = Event(), []

        def release():
            try:
                client.release_session(session, timeout=5)
            except BaseException as error:
                failures.append(error)
            finally:
                released.set()
        releaser = Thread(target=release)
        releaser.start()
        # This reply must arrive while release_session is still waiting for the
        # paused engine call. A synchronous server-side release would deadlock.
        other = client.create_session("other")
        self.assertFalse(released.is_set())
        self.assertFalse(handle.retired.done())
        waiting = client.submit([2], SamplingParams(max_new_tokens=2), session_id=other)
        self.assertTrue(waiting.cancel())
        # cancel() only sends the command. A later reply on this ordered
        # connection confirms the server processed it before the engine resumes.
        self.assertEqual(client.create_session("after-cancel"), "after-cancel")
        gate.set()
        releaser.join(5)
        self.assertFalse(releaser.is_alive())
        self.assertEqual(failures, [])
        handle.retired.result(5)
        waiting.retired.result(5)
        with self.assertRaises(CancelledError):
            waiting.result(5)

    def test_result_publication_claims_future_before_concurrent_cancellation(self):
        gate = Event()
        client, _, engine, _, _, _ = self.pair(_Engine(gate=gate))
        handle = client.submit([1], SamplingParams(max_new_tokens=1))
        self.assertTrue(engine.started.wait(5))
        attempts = []
        publish = handle.future.set_result

        def cancel_during_publication(result):
            attempts.append(handle.future.cancel())
            publish(result)
        with patch.object(handle.future, "set_result", side_effect=cancel_during_publication):
            gate.set()
            self.assertEqual(handle.result(5).token_ids, (2,))
        self.assertEqual(attempts, [False])
        handle.retired.result(5)
        self.assertTrue(client.available)
        self.assertEqual(client.generate([2], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (3,))

    def test_transport_failure_claims_future_before_concurrent_cancellation(self):
        gate = Event()
        client, _, engine, _, server_side, _ = self.pair(_Engine(gate=gate))
        first = client.submit([1], SamplingParams(max_new_tokens=1))
        self.assertTrue(engine.started.wait(5))
        second = client.submit([2], SamplingParams(max_new_tokens=1))
        attempts = []
        publish = first.future.set_exception

        def cancel_during_publication(error):
            attempts.append(first.future.cancel())
            publish(error)
        with patch.object(first.future, "set_exception", side_effect=cancel_during_publication):
            server_side.close()
            for handle in (first, second):
                with self.assertRaises((EOFError, OSError)):
                    handle.result(5)
                with self.assertRaises((EOFError, OSError)):
                    handle.retired.result(5)
        self.assertEqual(attempts, [False])
        gate.set()

    def test_remote_admission_errors_retire_and_connection_remains_usable(self):
        client, _, engine, _, _, _ = self.pair()
        failed = client.submit([1], SamplingParams(max_new_tokens=80), request_id="too-long")
        with self.assertRaises(ValueError):
            failed.result(5)
        failed.retired.result(5)
        self.assertTrue(client.available)
        missing = client.submit([1], session_id="missing")
        with self.assertRaises(KeyError):
            missing.result(5)
        missing.retired.result(5)
        self.assertEqual(engine.histories, {})
        self.assertEqual(client.generate([4], SamplingParams(max_new_tokens=2), timeout=5).token_ids, (5, 6))

    def test_close_waits_for_actual_cleanup_and_honors_engine_ownership(self):
        gate = Event()
        client, _, engine, _, _, errors = self.pair(_Engine(gate=gate), own_engine=True)
        handle = client.submit([1], SamplingParams(max_new_tokens=4))
        self.assertTrue(engine.started.wait(5))
        handle.future.cancel()
        closed = Event()

        def close():
            client.close()
            closed.set()
        closer = Thread(target=close)
        closer.start()
        self.assertFalse(closed.wait(0.05))
        self.assertFalse(handle.retired.cancel())
        self.assertFalse(handle.retired.done())
        gate.set()
        closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertTrue(closed.is_set())
        handle.retired.result(5)
        self.assertTrue(engine.closed)
        self.assertEqual(engine.histories, {})
        self.assertEqual(errors, [])

    def test_cleanup_error_fails_result_retirement_and_availability(self):
        client, service, engine, worker, _, _ = self.pair()
        with patch.object(engine, "release", side_effect=RuntimeError("release failed")):
            handle = client.submit([1], SamplingParams(max_new_tokens=1))
            with self.assertRaisesRegex(RuntimeError, "release failed"):
                handle.result(5)
            with self.assertRaisesRegex(RuntimeError, "release failed"):
                handle.retired.result(5)
            self.assertFalse(client.available)
            with self.assertRaises(RuntimeError):
                client.close()
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertTrue(service._failure is not None)

    def test_idle_release_failure_reaches_router_before_new_work_can_use_replica(self):
        client, service, engine, _, _, _ = self.pair()
        router = InferenceRouter((client,))
        session = router.create_session("agent")
        router.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
        with patch.object(engine, "release", side_effect=KeyError(session)) as release:
            with self.assertRaisesRegex(KeyError, session):
                router.release_session(session, timeout=5)
            self.assertFalse(service.available)
            self.assertFalse(client.available)
            with self.assertRaisesRegex(RuntimeError, "No inference replica"):
                router.submit([2])
            with self.assertRaisesRegex(ValueError, "already in use"):
                router.create_session(session)
            with self.assertRaisesRegex(RuntimeError, "release inference router"):
                router.close()
            with self.assertRaisesRegex(RuntimeError, "release inference resources"):
                client.close()
            release.assert_called_once()

    def test_only_the_session_table_can_confirm_missing_remote_sessions(self):
        client, _, engine, _, _, _ = self.pair()
        name = "a'quoted' sess\N{LATIN SMALL LETTER I WITH ACUTE}on"
        with self.assertRaises(SessionNotFoundError) as caught:
            client.release_session(name, timeout=5)
        self.assertEqual(caught.exception.args, (name,))
        self.assertIsInstance(caught.exception, KeyError)
        self.assertTrue(client.available)
        client.create_session(name)
        client.generate([1], SamplingParams(max_new_tokens=1), session_id=name, timeout=5)
        with patch.object(engine, "release", side_effect=SessionNotFoundError(name)):
            with self.assertRaisesRegex(RuntimeError, "release session storage"):
                client.release_session(name, timeout=5)
            self.assertFalse(client.available)

    def test_invalid_completion_status_fails_both_waiters(self):
        client, _, _, _, _, _ = self.pair()

        def malformed(message):
            if message["op"] == "done":
                message.pop("available")
            return _encode(message)

        with patch("tierweave.inference.backends.connection._encode", side_effect=malformed):
            handle = client.submit([1], SamplingParams(max_new_tokens=1))
            for future in (handle.future, handle.retired):
                with self.assertRaisesRegex(RuntimeError, "availability"):
                    future.result(5)
        self.assertFalse(client.available)

    def test_connection_loss_fails_outstanding_retirement(self):
        gate = Event()
        client, _, engine, _, server_side, _ = self.pair(_Engine(gate=gate))
        handle = client.submit([1], SamplingParams(max_new_tokens=4))
        self.assertTrue(engine.started.wait(5))
        server_side.close()
        with self.assertRaises((EOFError, OSError)):
            handle.result(5)
        with self.assertRaises((EOFError, OSError)):
            handle.retired.result(5)
        self.assertFalse(client.available)
        gate.set()

    def test_forwarding_thread_start_failure_closes_connection_after_cleanup(self):
        gate = Event()
        client, _, engine, worker, _, errors = self.pair(_Engine(gate=gate))
        with patch("tierweave.inference.backends.connection.Thread.start",
                   side_effect=RuntimeError("forwarder start failed")):
            handle = client.submit([1], SamplingParams(max_new_tokens=1))
            # Closing the service cancels either the pending job or the paused
            # engine call; both must retire before the endpoint closes its pipe.
            gate.set()
            with self.assertRaises((EOFError, OSError)):
                handle.result(5)
            with self.assertRaises((EOFError, OSError)):
                handle.retired.result(5)
            worker.join(5)
        self.assertFalse(worker.is_alive())
        self.assertEqual(engine.histories, {})
        self.assertFalse(client.available)
        self.assertEqual(len(errors), 1)
        self.assertRegex(str(errors[0]), "forwarder start failed")

    def test_blocking_calls_from_reader_callbacks_fail_instead_of_deadlocking(self):
        gate = Event()
        client, _, engine, _, _, _ = self.pair(_Engine(gate=gate))
        handle = client.submit([1], SamplingParams(max_new_tokens=1))
        self.assertTrue(engine.started.wait(5))
        observed, done = [], Event()

        def callback(_):
            for action in (client.close, client.create_session,
                           lambda: client.release_session("unused"),
                           lambda: client.generate([1])):
                try:
                    action()
                except RuntimeError:
                    observed.append(True)
            done.set()
        handle.future.add_done_callback(callback)
        gate.set()
        self.assertTrue(done.wait(5))
        self.assertEqual(len(observed), 4)
        handle.retired.result(5)

    def test_message_bound_is_checked_before_admission(self):
        client, _, engine, _, _, _ = self.pair()
        with self.assertRaisesRegex(ValueError, "8 MiB"):
            client.submit([1], request_id="x" * (_MAX_MESSAGE_BYTES + 1))
        self.assertEqual(client._handles, {})
        self.assertEqual(engine.created, [])
        self.assertEqual(client.generate([1], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (2,))


if __name__ == "__main__":
    unittest.main()

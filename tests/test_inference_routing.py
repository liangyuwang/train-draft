"""DP routing, session affinity and actual-retirement ownership contracts."""
import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor
import gc
import importlib.util
from queue import Full
from threading import Event, Thread
import unittest
from weakref import ref

from tierweave.inference.contracts import ModelLimits
from tierweave.inference.serving.routing import InferenceRouter
from tierweave.inference.serving.generation import (
    GenerationHandle, GenerationResult, SamplingParams, SessionNotFoundError, TokenEvent, _END,
)


class _Replica:
    """Controllable serving endpoint; no tensor library is imported."""

    def __init__(self):
        self.limits = ModelLimits(17, 64)
        self.model_version = 4
        self.available = True
        self.requests, self.sessions = {}, set()
        self.calls, self.cancelled, self.released = [], [], []
        self.cancel_seen = Event()
        self.closed = False
        self.full = self.sessions_full = False
        self.immediate = False
        self.release_error = None

    def create_session(self, session_id):
        if self.sessions_full:
            raise Full("sessions full")
        self.sessions.add(session_id)
        return session_id

    def release_session(self, session_id, *, timeout=None):
        self.released.append((session_id, timeout))
        if self.release_error is not None:
            raise self.release_error
        if session_id not in self.sessions:
            raise SessionNotFoundError(session_id)
        self.sessions.remove(session_id)

    def submit(self, prompt_tokens, sampling_params, *, request_id, session_id=None):
        if self.full:
            raise Full("requests full")
        if request_id in self.requests:
            raise ValueError("duplicate endpoint ID")
        if session_id is not None and session_id not in self.sessions:
            raise KeyError(session_id)
        self.calls.append((request_id, session_id, tuple(prompt_tokens)))
        handle = GenerationHandle(request_id, sampling_params.max_new_tokens,
                                  lambda: self._cancel(request_id))
        self.requests[request_id] = (handle, tuple(prompt_tokens))
        if self.immediate:
            self.finish(request_id)
        return handle

    def _cancel(self, request_id):
        if request_id not in self.requests or request_id in self.cancelled:
            return False
        self.cancelled.append(request_id)
        self.cancel_seen.set()
        return True

    def finish(self, request_id, *, error=None, cancelled=False, retirement_error=None):
        handle, prompt = self.requests.pop(request_id)
        if retirement_error is None:
            handle.retired.set_result(None)
        else:
            handle.retired.set_exception(retirement_error)
        if not handle.future.done():
            if cancelled:
                handle.future.cancel()
            elif error is not None:
                handle.future.set_exception(error)
            else:
                handle._events.put_nowait(TokenEvent(request_id, 5, 0))
                handle.future.set_result(GenerationResult(request_id, prompt, (5,), "length", self.model_version))
        handle._events.put_nowait(_END)

    def close(self):
        self.closed = True
        self.available = False


class InferenceRouterTests(unittest.TestCase):
    def replicas(self):
        first, second = _Replica(), _Replica()
        router = InferenceRouter((first, second))
        return router, first, second

    def test_validates_distinct_compatible_replicas_and_bounds(self):
        endpoint = _Replica()
        for values in ((), (endpoint, endpoint)):
            with self.assertRaises(ValueError):
                InferenceRouter(values)
        other = _Replica()
        other.model_version += 1
        with self.assertRaisesRegex(ValueError, "version"):
            InferenceRouter((endpoint, other))
        other.model_version = endpoint.model_version
        other.limits = ModelLimits(19, 64)
        with self.assertRaisesRegex(ValueError, "limits"):
            InferenceRouter((endpoint, other))
        for kwargs in ({"max_requests": 0}, {"max_requests": True}, {"max_sessions": -1}):
            with self.assertRaises(ValueError):
                InferenceRouter((endpoint,), **kwargs)
        with self.assertRaises(TypeError):
            InferenceRouter((endpoint,), own_replicas=1)

    def test_load_routing_and_direct_handle_preserve_stream_and_cancel(self):
        router, first, second = self.replicas()
        handles = [router.submit([index], request_id=str(index)) for index in range(4)]
        self.assertEqual([call[0] for call in first.calls], ["0", "2"])
        self.assertEqual([call[0] for call in second.calls], ["1", "3"])
        self.assertIs(handles[0], first.requests["0"][0])
        second.finish("1")
        selected = router.submit([6], request_id="selected")
        self.assertIs(selected, second.requests["selected"][0])
        self.assertTrue(handles[2].cancel())
        self.assertFalse(handles[2].cancel())
        first.finish("2", cancelled=True)
        with self.assertRaises(CancelledError):
            list(handles[2])
        for replica in (first, second):
            for identity in tuple(replica.requests):
                replica.finish(identity)
        self.assertEqual([item.token_id for item in handles[0]], [5])
        self.assertEqual(router._loads, [0, 0])
        self.assertFalse(router._requests)
        router.close()
        self.assertFalse(first.closed or second.closed)

    def test_immediate_retirement_rotates_and_does_not_leave_stale_entries(self):
        router, first, second = self.replicas()
        first.immediate = second.immediate = True
        for index in range(8):
            router.generate([1], request_id=str(index))
        self.assertEqual([call[0] for call in first.calls], ["0", "2", "4", "6"])
        self.assertEqual([call[0] for call in second.calls], ["1", "3", "5", "7"])
        self.assertEqual(router._loads, [0, 0])
        self.assertFalse(router._requests)
        router.close()

    def test_result_cancellation_does_not_release_id_or_capacity_before_retirement(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,), max_requests=1)
        handle = router.submit([1], request_id="held")
        handle.future.cancel()
        self.assertTrue(handle.done())
        self.assertFalse(handle.retired.done())
        with self.assertRaisesRegex(ValueError, "already in use"):
            router.submit([1], request_id="held")
        with self.assertRaises(Full):
            router.submit([1], request_id="other")
        endpoint.finish("held", cancelled=True)
        replacement = router.submit([1], request_id="held")
        endpoint.finish("held")
        self.assertEqual(replacement.result().token_ids, (5,))
        router.close()

    def test_sessions_balance_and_pin_every_turn_despite_other_load(self):
        router, first, second = self.replicas()
        self.assertEqual(router.create_session("agent"), "agent")
        router.create_session("peer")
        self.assertEqual((first.sessions, second.sessions), ({"agent"}, {"peer"}))
        for turn in range(2):
            handle = router.submit([turn], session_id="agent", request_id=f"turn-{turn}")
            with self.assertRaisesRegex(RuntimeError, "live generation"):
                router.submit([1], session_id="agent")
            self.assertIs(handle, first.requests[f"turn-{turn}"][0])
            first.finish(f"turn-{turn}")
        self.assertFalse(second.calls)
        router.release_session("agent")
        router.release_session("peer")
        self.assertEqual(router._session_counts, [0, 0])
        router.close()

    def test_full_rejection_can_try_next_replica_but_sessions_never_move(self):
        router, first, second = self.replicas()
        router.create_session("fixed")
        first.full = True
        handle = router.submit([1], request_id="new")
        self.assertIs(handle, second.requests["new"][0])
        with self.assertRaises(Full):
            router.submit([2], session_id="fixed")
        self.assertEqual(second.sessions, set())
        second.finish("new")
        first.available = False
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            router.submit([2], session_id="fixed")
        router.close()

    def test_session_capacity_and_release_timeout_keep_affinity(self):
        first, second = _Replica(), _Replica()
        first.sessions_full = True
        router = InferenceRouter((first, second), max_sessions=1)
        router.create_session("retained")
        self.assertEqual(second.sessions, {"retained"})
        with self.assertRaises(Full):
            router.create_session("another")
        second.release_error = TimeoutError("still executing")
        with self.assertRaises(TimeoutError):
            router.release_session("retained", timeout=0)
        self.assertTrue(router._sessions["retained"].closing)
        with self.assertRaisesRegex(RuntimeError, "closing"):
            router.submit([1], session_id="retained")
        second.release_error = None
        router.release_session("retained", timeout=1)
        self.assertFalse(router._sessions)
        router.close()

    def test_release_key_error_does_not_confirm_session_retirement(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,), max_sessions=1)
        router.create_session("user")
        # Even a cleanup key matching the session ID proves nothing about
        # whether the endpoint has finished releasing KV.
        endpoint.release_error = KeyError("user")
        with self.assertRaises(KeyError) as caught:
            router.release_session("user")
        self.assertIs(caught.exception, endpoint.release_error)
        with self.assertRaisesRegex(RuntimeError, "closing"):
            router.submit([1], session_id="user")
        with self.assertRaises(Full):
            router.create_session("other")
        endpoint.release_error = None
        router.release_session("user")
        router.create_session("user")
        router.close()

    def test_close_reports_session_cleanup_key_error_and_closes_owned_replicas(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,), own_replicas=True)
        router.create_session("user")
        endpoint.release_error = KeyError("page")
        with self.assertRaisesRegex(RuntimeError, "release inference router") as caught:
            router.close()
        self.assertIs(caught.exception.__cause__, endpoint.release_error)
        self.assertTrue(endpoint.closed)

    def test_invalid_session_name_does_not_close_an_existing_route(self):
        class CustomName(str):
            pass

        endpoint = _Replica()
        endpoint.immediate = True
        with InferenceRouter((endpoint,)) as router:
            router.create_session("user")
            with self.assertRaises(TypeError):
                router.release_session(CustomName("user"))
            with self.assertRaises(TypeError):
                router.submit([1], session_id=CustomName("user"))
            self.assertFalse(endpoint.released)
            self.assertFalse(endpoint.calls)
            self.assertEqual(router.generate([1], session_id="user", timeout=2).token_ids, (5,))

    def test_release_reserves_session_until_blocking_submit_hands_off(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        router.create_session("user")
        submit = endpoint.submit
        entered, proceed = Event(), Event()

        def blocking_submit(*args, **kwargs):
            entered.set()
            assert proceed.wait(2), "Test did not release submission"
            return submit(*args, **kwargs)

        endpoint.submit = blocking_submit
        with ThreadPoolExecutor(2) as workers:
            sender = workers.submit(router.submit, [1], request_id="old", session_id="user")
            self.assertTrue(entered.wait(2))
            try:
                with self.assertRaises(TimeoutError):
                    router.release_session("user", timeout=0)
                self.assertFalse(endpoint.released)
                with self.assertRaisesRegex(ValueError, "already in use"):
                    router.create_session("user")
                closer = workers.submit(router.release_session, "user")
            finally:
                proceed.set()
            handle = sender.result(2)
            closer.result(2)
        # The endpoint can release a session before its retirement callback runs.
        self.assertFalse(handle.retired.done())
        router.create_session("user")
        router.submit([2], request_id="new", session_id="user")
        endpoint.finish("old")
        with self.assertRaisesRegex(RuntimeError, "live generation"):
            router.submit([3], session_id="user")
        endpoint.finish("new")
        router.close()

    def test_overlapping_release_cannot_send_a_second_rpc_to_a_reused_session(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        router.create_session("user")
        release = endpoint.release_session
        entered, proceed = Event(), Event()

        def blocking_release(*args, **kwargs):
            if not entered.is_set():
                entered.set()
                assert proceed.wait(2), "Test did not release endpoint"
            return release(*args, **kwargs)

        endpoint.release_session = blocking_release
        with ThreadPoolExecutor(1) as workers:
            closer = workers.submit(router.release_session, "user")
            self.assertTrue(entered.wait(2))
            try:
                with self.assertRaises(TimeoutError):
                    router.release_session("user", timeout=0)
                self.assertFalse(endpoint.released)
            finally:
                proceed.set()
            closer.result(2)
        self.assertEqual(endpoint.released, [("user", None)])
        router.create_session("user")
        router.close()

    def test_blocking_session_creation_does_not_block_retirement_callbacks(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        handle = router.submit([1], request_id="active")
        entered, proceed, created, retired = Event(), Event(), Event(), Event()
        create = endpoint.create_session

        def blocking_create(identity):
            entered.set()
            assert proceed.wait(2), "Test did not release session creation"
            return create(identity)

        endpoint.create_session = blocking_create
        creator = Thread(target=lambda: (router.create_session("new"), created.set()))
        creator.start()
        self.assertTrue(entered.wait(2))
        finisher = Thread(target=lambda: (endpoint.finish("active"), retired.set()))
        finisher.start()
        try:
            self.assertTrue(retired.wait(2), "Session RPC held the lock needed by its reader callback")
            self.assertTrue(handle.retired.done())
            self.assertFalse(router._requests)
            with self.assertRaisesRegex(ValueError, "already in use"):
                router.create_session("new")
        finally:
            proceed.set()
            creator.join(2)
            finisher.join(2)
        self.assertTrue(created.is_set())
        router.close()

    def test_close_waits_for_in_progress_session_creation_and_releases_it(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        entered, proceed, closed = Event(), Event(), Event()
        create = endpoint.create_session

        def blocking_create(identity):
            entered.set()
            assert proceed.wait(2), "Test did not release session creation"
            return create(identity)

        endpoint.create_session = blocking_create
        creator = Thread(target=lambda: router.create_session("new"))
        creator.start()
        self.assertTrue(entered.wait(2))
        closer = Thread(target=lambda: (router.close(), closed.set()))
        closer.start()
        try:
            self.assertFalse(closed.wait(0.05))
        finally:
            proceed.set()
            creator.join(2)
            closer.join(2)
        self.assertTrue(closed.is_set())
        self.assertFalse(endpoint.sessions)
        self.assertFalse(router._sessions)

    def test_blocking_submit_reserves_id_without_blocking_retirement_callbacks(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,), max_requests=2)
        router.submit([1], request_id="previous")
        entered, proceed, retired = Event(), Event(), Event()
        submit = endpoint.submit

        def blocking_submit(*args, **kwargs):
            entered.set()
            assert proceed.wait(2), "Test did not release submission"
            return submit(*args, **kwargs)

        endpoint.submit = blocking_submit
        sender = Thread(target=lambda: router.submit([2], request_id="current"))
        sender.start()
        self.assertTrue(entered.wait(2))
        finisher = Thread(target=lambda: (endpoint.finish("previous"), retired.set()))
        finisher.start()
        try:
            self.assertTrue(retired.wait(2), "Blocking send held the lock needed by its reader callback")
            with self.assertRaisesRegex(ValueError, "already in use"):
                router.submit([1], request_id="current")
        finally:
            proceed.set()
            sender.join(2)
            finisher.join(2)
        endpoint.finish("current")
        router.close()

    def test_close_waits_for_submission_then_cancels_and_retires_accepted_job(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        entered, proceed, closed = Event(), Event(), Event()
        submit = endpoint.submit

        def blocking_submit(*args, **kwargs):
            entered.set()
            assert proceed.wait(2), "Test did not release submission"
            return submit(*args, **kwargs)

        endpoint.submit = blocking_submit
        sender = Thread(target=lambda: router.submit([1], request_id="current"))
        sender.start()
        self.assertTrue(entered.wait(2))
        closer = Thread(target=lambda: (router.close(), closed.set()))
        closer.start()
        self.assertFalse(closed.wait(0.05))
        proceed.set()
        sender.join(2)
        self.assertTrue(endpoint.cancel_seen.wait(2))
        self.assertFalse(closed.is_set())
        endpoint.finish("current", cancelled=True)
        closer.join(2)
        self.assertTrue(closed.is_set())
        self.assertFalse(router._requests)

    def test_retired_underlying_session_can_be_explicitly_released_without_recreation(self):
        router, first, second = self.replicas()
        router.create_session("cancelled")
        first.sessions.remove("cancelled")
        with self.assertRaises(KeyError):
            router.submit([1], session_id="cancelled")
        router.release_session("cancelled")
        self.assertFalse(router._sessions)
        self.assertFalse(second.sessions)
        router.close()

    def test_unavailable_replicas_are_skipped_and_version_changes_rejected(self):
        router, first, second = self.replicas()
        first.available = False
        second.immediate = True
        router.generate([1])
        self.assertFalse(first.calls)
        second.model_version += 1
        with self.assertRaisesRegex(RuntimeError, "contract changed"):
            router.submit([1])
        second.available = False
        with self.assertRaisesRegex(RuntimeError, "No inference replica"):
            router.submit([1])
        router.close()

    def test_close_cancels_and_waits_for_actual_retirement_then_closes_owned_replicas(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,), own_replicas=True)
        router.create_session("session")
        handle = router.submit([1], session_id="session", request_id="active")
        done = Event()
        worker = Thread(target=lambda: (router.close(), done.set()))
        worker.start()
        self.assertTrue(endpoint.cancel_seen.wait(2))
        self.assertFalse(done.is_set())
        self.assertFalse(endpoint.closed)
        endpoint.finish("active", cancelled=True)
        self.assertTrue(done.wait(2))
        worker.join()
        self.assertTrue(handle.retired.done())
        self.assertFalse(endpoint.sessions)
        self.assertTrue(endpoint.closed)
        router.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            router.submit([1])

    def test_failed_retirement_is_reported_on_close_without_disabling_healthy_replicas(self):
        router, first, second = self.replicas()
        handle = router.submit([1], request_id="failed")
        weak_handle = ref(handle)
        failure = RuntimeError("Unconfirmed replica cleanup")
        first.available = False
        first.finish("failed", error=failure, retirement_error=failure)
        self.assertIs(handle.future.exception(), failure)
        self.assertFalse(router._requests)
        self.assertEqual(router._loads, [0, 0])
        del handle
        gc.collect()
        self.assertIsNone(weak_handle())

        second.immediate = True
        for _ in range(2):
            self.assertEqual(router.generate([2], request_id="failed").token_ids, (5,))
        self.assertEqual(len(second.calls), 2)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "release inference router") as caught:
                router.close()
            self.assertIs(caught.exception.__cause__, failure)
        self.assertFalse(second.closed)

    def test_retirement_failure_during_close_remains_reported(self):
        endpoint = _Replica()
        router = InferenceRouter((endpoint,))
        router.submit([1], request_id="active")
        failure = RuntimeError("Unconfirmed replica cleanup")
        errors = []

        def close():
            try:
                router.close()
            except RuntimeError as error:
                errors.append(error)

        worker = Thread(target=close)
        worker.start()
        self.assertTrue(endpoint.cancel_seen.wait(2))
        endpoint.finish("active", error=failure, retirement_error=failure)
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIs(errors[0].__cause__, failure)
        self.assertIs(router._close_error, failure)
        with self.assertRaisesRegex(RuntimeError, "release inference router") as caught:
            router.close()
        self.assertIs(caught.exception.__cause__, failure)

    def test_completed_handles_do_not_keep_router_or_replica_alive(self):
        endpoint = _Replica()
        endpoint.immediate = True
        router = InferenceRouter((endpoint,))
        handle = router.submit([1])
        weak_router, weak_endpoint = ref(router), ref(endpoint)
        router.close()
        del router, endpoint
        gc.collect()
        # The endpoint supplied the handle's cancel callback and may retain
        # itself through that user-owned handle, but the routing layer must not.
        self.assertIsNone(weak_router())
        self.assertIsNotNone(weak_endpoint())
        del handle
        gc.collect()
        self.assertIsNone(weak_endpoint())

    def test_async_generation_reuses_the_replica_handle(self):
        endpoint = _Replica()
        endpoint.immediate = True
        with InferenceRouter((endpoint,)) as router:
            result = asyncio.run(router.generate_async([1], request_id="async"))
            self.assertEqual((result.request_id, result.token_ids), ("async", (5,)))


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class RealServingRoutingTests(unittest.TestCase):
    def test_two_serving_replicas_keep_multiturn_kv_and_independent_workers(self):
        from test_inference_serving import _Engine
        from tierweave.inference.serving.scheduler import InferenceServing

        engines = (_Engine(), _Engine())
        services = tuple(InferenceServing(engine, prefill_chunk_size=2) for engine in engines)
        with InferenceRouter(services, own_replicas=True) as router:
            router.create_session("first")
            router.create_session("second")
            params = SamplingParams(max_new_tokens=3)
            first = router.submit([1, 2], params, session_id="first")
            second = router.submit([5], params, session_id="second")
            self.assertEqual(first.result(5).token_ids, (3, 4, 5))
            self.assertEqual(second.result(5).token_ids, (6, 7, 0))
            continued = router.generate([2, 3], params, session_id="first", timeout=5)
            self.assertEqual(continued.token_ids, (4, 5, 6))
            self.assertEqual(len(engines[0].created), 1)
            self.assertEqual(len(engines[1].created), 1)
            self.assertEqual(len(engines[1].calls), 3)
            self.assertNotEqual(engines[0].thread_id, engines[1].thread_id)
        self.assertFalse(engines[0].histories or engines[1].histories)
        self.assertFalse(engines[0].closed or engines[1].closed)


if __name__ == "__main__":
    unittest.main()

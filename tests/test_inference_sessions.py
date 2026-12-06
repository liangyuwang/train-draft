"""Agent turns reuse committed KV while generation jobs have separate lifetimes."""
import asyncio
from concurrent.futures import CancelledError
import importlib.util
from queue import Full
from threading import Event, Thread
import unittest
from unittest.mock import patch

from tierweave.inference.serving.scheduler import InferenceServing
from tierweave.inference.serving.generation import SamplingParams
from test_inference_serving import _Engine


class _PausingEngine(_Engine):
    """Pause an explicitly selected call, including after a completed turn."""

    def pause_next_call(self):
        self.resume = Event()
        self.started.clear()
        self._pause = True

    def _execute(self, identifiers, tokens, kind):
        if getattr(self, "_pause", False):
            self._pause = False
            self._owner()
            self.in_flight = True
            self.started.set()
            try:
                assert self.resume.wait(10), "Test did not release the engine gate"
            finally:
                self.in_flight = False
        return super()._execute(identifiers, tokens, kind)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class InferenceSessionTests(unittest.TestCase):
    def test_real_gpt_tool_turns_and_empty_continuation_match_full_history(self):
        import torch
        from tierweave.inference.engine.execution import InferenceEngine
        from tierweave.inference.adapters.gpt import gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(93)
            model = build_gpt(GPTConfig(vocab_size=17, max_seq_len=32, num_layers=2,
                                       hidden_size=8, num_heads=2, intermediate_size=12)).eval()
        history = []

        def reference(added, count):
            history.extend(added)
            generated = []
            with torch.no_grad():
                for _ in range(count):
                    token = int(model(torch.tensor([history]))[0, -1].argmax())
                    history.append(token)
                    generated.append(token)
            return tuple(generated)

        with InferenceEngine(gpt_adapter(model), page_size=2, num_pages=24, max_batch_size=1) as engine:
            with patch.object(engine, "create", wraps=engine.create) as creates:
                with InferenceServing(engine, prefill_chunk_size=2, token_budget=2) as service:
                    session = service.create_session("agent")
                    for index, (added, count) in enumerate((([1, 2, 3], 3), ([8, 9, 10], 3), ([], 2))):
                        result = service.generate(added, SamplingParams(max_new_tokens=count),
                                                  session_id=session, timeout=10)
                        self.assertEqual(result.token_ids, reference(added, count))
                        self.assertEqual(result.prompt_tokens, tuple(added))
                        sequence = creates.call_args_list[0].args[0]
                        self.assertEqual(engine.cached_length(sequence), len(history) - 1)
                        if index == 0:
                            # A tool wait retains KV but does not occupy the sole batch slot.
                            retained = engine.cache.used_pages
                            service.generate([4], SamplingParams(max_new_tokens=2), timeout=10)
                            self.assertEqual(engine.cache.used_pages, retained)
                    self.assertEqual(creates.call_count, 2)  # One session plus one independent job.
                    service.release_session(session, timeout=5)
                    self.assertEqual(engine.cache.used_pages, 0)

    def test_stop_token_is_appended_once_and_request_ids_do_not_own_session_cache(self):
        engine = _Engine()
        with InferenceServing(engine, prefill_chunk_size=2) as service:
            session = service.create_session("conversation")
            first = service.submit([1, 2, 3], SamplingParams(max_new_tokens=6, stop_token_ids=(6,)),
                                   session_id=session, request_id="turn")
            self.assertEqual(first.result(5).token_ids, (4, 5, 6))
            self.assertEqual([event.token_id for event in first], [4, 5, 6])
            sequence = engine.created[0]
            self.assertNotIn(sequence, (session, "turn"))
            self.assertEqual(engine.histories[sequence], [1, 2, 3, 4, 5])
            start = len(engine.calls)
            second = service.submit([0, 1], SamplingParams(max_new_tokens=2),
                                    session_id=session, request_id="turn")
            self.assertFalse(first.cancel())
            result = second.result(5)
            self.assertEqual(result.prompt_tokens, (0, 1))
            self.assertEqual(result.token_ids, (2, 3))
            self.assertEqual(engine.histories[sequence], [1, 2, 3, 4, 5, 6, 0, 1, 2])
            self.assertEqual(engine.calls[start][3], (5,))
            self.assertEqual(sum(shape[0] * shape[1] for _, _, shape, _ in engine.calls[start:]), 4)
            third = service.generate([], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(third.token_ids, (4,))
            self.assertEqual(third.prompt_tokens, ())
            self.assertEqual(engine.histories[sequence][-2:], [2, 3])
            self.assertEqual(engine.created, [sequence])
            self.assertEqual(engine.released, [])
        self.assertEqual(engine.released, [sequence])

    def test_concurrent_continuations_batch_different_histories_without_crossing_tails(self):
        engine = _PausingEngine()
        with InferenceServing(engine, max_batch_size=3, prefill_chunk_size=2, token_budget=4) as service:
            first, second = service.create_session(), service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=2), session_id=first, timeout=5)
            service.generate([4, 5, 6], SamplingParams(max_new_tokens=2), session_id=second, timeout=5)
            first_sequence, second_sequence = engine.created
            self.assertEqual(engine.histories[first_sequence], [1, 2])
            self.assertEqual(engine.histories[second_sequence], [4, 5, 6, 7])
            engine.pause_next_call()
            blocker = service.submit([0], SamplingParams(max_new_tokens=1))
            self.assertTrue(engine.started.wait(5))
            start = len(engine.calls)
            try:
                first_turn = service.submit([6, 7], SamplingParams(max_new_tokens=2), session_id=first)
                second_turn = service.submit([1, 2], SamplingParams(max_new_tokens=2), session_id=second)
            finally:
                engine.resume.set()
            blocker.result(5)
            self.assertEqual(first_turn.result(5).token_ids, (0, 1))
            self.assertEqual(second_turn.result(5).token_ids, (3, 4))
            self.assertEqual(engine.histories[first_sequence], [1, 2, 3, 6, 7, 0])
            self.assertEqual(engine.histories[second_sequence], [4, 5, 6, 7, 0, 1, 2, 3])
            batched = [call for call in engine.calls[start:]
                       if set(call[1]) == {first_sequence, second_sequence}]
            self.assertEqual([kind for kind, *_ in batched], ["prefill", "prefill", "decode"])
            self.assertEqual(dict(zip(batched[0][1], batched[0][3])),
                             {first_sequence: 2, second_sequence: 4})

    def test_session_metadata_is_bounded_and_invalid_initial_turns_do_not_poison_it(self):
        engine = _Engine()
        with InferenceServing(engine, max_sessions=1) as service:
            for identifier in ("", " ", " leading", "trailing "):
                with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                    service.create_session(identifier)
            session = service.create_session("agent")
            with self.assertRaises(ValueError):
                service.create_session("agent")
            with self.assertRaises(Full):
                service.create_session("other")
            with self.assertRaises(ValueError):
                service.submit([], SamplingParams(max_new_tokens=1), session_id=session)
            with self.assertRaises(KeyError):
                service.submit([1], SamplingParams(max_new_tokens=1), session_id="missing")
            self.assertEqual(engine.created, [])
            result = service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(result.token_ids, (2,))
            service.release_session(session, timeout=5)
            with self.assertRaises(KeyError):
                service.submit([1], SamplingParams(max_new_tokens=1), session_id=session)
            replacement = service.create_session("agent")
            service.release_session(replacement, timeout=5)

    def test_one_session_allows_only_one_live_generation(self):
        engine = _PausingEngine()
        engine.pause_next_call()
        with InferenceServing(engine) as service:
            session = service.create_session()
            first = service.submit([1], SamplingParams(max_new_tokens=2), session_id=session)
            self.assertTrue(engine.started.wait(5))
            try:
                with self.assertRaises(RuntimeError):
                    service.submit([2], SamplingParams(max_new_tokens=1), session_id=session)
            finally:
                engine.resume.set()
            self.assertEqual(first.result(5).token_ids, (2, 3))
            self.assertEqual(service.generate([4], SamplingParams(max_new_tokens=1),
                                              session_id=session, timeout=5).token_ids, (5,))

    def test_retained_pages_apply_backpressure_without_stranding_other_jobs(self):
        engine = _Engine(pages=2, page_size=4)
        with InferenceServing(engine) as service:
            session = service.create_session()
            service.generate([1, 2], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(engine.cache.num_free_pages, 1)
            blocked = service.submit([0, 1, 2, 3], SamplingParams(max_new_tokens=2))
            with self.assertRaises(MemoryError):
                blocked.result(5)
            with self.assertRaises(MemoryError):
                list(blocked.stream(timeout=5))
            # Reusing the existing tail needs no additional page and must still run.
            continued = service.generate([4], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(continued.token_ids, (5,))
            service.release_session(session, timeout=5)
            self.assertEqual(engine.cache.num_free_pages, 2)
            self.assertEqual(service.generate([0, 1, 2, 3], SamplingParams(max_new_tokens=2),
                                              timeout=5).token_ids, (4, 5))

    def test_blocked_queue_head_does_not_prevent_a_smaller_session_continuation(self):
        engine = _PausingEngine(pages=3, page_size=4)
        with InferenceServing(engine, max_batch_size=2) as service:
            session = service.create_session()
            service.generate([1, 2], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            sequence = engine.created[0]
            engine.pause_next_call()
            blocker = service.submit([0], SamplingParams(max_new_tokens=1))
            self.assertTrue(engine.started.wait(5))
            completed, callbacks_done = [], Event()

            def blocked_done(_):
                completed.append("blocked")
                callbacks_done.set()

            try:
                blocked = service.submit([0] * 8, SamplingParams(max_new_tokens=2))
                blocked.future.add_done_callback(blocked_done)
                continuation = service.submit([4], SamplingParams(max_new_tokens=1), session_id=session)
                continuation.future.add_done_callback(lambda _: completed.append("continued"))
            finally:
                engine.resume.set()
            blocker.result(5)
            self.assertEqual(continuation.result(5).token_ids, (5,))
            with self.assertRaises(MemoryError):
                blocked.result(5)
            self.assertTrue(callbacks_done.wait(5))
            self.assertEqual(completed, ["continued", "blocked"])
            self.assertEqual(engine.histories[sequence], [1, 2, 3, 4])
            self.assertEqual(service.generate([2], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (3,))

    def test_cumulative_budget_counts_tail_token_but_not_retained_pages_twice(self):
        engine = _Engine(pages=2, page_size=2)
        with InferenceServing(engine) as service:
            session = service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=2), session_id=session, timeout=5)
            self.assertEqual(engine.cache.num_free_pages, 1)
            result = service.generate([4], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(result.token_ids, (5,))
            self.assertEqual(engine.cache.num_free_pages, 0)
            before = len(engine.calls)
            with self.assertRaises(ValueError):
                service.submit([], SamplingParams(max_new_tokens=1), session_id=session)
            self.assertEqual(len(engine.calls), before)

    def test_cancelling_a_queued_turn_preserves_the_previous_history_and_pending_token(self):
        engine = _PausingEngine()
        with InferenceServing(engine, max_batch_size=1) as service:
            session = service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=2), session_id=session, timeout=5)
            sequence = engine.created[0]
            engine.pause_next_call()
            blocker = service.submit([0], SamplingParams(max_new_tokens=1))
            self.assertTrue(engine.started.wait(5))
            queued = service.submit([7], SamplingParams(max_new_tokens=2), session_id=session)
            self.assertTrue(queued.cancel())
            engine.resume.set()
            blocker.result(5)
            with self.assertRaises(CancelledError):
                queued.result(5)
            self.assertEqual(engine.histories[sequence], [1, 2])
            result = service.generate([4], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(result.token_ids, (5,))
            self.assertEqual(engine.histories[sequence], [1, 2, 3, 4])

    def test_cancelling_an_active_turn_retires_session_only_after_submitted_work(self):
        engine = _PausingEngine()
        with InferenceServing(engine) as service:
            session = service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            sequence = engine.created[0]
            engine.pause_next_call()
            active = service.submit([4], SamplingParams(max_new_tokens=2), session_id=session)
            self.assertTrue(engine.started.wait(5))
            try:
                self.assertTrue(active.cancel())
                self.assertFalse(active.done())
                self.assertNotIn(sequence, engine.released)
            finally:
                engine.resume.set()
            with self.assertRaises(CancelledError):
                active.result(5)
            self.assertIn(sequence, engine.released)
            with self.assertRaises(KeyError):
                service.submit([5], SamplingParams(max_new_tokens=1), session_id=session)

    def test_release_session_waits_for_in_flight_turn_and_removes_its_pages(self):
        engine = _PausingEngine()
        with InferenceServing(engine) as service:
            session = service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            sequence = engine.created[0]
            engine.pause_next_call()
            active = service.submit([4], SamplingParams(max_new_tokens=2), session_id=session)
            self.assertTrue(engine.started.wait(5))
            released, errors = Event(), []

            def release():
                try:
                    service.release_session(session, timeout=5)
                except BaseException as error:
                    errors.append(error)
                finally:
                    released.set()

            closer = Thread(target=release)
            closer.start()
            try:
                self.assertFalse(released.wait(.05))
                self.assertNotIn(sequence, engine.released)
            finally:
                engine.resume.set()
            closer.join(5)
            self.assertFalse(closer.is_alive())
            self.assertEqual(errors, [])
            with self.assertRaises(CancelledError):
                active.result(5)
            self.assertEqual(engine.cache.num_free_pages, engine.pages)

    def test_release_notification_between_retirement_and_idle_wait_is_not_lost(self):
        engine = _Engine()
        with InferenceServing(engine) as service:
            session = service.create_session()
            service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            retired, proceed, notified = Event(), Event(), Event()
            original_retire, original_notify = service._retire_sessions, service._condition.notify
            errors = []

            def retire_then_pause():
                original_retire()
                if not retired.is_set():
                    retired.set()
                    assert proceed.wait(10), "Test did not resume the worker before its idle wait"

            def notify_release(*args, **kwargs):
                original_notify(*args, **kwargs)
                notified.set()

            def release():
                try:
                    service.release_session(session, timeout=5)
                except BaseException as error:
                    errors.append(error)

            with patch.object(service, "_retire_sessions", side_effect=retire_then_pause):
                with service._condition:
                    service._condition.notify()
                self.assertTrue(retired.wait(5))
                with patch.object(service._condition, "notify", side_effect=notify_release):
                    closer = Thread(target=release)
                    closer.start()
                    try:
                        self.assertTrue(notified.wait(5))
                        with service._condition:
                            self.assertTrue(service._sessions[session].closing)
                    finally:
                        proceed.set()
                    closer.join(6)
                    self.assertFalse(closer.is_alive())
                    self.assertEqual(errors, [])
            self.assertEqual(engine.cache.num_free_pages, engine.pages)

    def test_unconfirmed_completion_ends_jobs_but_retains_cache_and_reports_close_failure(self):
        class UnconfirmedEngine(_PausingEngine):
            refuse_release = False

            def release(self, identifier):
                self._owner()
                if self.refuse_release:
                    raise RuntimeError("Device completion is unconfirmed")
                super().release(identifier)

        engine = UnconfirmedEngine()
        service = InferenceServing(engine, max_batch_size=1)

        def cleanup():
            if hasattr(engine, "resume"):
                engine.resume.set()
            try:
                service.close()
            except RuntimeError:
                pass

        self.addCleanup(cleanup)
        active_session, idle_session = service.create_session(), service.create_session()
        for session, token in ((active_session, 1), (idle_session, 2)):
            service.generate([token], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
        before = {identifier: list(history) for identifier, history in engine.histories.items()}
        free_pages = engine.cache.num_free_pages
        engine.pause_next_call()
        engine.fail_call = len(engine.calls) + 1
        engine.refuse_release = True
        active = service.submit([4], SamplingParams(max_new_tokens=2), session_id=active_session)
        self.assertTrue(engine.started.wait(5))
        try:
            queued_session = service.create_session()
            queued = service.submit([5], SamplingParams(max_new_tokens=2), session_id=queued_session)
            one_shot = service.submit([6], SamplingParams(max_new_tokens=2))
        finally:
            engine.resume.set()
        for handle in (active, queued, one_shot):
            with self.assertRaises(RuntimeError):
                handle.result(5)
            with self.assertRaises(RuntimeError):
                list(handle.stream(timeout=5))
        with self.assertRaisesRegex(RuntimeError, "release inference resources") as raised:
            service.close()
        self.assertIn("unconfirmed", str(raised.exception.__cause__))
        self.assertEqual(engine.histories, before)
        self.assertEqual(engine.cache.num_free_pages, free_pages)
        self.assertEqual(engine.released, [])
        self.assertFalse(engine.closed)

    def test_session_identity_cannot_release_a_preexisting_engine_sequence(self):
        engine = _Engine()
        engine.histories["agent"] = [1, 2]
        engine._account()
        with InferenceServing(engine) as service:
            session = service.create_session("agent")
            service.generate([3], SamplingParams(max_new_tokens=1), session_id=session,
                             request_id="agent", timeout=5)
            self.assertEqual(engine.histories["agent"], [1, 2])
            service.release_session(session, timeout=5)
        self.assertEqual(engine.histories, {"agent": [1, 2]})
        self.assertNotIn("agent", engine.released)

    def test_version_change_rejects_continuation_before_any_new_engine_call(self):
        engine = _Engine()
        with InferenceServing(engine) as service:
            session = service.create_session()
            first = service.generate([1], SamplingParams(max_new_tokens=1), session_id=session, timeout=5)
            self.assertEqual(first.model_version, 7)
            before = len(engine.calls)
            engine.model_version = 8
            with self.assertRaises(RuntimeError):
                service.submit([4], SamplingParams(max_new_tokens=1), session_id=session).result(5)
            self.assertEqual(len(engine.calls), before)

    def test_async_turns_and_service_close_release_idle_sessions(self):
        engine = _Engine()
        with InferenceServing(engine) as service:
            session = service.create_session()

            async def run():
                first = await service.generate_async([1], SamplingParams(max_new_tokens=2), session_id=session)
                second = await service.generate_async([4], SamplingParams(max_new_tokens=1), session_id=session)
                self.assertEqual((first.token_ids, second.token_ids), ((2, 3), (5,)))

            asyncio.run(run())
            self.assertGreater(engine.pages - engine.cache.num_free_pages, 0)
        self.assertEqual(engine.cache.num_free_pages, engine.pages)
        self.assertFalse(engine.closed)
        self.assertEqual(len(engine.released), 1)


if __name__ == "__main__":
    unittest.main()

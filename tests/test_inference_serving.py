"""Serving scheduling, bounded admission and safe retirement under concurrency."""
import asyncio
from concurrent.futures import CancelledError, ThreadPoolExecutor
import importlib.util
from queue import Full
from threading import Event, Thread, get_ident
from types import SimpleNamespace
import unittest

from tierweave.inference.contracts import GenerationRows
from tierweave.inference.serving.scheduler import InferenceServing
from tierweave.inference.serving.generation import SamplingParams


class _Engine:
    """CPU logits with observable page allocation and an optional in-flight gate."""

    def __init__(self, *, pages=32, page_size=4, batch=4, gate=None, uniform=False, fail_call=None):
        self.parallel = None
        self.limits = SimpleNamespace(max_seq_len=64, vocab_size=8)
        self.cache = SimpleNamespace(num_free_pages=pages, page_size=page_size, max_seq_len=64)
        self.max_batch_size = batch
        self.max_batch_tokens = batch * self.limits.max_seq_len
        self.model_version = 7
        self.pages, self.gate, self.uniform, self.fail_call = pages, gate, uniform, fail_call
        self.started = Event()
        self.histories = {}
        self.calls, self.created, self.released = [], [], []
        self.output_rows = []
        self.thread_id = None
        self.in_flight = False
        self.closed = False

    def _owner(self):
        if self.thread_id is None:
            self.thread_id = get_ident()
        assert get_ident() == self.thread_id

    def create(self, identifier):
        self._owner()
        assert identifier not in self.histories
        self.histories[identifier] = []
        self.created.append(identifier)

    def cached_length(self, identifier):
        return len(self.histories[identifier])

    def release(self, identifier):
        self._owner()
        assert not self.in_flight, "Released pages while an engine call was running"
        del self.histories[identifier]
        self.released.append(identifier)
        self._account()

    def _account(self):
        size = self.cache.page_size
        occupied = sum((len(history) + size - 1) // size for history in self.histories.values())
        assert occupied <= self.pages, "Admitted requests deadlocked on KV capacity"
        self.cache.num_free_pages = self.pages - occupied

    def _execute(self, identifiers, tokens, kind):
        import torch

        self._owner()
        assert not self.in_flight
        assert len(identifiers) <= self.max_batch_size
        self.in_flight = True
        self.calls.append((kind, tuple(identifiers), tuple(tokens.shape),
                           tuple(len(self.histories[identifier]) for identifier in identifiers)))
        self.started.set()
        try:
            if self.gate is not None and len(self.calls) == 1:
                assert self.gate.wait(10), "Test did not release the engine gate"
            if len(self.calls) == self.fail_call:
                raise RuntimeError("engine batch failed")
            output = torch.zeros((*tokens.shape, self.limits.vocab_size), device=tokens.device)
            for row, identifier in enumerate(identifiers):
                for col, token in enumerate(tokens[row].tolist()):
                    self.histories[identifier].append(token)
                    if not self.uniform:
                        output[row, col, (token + 1) % self.limits.vocab_size] = 3
            self._account()
            return output
        finally:
            self.in_flight = False

    def generation_step(self, identifiers, tokens, *, phase, rows):
        assert phase == "prefill" or phase == "decode" and tokens.shape[1] == 1
        scores = self._execute(identifiers, tokens, phase)[:, -1]
        self.output_rows.append(rows)
        ids = scores[list(rows.greedy)].argmax(dim=-1) if rows.greedy else None
        logits = scores[list(rows.sample)] if rows.sample else None
        return ids, logits

    def close(self):
        self._owner()
        assert not self.histories and not self.in_flight
        self.closed = True


class SamplingParamsTests(unittest.TestCase):
    def test_fp32_sampling_range_is_checked_before_admission(self):
        for name in ("temperature", "top_p"):
            for value in (False, True, 1e-50, 2.0**-127, 2.0**128, 10**500, float("inf"), float("nan")):
                with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                    SamplingParams(**{name: value})
        self.assertEqual(SamplingParams(temperature=0, top_p=1).temperature, 0)
        self.assertEqual(SamplingParams(temperature=2.0**-126).temperature, 2.0**-126)
        self.assertEqual(SamplingParams(top_p=2.0**-126).top_p, 2.0**-126)
        maximum = float.fromhex("0x1.fffffep+127")
        self.assertEqual(SamplingParams(temperature=maximum).temperature, maximum)


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires existing PyTorch")
class InferenceServingTests(unittest.TestCase):
    def test_real_gpt_batched_cached_generation_matches_full_forward(self):
        import torch
        from tierweave.inference import InferenceEngine
        from tierweave.inference.adapters.gpt import gpt_adapter
        from tierweave.modeling.gpt import GPTConfig, build_gpt

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = build_gpt(GPTConfig(vocab_size=13, max_seq_len=16, num_layers=2,
                                       hidden_size=8, num_heads=2, intermediate_size=12)).eval()
        prompts = ([1, 2, 3], [4], [5, 6, 7, 8, 9])
        expected = []
        with torch.no_grad():
            for prompt in prompts:
                history, generated = list(prompt), []
                for _ in range(4):
                    token = int(model(torch.tensor([history]))[0, -1].argmax())
                    generated.append(token)
                    history.append(token)
                expected.append(tuple(generated))
        with InferenceEngine(gpt_adapter(model), page_size=2, num_pages=16, max_batch_size=3) as engine:
            with InferenceServing(engine, prefill_chunk_size=2, token_budget=4) as service:
                handles = [service.submit(prompt, SamplingParams(max_new_tokens=4)) for prompt in prompts]
                self.assertEqual([handle.result(10).token_ids for handle in handles], expected)
            self.assertEqual(engine.cache.num_free_pages, 16)

    def test_worker_submits_cpu_tokens_under_non_cpu_default_device(self):
        import torch

        class Serving(InferenceServing):
            def _run(self):
                with torch.device("meta"):
                    super()._run()

        with Serving(_Engine()) as service:
            result = service.generate([1], SamplingParams(max_new_tokens=2), timeout=5)
            self.assertEqual(result.token_ids, (2, 3))

    def test_greedy_stream_stop_and_borrowed_engine_lifetime(self):
        engine = _Engine()
        with InferenceServing(engine, prefill_chunk_size=2) as service:
            handle = service.submit([1, 2, 3], SamplingParams(max_new_tokens=6, stop_token_ids=(6,)),
                                    request_id="stop")
            events = list(handle.stream(timeout=5))
            result = handle.result(5)
            self.assertEqual([event.token_id for event in events], [4, 5, 6])
            self.assertEqual([event.index for event in events], [0, 1, 2])
            self.assertEqual(result.prompt_tokens, (1, 2, 3))
            self.assertEqual(result.token_ids, (4, 5, 6))
            self.assertEqual((result.finish_reason, result.model_version), ("stop", 7))
            self.assertFalse(handle.cancel())
        self.assertEqual(engine.cache.num_free_pages, engine.pages)
        self.assertFalse(engine.closed)
        self.assertNotEqual(engine.thread_id, get_ident())

    def test_multithreaded_submit_serializes_engine_and_does_not_require_stream_consumers(self):
        engine = _Engine()
        with InferenceServing(engine, max_pending=32, token_budget=4) as service:
            with ThreadPoolExecutor(max_workers=8) as clients:
                handles = list(clients.map(lambda i: service.submit([i % 8], SamplingParams(max_new_tokens=8)),
                                           range(24)))
            for index, handle in enumerate(handles):
                result = handle.result(10)
                self.assertEqual(result.token_ids, tuple((index + step) % 8 for step in range(1, 9)))
        self.assertEqual(len(engine.released), 24)

    def test_same_query_length_batches_and_decode_progresses_during_long_prefill(self):
        gate = Event()
        engine = _Engine(gate=gate)
        with InferenceServing(engine, max_batch_size=3, prefill_chunk_size=2, token_budget=4) as service:
            blocker = service.submit([0], SamplingParams(max_new_tokens=1), request_id="blocker")
            self.assertTrue(engine.started.wait(5))
            short = service.submit([2], SamplingParams(max_new_tokens=4), request_id="short")
            long = service.submit([1] * 7, SamplingParams(max_new_tokens=2), request_id="long")
            peer = service.submit([3] * 7, SamplingParams(max_new_tokens=2), request_id="peer")
            gate.set()
            for handle in (blocker, short, long, peer):
                handle.result(10)
        calls = engine.calls
        first_decode = next(i for i, call in enumerate(calls) if call[0] == "decode" and "short" in call[1])
        last_prefill = max(i for i, call in enumerate(calls) if call[0] == "prefill" and "long" in call[1])
        self.assertLess(first_decode, last_prefill)
        self.assertTrue(any(call[0] == "prefill" and set(call[1]) == {"long", "peer"} for call in calls))
        self.assertTrue(all(shape[0] * shape[1] <= 4 for _, _, shape, _ in calls))

    def test_page_reservation_serializes_requests_that_cannot_finish_together(self):
        gate = Event()
        engine = _Engine(pages=2, page_size=4, gate=gate)
        with InferenceServing(engine, max_batch_size=2) as service:
            params = SamplingParams(max_new_tokens=5)
            first = service.submit([1, 2], params, request_id="first")
            self.assertTrue(engine.started.wait(5))
            second = service.submit([3, 4], params, request_id="second")
            self.assertEqual(engine.created, ["first"])
            gate.set()
            first.result(5)
            second.result(5)
        first_second_call = next(i for i, call in enumerate(engine.calls) if "second" in call[1])
        last_first_call = max(i for i, call in enumerate(engine.calls) if "first" in call[1])
        self.assertGreater(first_second_call, last_first_call)
        self.assertEqual(engine.cache.num_free_pages, 2)

    def test_cancel_in_flight_and_queued_requests_releases_only_after_completion(self):
        gate = Event()
        engine = _Engine(gate=gate)
        with InferenceServing(engine, max_pending=1) as service:
            active = service.submit([1], SamplingParams(max_new_tokens=3), request_id="active")
            self.assertTrue(engine.started.wait(5))
            queued = service.submit([2], SamplingParams(max_new_tokens=3), request_id="queued")
            with self.assertRaises(Full):
                service.submit([3], SamplingParams(max_new_tokens=3))
            self.assertTrue(active.cancel())
            self.assertTrue(queued.cancel())
            self.assertFalse(active.cancel())
            self.assertFalse(active.done())
            self.assertEqual(engine.released, [])
            gate.set()
            for handle in (active, queued):
                with self.assertRaises(CancelledError):
                    handle.result(5)
                with self.assertRaises(CancelledError):
                    list(handle.stream(timeout=5))
        self.assertEqual(engine.created, ["active"])
        self.assertEqual(engine.released, ["active"])

    def test_close_joins_in_flight_work_and_closes_owned_engine(self):
        gate, closed = Event(), Event()
        engine = _Engine(gate=gate)
        service = InferenceServing(engine, own_engine=True)
        handle = service.submit([1], SamplingParams(max_new_tokens=3))
        self.assertTrue(engine.started.wait(5))
        closer = Thread(target=lambda: (service.close(), closed.set()))
        closer.start()
        self.assertFalse(closed.wait(.05))
        self.assertEqual(engine.released, [])
        gate.set()
        closer.join(5)
        self.assertFalse(closer.is_alive())
        self.assertTrue(engine.closed)
        with self.assertRaises(CancelledError):
            handle.result(5)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            service.submit([1], SamplingParams(max_new_tokens=1))
        service.close()

    def test_engine_error_finishes_all_requests_and_streams(self):
        gate = Event()
        engine = _Engine(gate=gate, fail_call=1)
        with InferenceServing(engine, own_engine=True) as service:
            handles = [service.submit([1], SamplingParams(max_new_tokens=3))]
            self.assertTrue(engine.started.wait(5))
            handles.extend(service.submit([2], SamplingParams(max_new_tokens=3)) for _ in range(3))
            gate.set()
            for handle in handles:
                with self.assertRaisesRegex(RuntimeError, "engine batch failed"):
                    handle.result(5)
                with self.assertRaisesRegex(RuntimeError, "engine batch failed"):
                    list(handle.stream(timeout=5))
        self.assertTrue(engine.closed)

    def test_request_seed_is_independent_of_batching_and_other_requests(self):
        params = SamplingParams(temperature=.7, top_k=5, top_p=.8, seed=123, max_new_tokens=12)
        with InferenceServing(_Engine(uniform=True), prefill_chunk_size=1) as service:
            expected = service.generate([1, 2, 3], params, timeout=5).token_ids
        gate = Event()
        engine = _Engine(uniform=True, gate=gate)
        with InferenceServing(engine, prefill_chunk_size=4) as service:
            first = service.submit([4], SamplingParams(max_new_tokens=1))
            self.assertTrue(engine.started.wait(5))
            peer = service.submit([4], SamplingParams(temperature=1, seed=999, max_new_tokens=14))
            target = service.submit([1, 2, 3], params)
            gate.set()
            self.assertEqual(target.result(5).token_ids, expected)
            first.result(5)
            peer.result(5)

    def test_integer_temperature_beyond_int64_samples_like_float(self):
        with InferenceServing(_Engine()) as service:
            def generate(temperature):
                params = SamplingParams(temperature=temperature, seed=42, max_new_tokens=4)
                return service.generate([1], params, timeout=5).token_ids

            self.assertEqual(generate(10**24), generate(1e24))

    def test_sampling_extreme_finite_logits_preserves_both_probabilities(self):
        import torch
        from unittest.mock import patch

        maximum = torch.finfo(torch.float32).max
        request = SimpleNamespace(sampling=SamplingParams(temperature=maximum), generator=torch.Generator())
        logits = torch.tensor([maximum, -maximum])
        with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw:
            InferenceServing._sample(torch, request, logits)
        expected = (logits.double() / maximum).softmax(-1).float()
        torch.testing.assert_close(draw.call_args.args[0], expected)

    def test_batch_requests_only_finishing_rows_with_their_sampling_mode(self):
        gate = Event()
        engine = _Engine(gate=gate)
        greedy = SamplingParams(max_new_tokens=1)
        stochastic = SamplingParams(temperature=1, seed=17, max_new_tokens=1)
        with InferenceServing(engine, prefill_chunk_size=2) as service:
            prime = service.submit([1], greedy)
            self.assertTrue(engine.started.wait(5))
            try:
                long = service.submit([1, 2, 3, 4, 5], greedy)
                short = service.submit([3, 4], greedy)
                random = service.submit([3, 4], stochastic)
            finally:
                gate.set()
            self.assertEqual(prime.result(5).token_ids, (2,))
            self.assertEqual(long.result(5).token_ids, (6,))
            self.assertEqual(short.result(5).token_ids, (5,))
            self.assertEqual(len(random.result(5).token_ids), 1)
        self.assertIn(GenerationRows((1,), (2,)), engine.output_rows)
        self.assertIn(GenerationRows((), ()), engine.output_rows)

    def test_nonfinite_greedy_row_is_reported_only_if_request_still_needs_a_token(self):
        class NonfiniteEngine(_Engine):
            def generation_step(self, identifiers, tokens, *, phase, rows):
                ids, logits = super().generation_step(identifiers, tokens, phase=phase, rows=rows)
                if rows.greedy and int(tokens[0, -1]) == 7:
                    ids[0] = -1
                return ids, logits

        gate = Event()
        engine = NonfiniteEngine(gate=gate)
        with InferenceServing(engine) as service:
            abandoned = service.submit([7], SamplingParams(max_new_tokens=1))
            self.assertTrue(engine.started.wait(5))
            try:
                self.assertTrue(abandoned.cancel())
            finally:
                gate.set()
            with self.assertRaises(CancelledError):
                abandoned.result(5)
            self.assertEqual(service.generate([2], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (3,))
            with self.assertRaisesRegex(ValueError, "finite model logits"):
                service.generate([7], SamplingParams(max_new_tokens=1), timeout=5)

    def test_nonfinite_rows_release_only_the_affected_requests(self):
        class NonfiniteEngine(_Engine):
            def generation_step(self, identifiers, tokens, *, phase, rows):
                ids, logits = super().generation_step(identifiers, tokens, phase=phase, rows=rows)
                if rows.greedy and rows.sample:
                    ids[0] = -1
                    logits[0, 0] = float("nan")
                return ids, logits

        gate = Event()
        engine = NonfiniteEngine(gate=gate)
        greedy = SamplingParams(max_new_tokens=1)
        sample = SamplingParams(temperature=2.0**-126, top_p=2.0**-126, max_new_tokens=1)
        with InferenceServing(engine) as service:
            session = service.create_session("bad")
            prime = service.submit([1], greedy)
            self.assertTrue(engine.started.wait(5))
            try:
                bad_id = service.submit([2], greedy, session_id=session)
                bad_logits = service.submit([3], sample)
                healthy = service.submit([4], sample)
            finally:
                gate.set()
            prime.result(5)
            for handle in (bad_id, bad_logits):
                with self.assertRaisesRegex(ValueError, "finite model logits"):
                    handle.result(5)
                handle.retired.result(5)
            self.assertEqual(healthy.result(5).token_ids, (5,))
            self.assertEqual(engine.cache.num_free_pages, engine.pages)
            self.assertEqual(service.create_session(session), session)
            self.assertEqual(service.generate([5], greedy, session_id=session, timeout=5).token_ids, (6,))

    def test_old_handle_cannot_cancel_reused_request_id(self):
        engine = _Engine()
        with InferenceServing(engine) as service:
            old = service.submit([1], SamplingParams(max_new_tokens=1), request_id="same")
            old.result(5)
            new = service.submit([2], SamplingParams(max_new_tokens=4), request_id="same")
            self.assertFalse(old.cancel())
            self.assertEqual(new.result(5).token_ids, (3, 4, 5, 6))

    def test_failed_create_does_not_release_preexisting_engine_sequence(self):
        engine = _Engine()
        engine.histories["occupied"] = [1, 2]
        engine._account()
        with InferenceServing(engine) as service:
            handle = service.submit([3], SamplingParams(max_new_tokens=1), request_id="occupied")
            with self.assertRaises(AssertionError):
                handle.result(5)
        self.assertEqual(engine.histories, {"occupied": [1, 2]})
        self.assertEqual(engine.released, [])

    def test_invalid_request_id_fails_synchronously_without_poisoning_service(self):
        with InferenceServing(_Engine()) as service:
            for identifier in ("", " ", " leading", "trailing ", "\t"):
                with self.subTest(identifier=identifier), self.assertRaisesRegex(ValueError, "trimmed"):
                    service.submit([1], SamplingParams(max_new_tokens=1), request_id=identifier)
            self.assertEqual(service.generate([1], SamplingParams(max_new_tokens=1), timeout=5).token_ids, (2,))

    def test_async_result_and_cancel_propagate_to_worker(self):
        gate = Event()
        engine = _Engine(gate=gate)
        with InferenceServing(engine) as service:
            async def run():
                task = asyncio.create_task(service.generate_async([1], SamplingParams(max_new_tokens=3)))
                self.assertTrue(await asyncio.to_thread(engine.started.wait, 5))
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                gate.set()
                result = await service.generate_async([2], SamplingParams(max_new_tokens=1))
                self.assertEqual(result.token_ids, (3,))
            asyncio.run(run())
        self.assertEqual(len(engine.released), 2)

    def test_admission_rejects_impossible_requests_and_invalid_inputs(self):
        with InferenceServing(_Engine(pages=1, page_size=4)) as service:
            for prompt, params in (([], SamplingParams(max_new_tokens=1)),
                                   ([8], SamplingParams(max_new_tokens=1)),
                                   ([True], SamplingParams(max_new_tokens=1)),
                                   ([1], SamplingParams(max_new_tokens=6)),
                                   ([1], SamplingParams(max_new_tokens=1, stop_token_ids=(8,)))):
                with self.subTest(prompt=prompt, params=params), self.assertRaises(ValueError):
                    service.submit(prompt, params)
            # Exactly four cached tokens suffice for a fifth returned token.
            result = service.generate([1, 2], SamplingParams(max_new_tokens=3), timeout=5)
            self.assertEqual(len(result.token_ids), 3)

    def test_parameter_validation(self):
        for values in ({"temperature": -1}, {"temperature": float("nan")}, {"top_p": 0},
                       {"top_p": 1.1}, {"top_k": True}, {"max_new_tokens": 0}, {"seed": -1}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SamplingParams(**values)
        for values in ({"max_pending": 0}, {"max_batch_size": 5}, {"prefill_chunk_size": 0},
                       {"token_budget": 0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                InferenceServing(_Engine(batch=4), **values)


if __name__ == "__main__":
    unittest.main()

"""Bounded, in-process generation with one thread owning engine execution.

The service borrows its engine exclusively until close. HTTP, persistent sessions
and shared prefixes are outside this interface. Cancellation retires a request
after its current engine call returns; it never frees in-flight cache pages.
"""
from __future__ import annotations

import asyncio
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import math
from queue import Empty, Full, Queue
from threading import Condition, Event, Thread, current_thread
from typing import Any, Iterator, Sequence
from uuid import uuid4


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 32
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        for name in ("temperature", "top_p"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("temperature must be nonnegative and top_p must be in (0, 1]")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("top_k must be a nonnegative integer")
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if self.seed is not None and (type(self.seed) is not int or not 0 <= self.seed < 2**63):
            raise ValueError("seed must be an integer in [0, 2**63)")
        stops = tuple(self.stop_token_ids)
        if any(type(token) is not int or token < 0 for token in stops):
            raise ValueError("stop_token_ids must contain nonnegative integers")
        object.__setattr__(self, "stop_token_ids", stops)


@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_id: int
    index: int
    logprob: float | None = None


@dataclass(frozen=True)
class GenerationResult:
    request_id: str
    prompt_tokens: tuple[int, ...]
    token_ids: tuple[int, ...]
    finish_reason: str
    model_version: Any


_END = object()


class GenerationHandle:
    """One result future and a single-consumer stream of generated tokens.

    The stream includes a generated stop token. Errors and cancellation surface
    through both result() and the end of iteration. An abandoned stream cannot
    block engine execution: its queue holds at most max_new_tokens plus one
    completion marker. Log probabilities are not produced by this first adapter.
    """

    def __init__(self, request_id: str, max_new_tokens: int, cancel: Any) -> None:
        self.request_id = request_id
        self.future: Future[GenerationResult] = Future()
        self._events: Queue[Any] = Queue(maxsize=max_new_tokens + 1)
        self._cancel = cancel

    def cancel(self) -> bool:
        """Request cancellation; already submitted engine work is allowed to finish."""
        return self._cancel()

    def result(self, timeout: float | None = None) -> GenerationResult:
        return self.future.result(timeout)

    async def result_async(self) -> GenerationResult:
        return await asyncio.wrap_future(self.future)

    def done(self) -> bool:
        return self.future.done()

    def stream(self, timeout: float | None = None) -> Iterator[TokenEvent]:
        """Iterate events; timeout, when supplied, applies to each wait."""
        while True:
            try:
                event = self._events.get(timeout=timeout)
            except Empty as error:
                raise TimeoutError("No generation event became available") from error
            if event is _END:
                self._events.put_nowait(_END)
                self.future.result()
                return
            yield event

    def __iter__(self) -> Iterator[TokenEvent]:
        return self.stream()


@dataclass
class _Request:
    id: str
    prompt: tuple[int, ...]
    sampling: SamplingParams
    pages: int
    handle: GenerationHandle
    cancelled: Event = field(default_factory=Event)
    generated: list[int] = field(default_factory=list)
    prefilled: int = 0
    created: bool = False
    generator: Any = None
    model_version: Any = None


class InferenceServing:
    """A bounded request queue around a serial inference engine.

    max_pending bounds waiting requests; max_batch_size also bounds admitted
    requests. token_budget bounds tokens in each engine call. Every scheduling
    round gives decode a turn before another prefill chunk. Admission reserves
    each request's worst-case KV pages, so admitted requests can finish without
    preempting one another. The final sampled token need not enter the cache.

    The engine and its cache must not be used or mutated elsewhere while this
    service is alive. By default close releases requests but leaves the borrowed
    engine open; own_engine=True also closes it on the worker thread.
    """

    def __init__(self, engine: Any, *, max_pending: int = 128,
                 max_batch_size: int | None = None, prefill_chunk_size: int = 128,
                 token_budget: int = 1024, own_engine: bool = False) -> None:
        maximum = engine.max_batch_size
        batch = maximum if max_batch_size is None else max_batch_size
        for name, value in (("max_pending", max_pending), ("max_batch_size", batch),
                            ("prefill_chunk_size", prefill_chunk_size), ("token_budget", token_budget)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if batch > maximum:
            raise ValueError("max_batch_size exceeds the engine's batch capacity")
        if type(own_engine) is not bool:
            raise TypeError("own_engine must be a bool")
        self.engine = engine
        self.max_pending, self.max_batch_size = max_pending, batch
        self.prefill_chunk_size, self.token_budget = prefill_chunk_size, token_budget
        self._capacity_pages = engine.cache.num_free_pages
        self._page_size = engine.cache.page_size
        self._max_seq_len = min(engine.limits.max_seq_len, engine.cache.max_seq_len)
        self._vocab_size = engine.limits.vocab_size
        self._own_engine = own_engine
        self._condition = Condition()
        self._pending: deque[_Request] = deque()
        self._live: dict[str, _Request] = {}
        self._active: dict[str, _Request] = {}
        self._prefill_ready: deque[str] = deque()
        self._decode_ready: deque[str] = deque()
        self._reserved = 0
        self._closing = False
        self._failure: BaseException | None = None
        self._close_error: BaseException | None = None
        self._worker = Thread(target=self._run, name="tierweave-inference", daemon=True)
        self._worker.start()

    def submit(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
               *, request_id: str | None = None) -> GenerationHandle:
        params = SamplingParams() if sampling_params is None else sampling_params
        if not isinstance(params, SamplingParams):
            raise TypeError("sampling_params must be SamplingParams")
        prompt = tuple(prompt_tokens)
        if not prompt or any(type(token) is not int or not 0 <= token < self._vocab_size for token in prompt):
            raise ValueError("prompt_tokens must be a nonempty sequence of vocabulary token IDs")
        if any(token >= self._vocab_size for token in params.stop_token_ids):
            raise ValueError("stop_token_ids must belong to the model vocabulary")
        length = len(prompt) + params.max_new_tokens - 1
        pages = (length + self._page_size - 1) // self._page_size
        if length > self._max_seq_len or pages > self._capacity_pages:
            raise ValueError("Request's prompt and generation budget exceed the engine's cache capacity")
        identifier = uuid4().hex if request_id is None else request_id
        if type(identifier) is not str or not identifier or identifier.strip() != identifier:
            raise ValueError("request_id must be nonempty trimmed text")
        with self._condition:
            if self._closing or self._failure is not None:
                raise RuntimeError("Inference serving is closed or failed") from self._failure
            if identifier in self._live:
                raise ValueError("request_id is already in use")
            if len(self._pending) >= self.max_pending:
                raise Full("Inference request queue is full")
            handle = GenerationHandle(identifier, params.max_new_tokens, lambda: self._cancel(identifier, handle))
            request = _Request(identifier, prompt, params, pages, handle)
            # asyncio cancellation also cancels its wrapped concurrent Future.
            handle.future.add_done_callback(lambda future: self._cancel(identifier, handle) if future.cancelled() else None)
            self._live[identifier] = request
            self._pending.append(request)
            self._condition.notify()
            return handle

    def generate(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                 *, request_id: str | None = None, timeout: float | None = None) -> GenerationResult:
        return self.submit(prompt_tokens, sampling_params, request_id=request_id).result(timeout)

    async def generate_async(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                             *, request_id: str | None = None) -> GenerationResult:
        return await self.submit(prompt_tokens, sampling_params, request_id=request_id).result_async()

    def _cancel(self, identifier: str, handle: GenerationHandle) -> bool:
        with self._condition:
            request = self._live.get(identifier)
            if request is None or request.handle is not handle or request.cancelled.is_set():
                return False
            request.cancelled.set()
            self._condition.notify()
            return True

    def close(self) -> None:
        """Stop admission, cancel requests and join the current engine call."""
        if current_thread() is self._worker:
            raise RuntimeError("close must be called outside the serving worker")
        with self._condition:
            self._closing = True
            for request in self._live.values():
                request.cancelled.set()
            self._condition.notify()
        self._worker.join()
        if self._close_error is not None:
            raise RuntimeError("Failed to close the owned inference engine") from self._close_error

    def __enter__(self) -> InferenceServing:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _finish(self, request: _Request, reason: str | None = None,
                error: BaseException | None = None) -> None:
        if request.created:
            self.engine.release(request.id)
            request.created = False
        if self._active.pop(request.id, None) is not None:
            self._reserved -= request.pages
        self._prefill_ready = deque(identifier for identifier in self._prefill_ready if identifier != request.id)
        self._decode_ready = deque(identifier for identifier in self._decode_ready if identifier != request.id)
        with self._condition:
            self._live.pop(request.id, None)
        future = request.handle.future
        if not future.done():
            if error is None and request.cancelled.is_set():
                future.cancel()
            elif future.set_running_or_notify_cancel():
                # Atomically claim completion against Future.cancel(), including
                # cancellation propagated by asyncio.wrap_future.
                if error is not None:
                    future.set_exception(error)
                else:
                    future.set_result(GenerationResult(request.id, request.prompt, tuple(request.generated),
                                                       reason or "length", request.model_version))
        request.handle._events.put_nowait(_END)

    def _retire_cancelled(self) -> None:
        with self._condition:
            cancelled = [request for request in self._pending if request.cancelled.is_set()]
            self._pending = deque(request for request in self._pending if not request.cancelled.is_set())
        cancelled.extend(request for request in tuple(self._active.values()) if request.cancelled.is_set())
        for request in cancelled:
            self._finish(request)

    def _admit(self, torch: Any) -> None:
        while len(self._active) < self.max_batch_size:
            with self._condition:
                if self._closing or not self._pending:
                    return
                request = self._pending[0]
                if request.pages > self._capacity_pages - self._reserved:
                    return
                self._pending.popleft()
            if request.cancelled.is_set():
                self._finish(request)
                continue
            self._active[request.id] = request
            self._reserved += request.pages
            self.engine.create(request.id)
            request.created = True
            request.model_version = getattr(self.engine, "model_version", None)
            request.generator = torch.Generator(device="cpu")
            if request.sampling.seed is None:
                request.generator.seed()
            else:
                request.generator.manual_seed(request.sampling.seed)
            self._prefill_ready.append(request.id)

    @staticmethod
    def _sample(torch: Any, request: _Request, logits: Any) -> int:
        scores = logits.detach().to(device="cpu", dtype=torch.float32)
        if not bool(torch.isfinite(scores).all()):
            raise ValueError("Sampling requires finite model logits")
        params = request.sampling
        if params.temperature == 0:
            return int(scores.argmax())
        scores = (scores - scores.max()) / params.temperature
        if params.top_k:
            values, indices = scores.topk(min(params.top_k, scores.numel()))
            scores = torch.full_like(scores, -float("inf")).scatter_(0, indices, values)
        if params.top_p < 1:
            values, indices = scores.sort(descending=True)
            probabilities = values.softmax(dim=-1)
            remove = probabilities.cumsum(dim=-1) - probabilities >= params.top_p
            values = values.masked_fill(remove, -float("inf"))
            scores = torch.empty_like(scores).scatter_(0, indices, values)
        return int(torch.multinomial(scores.softmax(dim=-1), 1, generator=request.generator))

    def _execute(self, torch: Any, batch: list[_Request], length: int, prefill: bool) -> None:
        for request in batch:
            if getattr(self.engine, "model_version", None) != request.model_version:
                raise RuntimeError("Model version changed during a generation request")
        tokens = [request.prompt[request.prefilled:request.prefilled + length] if prefill else
                  (request.generated[-1],) for request in batch]
        inputs = torch.tensor(tokens, dtype=torch.int64)
        method = self.engine.prefill if prefill else self.engine.decode
        logits = method([request.id for request in batch], inputs)
        if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                or tuple(logits.shape) != (len(batch), length, self._vocab_size)):
            raise ValueError("Engine must return CPU logits with shape [batch, query_length, vocabulary]")
        for index, request in enumerate(batch):
            if request.cancelled.is_set():
                self._finish(request)
                continue
            if prefill:
                request.prefilled += length
                if request.prefilled < len(request.prompt):
                    self._prefill_ready.append(request.id)
                    continue
            token = self._sample(torch, request, logits[index, -1])
            request.generated.append(token)
            request.handle._events.put_nowait(TokenEvent(request.id, token, len(request.generated) - 1))
            if token in request.sampling.stop_token_ids:
                self._finish(request, "stop")
            elif len(request.generated) == request.sampling.max_new_tokens:
                self._finish(request, "length")
            else:
                self._decode_ready.append(request.id)

    def _decode(self, torch: Any) -> None:
        batch = []
        while self._decode_ready and len(batch) < min(self.max_batch_size, self.token_budget):
            request = self._active.get(self._decode_ready.popleft())
            if request is not None and request.cancelled.is_set():
                self._finish(request)
            elif request is not None:
                batch.append(request)
        if batch:
            self._execute(torch, batch, 1, False)

    def _prefill(self, torch: Any) -> None:
        batch, length = [], 0
        for _ in range(len(self._prefill_ready)):
            request = self._active.get(self._prefill_ready.popleft())
            if request is None:
                continue
            if request.cancelled.is_set():
                self._finish(request)
                continue
            chunk = min(self.prefill_chunk_size, self.token_budget, len(request.prompt) - request.prefilled)
            if not batch:
                length = chunk
            if chunk == length and len(batch) < min(self.max_batch_size, self.token_budget // length):
                batch.append(request)
            else:
                self._prefill_ready.append(request.id)
        if batch:
            self._execute(torch, batch, length, True)

    def _abort(self, error: BaseException) -> None:
        with self._condition:
            self._failure = error
            self._closing = True
            requests = tuple(self._live.values())
            self._pending.clear()
        for request in requests:
            try:
                self._finish(request, error=error)
            except BaseException:
                # A failing release must not strand another request's Future.
                if (not request.handle.future.done()
                        and request.handle.future.set_running_or_notify_cancel()):
                    request.handle.future.set_exception(error)
                request.handle._events.put_nowait(_END)
        with self._condition:
            self._live.clear()

    def _run(self) -> None:
        try:
            import torch

            while True:
                self._retire_cancelled()
                with self._condition:
                    if self._closing:
                        break
                    if not self._active and not self._pending:
                        self._condition.wait()
                        continue
                self._admit(torch)
                self._decode(torch)
                self._prefill(torch)
            self._retire_cancelled()
        except BaseException as error:
            self._abort(error)
        finally:
            if self._own_engine:
                try:
                    self.engine.close()
                except BaseException as error:
                    self._close_error = error


__all__ = ("SamplingParams", "TokenEvent", "GenerationResult", "GenerationHandle", "InferenceServing")

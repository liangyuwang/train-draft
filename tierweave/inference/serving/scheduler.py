"""Bounded generation with one thread owning local or distributed engine execution.

The service borrows its engine exclusively until close. Sessions retain cache
between generation jobs; HTTP and shared prefixes remain outside this interface.
Cancellation never frees in-flight cache pages.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import math
from queue import Full
from threading import Condition, Event, Thread, current_thread
from typing import Any, Sequence
from uuid import uuid4

from ..backends.distributed import CommandRejected
from ..contracts import FP32_MAX, GenerationRows
from .generation import GenerationHandle, GenerationResult, SamplingParams, SessionNotFoundError, TokenEvent, _END


@dataclass
class _Session:
    id: str | None
    sequence_id: str
    model_version: Any
    identity_cost: int
    created: bool = False
    length: int = 0
    pending_token: int | None = None
    pages: int = 0  # Actual retained pages when idle; reserved budget while active.
    busy: str | None = None
    closing: bool = False
    released: Future[None] = field(default_factory=Future)


@dataclass
class _Request:
    id: str
    prompt: tuple[int, ...]
    sampling: SamplingParams
    pages: int
    handle: GenerationHandle
    session: _Session
    inputs: tuple[int, ...]
    cancelled: Event = field(default_factory=Event)
    generated: list[int] = field(default_factory=list)
    prefilled: int = 0
    generator: Any = None


class InferenceServing:
    """A bounded request queue around a serial inference engine.

    max_pending bounds waiting requests; max_batch_size also bounds admitted
    requests. token_budget bounds tokens in each engine call. Every scheduling
    round gives decode a turn before another prefill chunk. Admission reserves
    each request's worst-case KV pages, so admitted requests can finish without
    preempting one another. Idle sessions retain their actual pages, not their
    last generation budget. A final sampled token is appended on the next turn.

    The engine and its cache must not be used or mutated elsewhere while this
    service is alive. By default close releases requests but leaves the borrowed
    engine open; own_engine=True also closes it on the worker thread. Sessions
    allow one live job each and must be released explicitly or by service close.
    """

    def __init__(self, engine: Any, *, max_pending: int = 128,
                 max_batch_size: int | None = None, prefill_chunk_size: int = 128,
                 token_budget: int = 1024, max_sessions: int = 128,
                 own_engine: bool = False, control_store: Any = None) -> None:
        if engine.parallel is not None and engine.parallel.rank != 0:
            raise ValueError("Only the replica group leader schedules requests; other ranks call run_serving_worker")
        if engine.parallel is not None and control_store is None:
            raise ValueError("Distributed serving requires an explicit CPU control_store")
        if engine.parallel is None and control_store is not None:
            raise ValueError("A control store is only used by a distributed serving group")
        if engine.cache is None:
            raise ValueError("Generation serving requires an engine with KV pages")
        maximum = engine.max_batch_size
        batch = maximum if max_batch_size is None else max_batch_size
        configuration_error = None
        try:
            for name, value in (("max_pending", max_pending), ("max_batch_size", batch),
                                ("prefill_chunk_size", prefill_chunk_size), ("token_budget", token_budget),
                                ("max_sessions", max_sessions)):
                if type(value) is not int or value < 1:
                    raise ValueError(f"{name} must be a positive integer")
            if batch > maximum:
                raise ValueError("max_batch_size exceeds the engine's batch capacity")
            token_budget = min(token_budget, engine.max_batch_tokens)
            if type(own_engine) is not bool:
                raise TypeError("own_engine must be a bool")
        except (ValueError, TypeError) as error:
            if engine.parallel is None:
                raise
            configuration_error = error
        self.engine = engine
        self.max_pending, self.max_batch_size = max_pending, batch
        self.prefill_chunk_size, self.token_budget = prefill_chunk_size, token_budget
        self.max_sessions = max_sessions
        self._capacity_pages = engine.cache.num_free_pages
        self._page_size = engine.cache.page_size
        self._max_seq_len = min(engine.limits.max_seq_len, engine.cache.max_seq_len)
        self._vocab_size = engine.limits.vocab_size
        self._own_engine = own_engine
        self._condition = Condition()
        self._pending: deque[_Request] = deque()
        self._live: dict[str, _Request] = {}
        self._sessions: dict[str, _Session] = {}
        self._active: dict[str, _Request] = {}
        self._prefill_ready: deque[str] = deque()
        self._decode_ready: deque[str] = deque()
        self._reserved = 0
        self._closing = False
        self._failure: BaseException | None = None
        self._close_error: BaseException | None = None
        self._commands = None if engine.parallel is None else engine._distributed
        self._identity_budget = 0
        if self._commands is not None:
            self._commands.prepare_commands(engine.max_batch_size, engine.limits.max_seq_len,
                                            control_store=control_store, max_tokens=token_budget,
                                            admission_error=configuration_error)
            self._identity_budget = self._commands.command_identity_budget
        self._worker = Thread(target=self._run, name="tierweave-inference", daemon=True)
        try:
            self._worker.start()
        except BaseException:
            # Followers already finished setup and are waiting for a command.
            # Match the normal stop/ownership path even if no thread can start.
            if self._commands is not None:
                self._commands.exchange_command("stop", close_engine=own_engine)
            if own_engine:
                engine.close()
            raise

    @property
    def limits(self):
        return self.engine.limits

    @property
    def model_version(self):
        return self.engine.model_version

    @property
    def available(self) -> bool:
        with self._condition:
            return not self._closing and self._failure is None

    def _exchange(self, operation: str, sequence_ids: Sequence[str], tokens: Any = None,
                  rows: GenerationRows | None = None) -> tuple[Sequence[str], Any, GenerationRows | None]:
        """Finish the command vote before entering the engine on any rank."""
        if self._commands is not None:
            if self.engine._drain_error is not None:
                raise RuntimeError("Unconfirmed engine completion; serving resources remain retained") from self.engine._drain_error
            _, sequence_ids, tokens, rows, _ = self._commands.exchange_command(
                operation, sequence_ids, tokens, output_rows=rows)
        return sequence_ids, tokens, rows

    def _new_session(self, identifier: str | None, sequence_id: str) -> _Session:
        cost = 0 if self._commands is None else self._commands.command_identity_cost(sequence_id)
        return _Session(identifier, sequence_id, self.engine.model_version, cost)

    def create_session(self, session_id: str | None = None) -> str:
        """Create an empty retained sequence; KV pages are allocated on execution."""
        identifier = uuid4().hex if session_id is None else session_id
        if type(identifier) is not str or not identifier or identifier.strip() != identifier:
            raise ValueError("session_id must be nonempty trimmed text")
        with self._condition:
            if self._closing or self._failure is not None:
                raise RuntimeError("Inference serving is closed or failed") from self._failure
            if identifier in self._sessions:
                raise ValueError("session_id is already in use")
            if len(self._sessions) >= self.max_sessions:
                raise Full("Inference session capacity is full")
            # Session cache identity is independent of every generation job ID.
            sequence_id = "session:" + uuid4().hex
            while sequence_id in self._live or any(
                    session.sequence_id == sequence_id for session in self._sessions.values()):
                sequence_id = "session:" + uuid4().hex
            self._sessions[identifier] = self._new_session(identifier, sequence_id)
            return identifier

    def release_session(self, session_id: str, *, timeout: float | None = None) -> None:
        """Cancel any job and wait for the worker to safely release its cache.

        A timeout only stops waiting; release remains requested. Unknown or
        already released sessions raise SessionNotFoundError, a KeyError.
        """
        if current_thread() is self._worker:
            raise RuntimeError("release_session must be called outside the serving worker")
        with self._condition:
            session = self._sessions.get(session_id)
            if session is None:
                raise SessionNotFoundError(session_id)
            session.closing = True
            if session.busy is not None:
                self._live[session.busy].cancelled.set()
            self._condition.notify()
        try:
            session.released.result(timeout)
        except SessionNotFoundError as error:
            # A lower layer cannot acknowledge retirement of a serving session.
            raise RuntimeError("Failed to release session storage") from error

    def submit(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
               *, request_id: str | None = None, session_id: str | None = None) -> GenerationHandle:
        """Generate once, or append new tokens to a retained session's history."""
        params = SamplingParams() if sampling_params is None else sampling_params
        if not isinstance(params, SamplingParams):
            raise TypeError("sampling_params must be SamplingParams")
        prompt = tuple(prompt_tokens)
        if any(type(token) is not int or not 0 <= token < self._vocab_size for token in prompt):
            raise ValueError("prompt_tokens must contain vocabulary token IDs")
        if any(token >= self._vocab_size for token in params.stop_token_ids):
            raise ValueError("stop_token_ids must belong to the model vocabulary")
        identifier = uuid4().hex if request_id is None else request_id
        if type(identifier) is not str or not identifier or identifier.strip() != identifier:
            raise ValueError("request_id must be nonempty trimmed text")
        with self._condition:
            if self._closing or self._failure is not None:
                raise RuntimeError("Inference serving is closed or failed") from self._failure
            if identifier in self._live:
                raise ValueError("request_id is already in use")
            if session_id is None:
                if any(session.sequence_id == identifier for session in self._sessions.values()):
                    raise ValueError("request_id conflicts with a retained cache sequence")
                session = self._new_session(None, identifier)
            else:
                session = self._sessions[session_id]
                if session.closing or session.busy is not None:
                    raise RuntimeError("Session is closing or already has a live generation job")
            inputs = (() if session.pending_token is None else (session.pending_token,)) + prompt
            if not inputs:
                raise ValueError("An empty sequence requires nonempty prompt_tokens")
            length = session.length + len(inputs) + params.max_new_tokens - 1
            pages = (length + self._page_size - 1) // self._page_size
            if length > self._max_seq_len or pages > self._capacity_pages:
                raise ValueError("Request's history, prompt and generation budget exceed the engine's cache capacity")
            if len(self._pending) >= self.max_pending:
                raise Full("Inference request queue is full")
            handle = GenerationHandle(identifier, params.max_new_tokens, lambda: self._cancel(identifier, handle))
            request = _Request(identifier, prompt, params, pages, handle, session, inputs)
            # asyncio cancellation also cancels its wrapped concurrent Future.
            handle.future.add_done_callback(lambda future: self._cancel(identifier, handle) if future.cancelled() else None)
            self._live[identifier] = request
            session.busy = identifier
            self._pending.append(request)
            self._condition.notify()
            return handle

    def generate(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                 *, request_id: str | None = None, session_id: str | None = None,
                 timeout: float | None = None) -> GenerationResult:
        return self.submit(prompt_tokens, sampling_params, request_id=request_id, session_id=session_id).result(timeout)

    async def generate_async(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                             *, request_id: str | None = None, session_id: str | None = None) -> GenerationResult:
        return await self.submit(prompt_tokens, sampling_params, request_id=request_id,
                                 session_id=session_id).result_async()

    def _cancel(self, identifier: str, handle: GenerationHandle) -> bool:
        with self._condition:
            request = self._live.get(identifier)
            if (request is None or request.handle is not handle or request.cancelled.is_set()
                    or handle.future.running()):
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
            for session in self._sessions.values():
                session.closing = True
            self._condition.notify()
        self._worker.join()
        if self._close_error is not None:
            raise RuntimeError("Failed to release inference resources") from self._close_error

    def __enter__(self) -> InferenceServing:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _finish(self, request: _Request, reason: str | None = None,
                error: BaseException | None = None) -> None:
        future, session = request.handle.future, request.session
        with self._condition:
            if self._live.get(request.id) is not request:
                return
            if not future.done() and (error is not None or not request.cancelled.is_set()):
                # Claim completion before deciding whether to retain history.
                future.set_running_or_notify_cancel()
            cancelled = request.cancelled.is_set() or future.cancelled()
        active = self._active.pop(request.id, None) is not None
        cleanup_error = None
        try:
            if active and session.id is not None and error is None and not (session.closing or cancelled):
                session.length = self.engine.cached_length(session.sequence_id)
                session.pending_token = request.generated[-1]
                pages = (session.length + self._page_size - 1) // self._page_size
                self._reserved += pages - session.pages
                session.pages = pages
            elif active or session.closing or session.id is None:
                self._release_session(session)
        except BaseException as failure:
            cleanup_error = error = failure
            # If retaining history failed before release, abort still owns
            # the first release attempt for this session.
            with self._condition:
                self._failure = self._close_error = failure
        self._prefill_ready = deque(identifier for identifier in self._prefill_ready if identifier != request.id)
        self._decode_ready = deque(identifier for identifier in self._decode_ready if identifier != request.id)
        with self._condition:
            self._live.pop(request.id, None)
            session.busy = None
        if cleanup_error is None:
            request.handle.retired.set_result(None)
        else:
            request.handle.retired.set_exception(cleanup_error)
        if future.running():
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(GenerationResult(request.id, request.prompt, tuple(request.generated),
                                                   reason or "length", session.model_version))
        elif not future.done():
            future.cancel()
        request.handle._events.put_nowait(_END)
        if cleanup_error is not None:
            raise cleanup_error

    def _release_session(self, session: _Session) -> None:
        if session.created:
            try:
                ids, _, _ = self._exchange("release", (session.sequence_id,))
                self.engine.release(ids[0])
            except BaseException as failure:
                # Stop admission before notifying either an idle session's
                # release caller or the active request's retirement waiter.
                with self._condition:
                    self._failure = self._close_error = failure
                session.released.set_exception(failure)
                raise
            session.created = False
        self._reserved -= session.pages
        session.pages = 0
        with self._condition:
            if session.id is not None and self._sessions.get(session.id) is session:
                del self._sessions[session.id]
        if not session.released.done():
            session.released.set_result(None)

    def _retire_sessions(self) -> None:
        with self._condition:
            idle = tuple(session for session in self._sessions.values() if session.closing and session.busy is None)
        for session in idle:
            self._release_session(session)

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
                # A retained session may block the queue head while another
                # continuation can still fit. Inspect this bounded queue once.
                request = next((item for item in self._pending if item.cancelled.is_set()
                                or item.pages - item.session.pages <= self._capacity_pages - self._reserved), None)
                if request is None and self._active:
                    return
                blocked = request is None
                request = self._pending[0] if blocked else request
                self._pending.remove(request)
            if request.cancelled.is_set():
                self._finish(request)
                continue
            if blocked:
                self._finish(request, error=MemoryError("Retained session caches leave insufficient KV capacity; release a session"))
                continue
            session = request.session
            self._active[request.id] = request
            self._reserved += request.pages - session.pages
            session.pages = request.pages
            if not session.created:
                try:
                    ids, _, _ = self._exchange("create", (session.sequence_id,))
                except CommandRejected as error:
                    # The caller's Store can raise the same exception before
                    # a vote. Native failure always takes precedence.
                    if self._commands.failed:
                        raise
                    self._finish(request, error=error)
                    continue
                self.engine.create(ids[0])
                session.created = True
            if request.sampling.temperature > 0:
                request.generator = torch.Generator(device="cpu")
                if request.sampling.seed is None:
                    request.generator.seed()
                else:
                    request.generator.manual_seed(request.sampling.seed)
            self._prefill_ready.append(request.id)

    @staticmethod
    def _sample(torch: Any, request: _Request, logits: Any) -> int:
        scores = logits.detach().to(device="cpu", dtype=torch.float32)
        low, high = torch.aminmax(scores)
        # Host precision can represent the span of any two finite FP32 scores.
        span = float(high) - float(low)
        if not math.isfinite(span):
            return -1  # Same nonfinite-row marker as greedy selection.
        params = request.sampling
        # Preserve normal rounding and seeded draws. If centering would
        # overflow, a softening temperature can safely scale the logits first.
        if span > FP32_MAX and params.temperature > 1:
            scores = scores / float(params.temperature)
        else:
            scores = (scores - high) / float(params.temperature)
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
            if self.engine.model_version != request.session.model_version:
                raise RuntimeError("Model version changed during a generation request")
        tokens = [request.inputs[request.prefilled:request.prefilled + length] if prefill else
                  (request.generated[-1],) for request in batch]
        inputs = torch.tensor(tokens, dtype=torch.int64, device="cpu")
        greedy, sample = [], []
        for index, request in enumerate(batch):
            if not prefill or request.prefilled + length == len(request.inputs):
                (greedy if request.sampling.temperature == 0 else sample).append(index)
        rows = GenerationRows(tuple(greedy), tuple(sample))
        phase = "prefill" if prefill else "decode"
        try:
            sequence_ids, inputs, rows = self._exchange(
                phase, [request.session.sequence_id for request in batch], inputs, rows)
        except CommandRejected as error:
            if self._commands.failed:
                raise
            # All ranks rejected the batch before execution. Retire only
            # these requests, without replaying already committed appends.
            for request in batch:
                self._finish(request, error=error)
            return
        ids, logits = self.engine.generation_step(sequence_ids, inputs, phase=phase, rows=rows)
        if greedy and (not isinstance(ids, torch.Tensor) or ids.device.type != "cpu"
                       or ids.dtype != torch.int64 or ids.shape != (len(greedy),)):
            raise ValueError("Engine must return one CPU int64 token per greedy row")
        if sample and (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
                       or logits.shape != (len(sample), self._vocab_size)):
            raise ValueError("Engine must return one CPU vocabulary vector per stochastic row")
        greedy_tokens = dict(zip(greedy, ids.tolist(), strict=True)) if greedy else {}
        sample_scores = dict(zip(sample, logits.unbind(), strict=True)) if sample else {}
        for index, request in enumerate(batch):
            if request.cancelled.is_set():
                self._finish(request)
                continue
            if prefill:
                request.prefilled += length
                if request.prefilled < len(request.inputs):
                    self._prefill_ready.append(request.id)
                    continue
            if index in greedy_tokens:
                token = greedy_tokens[index]
            else:
                token = self._sample(torch, request, sample_scores[index])
            if token == -1:
                self._finish(request, error=ValueError("Sampling requires finite model logits"))
                continue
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
        remaining = self._identity_budget
        while self._decode_ready and len(batch) < min(self.max_batch_size, self.token_budget):
            request = self._active.get(self._decode_ready.popleft())
            if request is not None and request.cancelled.is_set():
                self._finish(request)
            elif request is not None:
                if request.session.identity_cost > remaining:
                    self._decode_ready.appendleft(request.id)
                    break
                remaining -= request.session.identity_cost
                batch.append(request)
        if batch:
            self._execute(torch, batch, 1, False)

    def _prefill(self, torch: Any) -> None:
        batch, length = [], 0
        remaining = self._identity_budget
        for _ in range(len(self._prefill_ready)):
            request = self._active.get(self._prefill_ready.popleft())
            if request is None:
                continue
            if request.cancelled.is_set():
                self._finish(request)
                continue
            chunk = min(self.prefill_chunk_size, self.token_budget, len(request.inputs) - request.prefilled)
            if not batch:
                length = chunk
            if (chunk == length and len(batch) < min(self.max_batch_size, self.token_budget // length)
                    and request.session.identity_cost <= remaining):
                remaining -= request.session.identity_cost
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
            for session in self._sessions.values():
                session.closing = True
        for request in requests:
            try:
                self._finish(request, error=error)
            except BaseException as failure:
                self._close_error = failure
        with self._condition:
            self._live.clear()
            sessions = tuple(self._sessions.values())
        for session in sessions:
            # A failed retirement may already have reached the engine.
            # Replaying its release could hide the failure or release twice.
            if session.released.done():
                continue
            try:
                self._release_session(session)
            except BaseException as failure:
                self._close_error = failure
                if not session.released.done():
                    session.released.set_exception(failure)

    def _run(self) -> None:
        try:
            import torch

            while True:
                self._retire_cancelled()
                self._retire_sessions()
                with self._condition:
                    if self._closing:
                        break
                    if (not self._active and not self._pending
                            and not any(session.closing for session in self._sessions.values())):
                        self._condition.wait()
                        continue
                self._admit(torch)
                self._decode(torch)
                self._prefill(torch)
            self._retire_cancelled()
            self._retire_sessions()
        except BaseException as error:
            self._abort(error)
        finally:
            try:
                if self._commands is not None:
                    if self.engine._drain_error is not None:
                        raise RuntimeError("Unconfirmed engine completion; serving resources remain retained") from self.engine._drain_error
                    # Only this worker sends commands. Every follower has
                    # completed the preceding call before observing stop.
                    self._commands.exchange_command("stop", close_engine=self._own_engine)
                if self._own_engine:
                    self.engine.close()
            except BaseException as error:
                self._close_error = error


__all__ = ("InferenceServing",)

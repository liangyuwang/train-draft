"""Generation parameters, results and completion-aware streaming handles."""
from __future__ import annotations

import asyncio
from concurrent.futures import Future
from dataclasses import dataclass
from queue import Empty, Queue
from typing import Any, Iterator

from ..contracts import FP32_MAX, FP32_MIN_NORMAL


class SessionNotFoundError(KeyError):
    """The serving endpoint has no session to release under this name."""


@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_new_tokens: int = 32
    stop_token_ids: tuple[int, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        if (type(self.temperature) not in (int, float)
                or self.temperature != 0 and not FP32_MIN_NORMAL <= self.temperature <= FP32_MAX):
            raise ValueError("temperature must be zero or within the positive normal FP32 range")
        if type(self.top_p) not in (int, float) or not FP32_MIN_NORMAL <= self.top_p <= 1:
            raise ValueError("top_p must be between the smallest positive normal FP32 value and 1")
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
        # Public result cancellation can precede worker cleanup. This separate
        # boundary records actual retirement, including a cleanup failure.
        self.retired: Future[None] = Future()
        self.retired.set_running_or_notify_cancel()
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


__all__ = ("SamplingParams", "TokenEvent", "GenerationResult", "GenerationHandle", "SessionNotFoundError")

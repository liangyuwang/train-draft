"""Bounded request routing across independent inference replicas.

The router borrows serving endpoints exclusively. Endpoints own scheduling,
sampling, KV and any TP worker group; routing neither inspects models nor moves
cache state. Retained sessions remain on their selected replica until release.
"""
from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass
from queue import Full
from threading import Condition, RLock
from time import monotonic
from typing import Any, Sequence
from uuid import uuid4
from weakref import ref

from .generation import GenerationHandle, GenerationResult, SamplingParams, SessionNotFoundError


@dataclass
class _SessionRoute:
    replica: int
    busy: str | None = None
    closing: bool = False
    # Serialize endpoint calls for this session even while the lock is dropped.
    # An accepted generation stays busy after the submit call returns.
    dispatching: bool = False


@dataclass
class _RequestRoute:
    replica: int
    marker: object
    session_id: str | None
    handle: GenerationHandle | None = None


def _identifier(value: str | None, kind: str) -> str:
    identifier = uuid4().hex if value is None else value
    if type(identifier) is not str or not identifier or identifier.strip() != identifier:
        raise ValueError(f"{kind} must be nonempty trimmed text")
    return identifier


class InferenceRouter:
    """Route requests by in-flight load and keep session/cache affinity.

    Replicas expose the serving API and matching ``limits``/``model_version``.
    All their requests and sessions must enter through this router while it is
    alive, so its bounded live counts represent pending plus active work.
    ``available`` excludes closed/failed endpoints. Each new request chooses
    the least-loaded available replica, using retained-session counts and a
    rotating tie-breaker. A full endpoint may decline admission before the next
    candidate is tried; an accepted request or existing session never migrates.

    ``max_requests`` bounds all accepted, not-yet-retired jobs. Request IDs stay
    reserved through actual retirement, including early result cancellation.
    Only active handles and session routes are retained. Completed handles keep
    a weak callback to the router. Close cancels/joins this router's work and
    releases its sessions; ``own_replicas`` also closes its serving endpoints.
    """

    def __init__(self, replicas: Sequence[Any], *, max_requests: int = 256,
                 max_sessions: int = 128, own_replicas: bool = False) -> None:
        if isinstance(replicas, (str, bytes)):
            raise TypeError("replicas must contain serving endpoints")
        self.replicas = tuple(replicas)
        if not self.replicas or len({id(replica) for replica in self.replicas}) != len(self.replicas):
            raise ValueError("replicas must be nonempty and contain distinct serving endpoints")
        for name, value in (("max_requests", max_requests), ("max_sessions", max_sessions)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(own_replicas) is not bool:
            raise TypeError("own_replicas must be a bool")
        self.limits = self.replicas[0].limits
        self.model_version = self.replicas[0].model_version
        for replica in self.replicas:
            if replica.limits != self.limits or replica.model_version != self.model_version:
                raise ValueError("Inference replicas must have matching model limits and version")
            if any(not callable(getattr(replica, name, None)) for name in
                   ("submit", "create_session", "release_session", "close")):
                raise TypeError("Inference replicas must implement the serving API")
            if type(replica.available) is not bool:
                raise TypeError("Inference replica availability must be a bool")
        self.max_requests, self.max_sessions = max_requests, max_sessions
        self._own_replicas = own_replicas
        self._condition = Condition(RLock())
        self._requests: dict[str, _RequestRoute] = {}
        self._sessions: dict[str, _SessionRoute] = {}
        self._loads = [0] * len(self.replicas)
        self._session_counts = [0] * len(self.replicas)
        self._next = 0
        self._admitting = 0
        self._closing = self._closed = False
        self._close_error: BaseException | None = None

    def _check_open(self) -> None:
        if self._closing:
            raise RuntimeError("Inference router is closed")

    def _candidates(self) -> list[int]:
        count = len(self.replicas)
        return sorted((index for index, replica in enumerate(self.replicas) if replica.available),
                      key=lambda index: (self._loads[index], self._session_counts[index],
                                         (index - self._next) % count))

    def _check_replica(self, index: int) -> Any:
        replica = self.replicas[index]
        if replica.limits != self.limits or replica.model_version != self.model_version:
            raise RuntimeError("Inference replica model contract changed; rebuild the router")
        if not replica.available:
            raise RuntimeError("The session's inference replica is unavailable")
        return replica

    def create_session(self, session_id: str | None = None) -> str:
        identifier = _identifier(session_id, "session_id")
        with self._condition:
            self._check_open()
            if identifier in self._sessions:
                raise ValueError("session_id is already in use")
            if len(self._sessions) >= self.max_sessions:
                raise Full("Inference router session capacity is full")
            candidates = self._candidates()
            if not candidates:
                raise RuntimeError("No inference replica is available")
            route = _SessionRoute(candidates[0], dispatching=True)
            self._sessions[identifier] = route
            self._session_counts[route.replica] += 1
            self._admitting += 1
        try:
            for position, index in enumerate(candidates):
                if position:
                    with self._condition:
                        route.replica = index
                        self._session_counts[index] += 1
                replica = self._check_replica(index)
                try:
                    replica.create_session(identifier)
                except Full:
                    with self._condition:
                        self._session_counts[index] -= 1
                        route.replica = -1
                    continue
                with self._condition:
                    self._next = (index + 1) % len(self.replicas)
                return identifier
            raise Full("All inference replica session capacities are full")
        except BaseException:
            with self._condition:
                del self._sessions[identifier]
                if route.replica >= 0:
                    self._session_counts[route.replica] -= 1
            raise
        finally:
            with self._condition:
                route.dispatching = False
                self._admitting -= 1
                self._condition.notify_all()

    def release_session(self, session_id: str, *, timeout: float | None = None) -> None:
        """Close admission and wait for the pending endpoint call before release.

        A timeout leaves this route closed to new turns. Retry release or close
        the router to confirm retirement before reusing the session identifier.
        """
        if type(session_id) is not str:
            raise TypeError("session_id must be text")
        deadline = None if timeout is None else monotonic() + timeout
        with self._condition:
            route = self._sessions.get(session_id)
            if route is None:
                raise SessionNotFoundError(session_id)
            route.closing = True
            # Wait only for handoff. The release RPC itself cancels active jobs.
            if not self._condition.wait_for(lambda: not route.dispatching, timeout):
                raise TimeoutError("Session endpoint call is still in progress")
            if self._sessions.get(session_id) is not route:
                raise SessionNotFoundError(session_id)
            route.dispatching = True
        # Waiting for native completion must not hold the router lock: retiring
        # request callbacks also remove their bounded routing state.
        released = False
        try:
            remaining = None if deadline is None else max(0., deadline - monotonic())
            self.replicas[route.replica].release_session(session_id, timeout=remaining)
            released = True
        except SessionNotFoundError:
            # Cancellation or a failed generation may already have retired the
            # underlying session.
            released = True
        finally:
            with self._condition:
                if released:
                    del self._sessions[session_id]
                    self._session_counts[route.replica] -= 1
                route.dispatching = False
                self._condition.notify_all()

    def submit(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
               *, request_id: str | None = None, session_id: str | None = None) -> GenerationHandle:
        identifier = _identifier(request_id, "request_id")
        if session_id is not None and type(session_id) is not str:
            raise TypeError("session_id must be text")
        params = SamplingParams() if sampling_params is None else sampling_params
        if not isinstance(params, SamplingParams):
            raise TypeError("sampling_params must be SamplingParams")
        prompt = tuple(prompt_tokens)
        with self._condition:
            self._check_open()
            if identifier in self._requests:
                raise ValueError("request_id is already in use")
            if len(self._requests) >= self.max_requests:
                raise Full("Inference router request capacity is full")
            route = None if session_id is None else self._sessions[session_id]
            if route is not None and (route.dispatching or route.closing or route.busy is not None):
                raise RuntimeError("Session is being created, closing or already has a live generation job")
            candidates = self._candidates() if route is None else [route.replica]
            if not candidates:
                raise RuntimeError("No inference replica is available")
            marker = object()
            request = _RequestRoute(candidates[0], marker, session_id)
            self._requests[identifier] = request
            self._loads[request.replica] += 1
            if route is not None:
                route.busy = identifier
                route.dispatching = True
            self._admitting += 1
        try:
            for position, index in enumerate(candidates):
                if position:
                    with self._condition:
                        request.replica = index
                        self._loads[index] += 1
                replica = self._check_replica(index)
                try:
                    handle = replica.submit(prompt, params, request_id=identifier, session_id=session_id)
                except Full:
                    with self._condition:
                        self._loads[index] -= 1
                        request.replica = -1
                    if route is not None:
                        raise
                    continue
                with self._condition:
                    request.handle = handle
                    self._next = (index + 1) % len(self.replicas)
                weak_router = ref(self)

                def retired(_future, identity=identifier, token=marker):
                    owner = weak_router()
                    if owner is not None:
                        error = CancelledError() if _future.cancelled() else _future.exception()
                        owner._retire(identity, token, error)

                handle.retired.add_done_callback(retired)
                return handle
            raise Full("All inference replica request queues are full")
        except BaseException:
            with self._condition:
                if self._requests.get(identifier) is request:
                    del self._requests[identifier]
                    if request.replica >= 0:
                        self._loads[request.replica] -= 1
                if route is not None and route.busy == identifier:
                    route.busy = None
            raise
        finally:
            with self._condition:
                if route is not None:
                    route.dispatching = False
                self._admitting -= 1
                self._condition.notify_all()

    def _retire(self, identifier: str, marker: object, error: BaseException | None) -> None:
        with self._condition:
            request = self._requests.get(identifier)
            if request is None or request.marker is not marker:
                return
            if self._close_error is None:
                self._close_error = error
            del self._requests[identifier]
            self._loads[request.replica] -= 1
            route = self._sessions.get(request.session_id)
            if route is not None and route.busy == identifier:
                route.busy = None
            self._condition.notify_all()

    def generate(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                 *, request_id: str | None = None, session_id: str | None = None,
                 timeout: float | None = None) -> GenerationResult:
        return self.submit(prompt_tokens, sampling_params, request_id=request_id,
                           session_id=session_id).result(timeout)

    async def generate_async(self, prompt_tokens: Sequence[int], sampling_params: SamplingParams | None = None,
                             *, request_id: str | None = None, session_id: str | None = None) -> GenerationResult:
        return await self.submit(prompt_tokens, sampling_params, request_id=request_id,
                                 session_id=session_id).result_async()

    def close(self) -> None:
        with self._condition:
            if self._closing:
                self._condition.wait_for(lambda: self._closed)
                if self._close_error is not None:
                    raise RuntimeError("Failed to release inference router resources") from self._close_error
                return
            self._closing = True
            self._condition.wait_for(lambda: self._admitting == 0)
            handles = tuple(request.handle for request in self._requests.values())
            sessions = tuple(self._sessions)
            first_error = self._close_error
        for handle in handles:
            try:
                handle.cancel()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        for handle in handles:
            try:
                error = handle.retired.exception()
            except CancelledError:
                error = CancelledError()
            except BaseException as failure:
                error = failure
            if first_error is None:
                first_error = error
        for identifier in sessions:
            try:
                self.release_session(identifier)
            except SessionNotFoundError:
                pass  # A concurrent explicit release already retired this route.
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if self._own_replicas:
            for replica in self.replicas:
                try:
                    replica.close()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
        with self._condition:
            if self._close_error is None:
                self._close_error = first_error
            first_error, self._closed = self._close_error, True
            self._condition.notify_all()
        if first_error is not None:
            raise RuntimeError("Failed to release inference router resources") from first_error

    def __enter__(self) -> InferenceRouter:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


__all__ = ("InferenceRouter",)

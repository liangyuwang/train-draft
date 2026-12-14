"""Serving over a caller-established trusted multiprocessing Connection.

Only bounded JSON byte messages cross the connection. The endpoint does not
spawn processes, create process groups, move KV or implement request routing.
The server exclusively owns its service until it closes; the service's own
engine-ownership option still determines whether the engine is closed.
"""
from __future__ import annotations

from concurrent.futures import CancelledError, Future
from dataclasses import asdict
import json
from queue import Full
from threading import BoundedSemaphore, Event, Lock, RLock, Thread, current_thread
from typing import Any
from uuid import uuid4

from ..contracts import ModelLimits
from ..serving.generation import GenerationHandle, GenerationResult, SamplingParams, SessionNotFoundError, TokenEvent, _END


_VERSION = 2
_MAX_MESSAGE_BYTES = 8 << 20
_ERRORS = {kind.__name__: kind for kind in
           (ValueError, TypeError, RuntimeError, MemoryError, KeyError, Full, CancelledError)}


def _encode(message):
    payload = json.dumps(message, ensure_ascii=True, allow_nan=False,
                         separators=(",", ":")).encode("ascii")
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError("Serving message exceeds the 8 MiB connection limit")
    return payload


def _receive(connection):
    message = json.loads(connection.recv_bytes(_MAX_MESSAGE_BYTES))
    if not isinstance(message, dict) or not isinstance(message.get("op"), str):
        raise ValueError("Invalid serving connection message")
    if message["op"] in ("hello", "reply", "done") and type(message.get("available")) is not bool:
        raise RuntimeError("Invalid serving availability report")
    return message


def _error(error):
    return {"type": type(error).__name__, "message": str(error)[:2048]}


def _exception(description):
    if (not isinstance(description, dict) or not isinstance(description.get("type"), str)
            or not isinstance(description.get("message"), str)):
        raise RuntimeError("Invalid serving error report")
    return _ERRORS.get(description["type"], RuntimeError)(description["message"])


class ServingClient:
    """Client endpoint with one reader and bounded outstanding request state.

    Construction receives the server's fixed schema. ``submit`` returns before
    remote admission: a remote admission error is delivered through the handle,
    with no automatic retry. Cancellation of its result future does not complete
    ``retired``; only the server's actual cleanup acknowledgement does that.
    Connection loss fails both outstanding results and retirement acknowledgements.
    A local RPC timeout stops waiting without claiming remote cancellation.
    Release retries share the pending reply. Its session name stays reserved
    until the reply arrives or the connection fails.
    """

    def __init__(self, connection: Any) -> None:
        hello = _receive(connection)
        if hello.get("op") != "hello" or hello.get("version") != _VERSION:
            raise ValueError("Unsupported serving connection handshake")
        self.limits = ModelLimits(*hello["limits"])
        self.model_version = hello["model_version"]
        if type(self.model_version) is not int or self.model_version < 0:
            raise ValueError("Serving connection requires a nonnegative model version")
        for field in ("max_pending", "max_batch_size", "max_sessions"):
            value = hello[field]
            if type(value) is not int or value < 1:
                raise ValueError("Invalid serving connection capacity")
            setattr(self, field, value)
        self._capacity = self.max_pending + self.max_batch_size
        self._connection = connection
        self._lock, self._send_lock = Lock(), RLock()
        self._handles: dict[str, GenerationHandle] = {}
        self._cancelled: set[str] = set()
        self._controls: dict[int, tuple[str | None, Future]] = {}
        self._ordinal = 0
        self._closing = False
        self._failure: BaseException | None = None
        self._available = hello["available"]
        self._closed: Future = Future()
        self._reader = Thread(target=self._read, name="tierweave-serving-client", daemon=True)
        self._reader.start()

    @property
    def available(self) -> bool:
        with self._lock:
            return self._available and not self._closing and self._failure is None

    def _ensure_open(self):
        if self._closing or self._failure is not None or not self._available:
            raise RuntimeError("Serving connection is closed or unavailable") from self._failure

    def _send(self, payload):
        try:
            self._connection.send_bytes(payload)
        except BaseException as error:
            self._fail(error)
            raise

    def submit(self, prompt_tokens, sampling_params=None, *, request_id=None, session_id=None):
        params = SamplingParams() if sampling_params is None else sampling_params
        if not isinstance(params, SamplingParams):
            raise TypeError("sampling_params must be SamplingParams")
        prompt = tuple(prompt_tokens)
        if any(type(token) is not int or not 0 <= token < self.limits.vocab_size for token in prompt):
            raise ValueError("prompt_tokens must contain vocabulary token IDs")
        identifier = uuid4().hex if request_id is None else request_id
        if type(identifier) is not str or not identifier or identifier.strip() != identifier:
            raise ValueError("request_id must be nonempty trimmed text")
        payload = _encode({"op": "submit", "request_id": identifier, "session_id": session_id,
                           "prompt": prompt, "sampling": asdict(params)})
        with self._send_lock:
            with self._lock:
                self._ensure_open()
                if identifier in self._handles:
                    raise ValueError("request_id is already in use")
                if len(self._handles) >= self._capacity:
                    raise Full("Serving connection request capacity is full")
                handle = GenerationHandle(identifier, params.max_new_tokens,
                                          lambda: self._cancel(identifier, handle))
                self._handles[identifier] = handle
            handle.future.add_done_callback(
                lambda future: self._cancel(identifier, handle) if future.cancelled() else None)
            self._send(payload)
        return handle

    def _cancel(self, identifier, handle):
        with self._send_lock:
            with self._lock:
                if (self._closing or self._failure is not None or self._handles.get(identifier) is not handle
                        or identifier in self._cancelled
                        or handle.future.done() and not handle.future.cancelled()):
                    return False
                self._cancelled.add(identifier)
            try:
                self._send(_encode({"op": "cancel", "request_id": identifier}))
            except BaseException:
                return False
        return True

    def _rpc(self, operation, *, session_id, timeout=None):
        if current_thread() is self._reader:
            raise RuntimeError("Call blocking serving methods outside the connection reader thread")
        if type(session_id) is not str and not (operation == "create_session" and session_id is None):
            raise TypeError("session_id must be text")
        with self._send_lock:
            with self._lock:
                self._ensure_open()
                # A timed-out release may still run on a server worker. Sending
                # it twice could let the later worker release a reused name.
                future = next((pending for releasing, pending in self._controls.values()
                               if releasing is not None and releasing == session_id), None)
                if future is not None and operation == "create_session":
                    raise ValueError("session_id is already in use")
                if future is None and len(self._controls) >= self.max_sessions + 1:
                    raise Full("Serving connection session-operation capacity is full")
            if future is None:
                self._ordinal += 1
                key = self._ordinal
                payload = _encode({"op": operation, "call_id": key, "session_id": session_id})
                future = Future()
                with self._lock:
                    self._ensure_open()
                    self._controls[key] = (session_id if operation == "release_session" else None, future)
                self._send(payload)
        return future.result(timeout)

    def create_session(self, session_id=None):
        return self._rpc("create_session", session_id=session_id)

    def release_session(self, session_id, *, timeout=None):
        self._rpc("release_session", session_id=session_id, timeout=timeout)

    def generate(self, prompt_tokens, sampling_params=None, *, request_id=None, session_id=None, timeout=None):
        if current_thread() is self._reader:
            raise RuntimeError("Call blocking serving methods outside the connection reader thread")
        return self.submit(prompt_tokens, sampling_params, request_id=request_id,
                           session_id=session_id).result(timeout)

    async def generate_async(self, prompt_tokens, sampling_params=None, *, request_id=None, session_id=None):
        return await self.submit(prompt_tokens, sampling_params, request_id=request_id,
                                 session_id=session_id).result_async()

    def _fail(self, error):
        with self._lock:
            if self._failure is not None:
                return
            self._failure = error
            handles = tuple(self._handles.values())
            controls = tuple(future for _, future in self._controls.values())
            self._handles, self._controls = {}, {}
            self._cancelled = set()
        for handle in handles:
            if not handle.retired.done():
                handle.retired.set_exception(error)
            if handle.future.set_running_or_notify_cancel():
                handle.future.set_exception(error)
            handle._events.put_nowait(_END)
        for future in (*controls, self._closed):
            if not future.done():
                future.set_exception(error)

    def _reply(self, message):
        # Decode before removing the waiter so a malformed reply still fails it
        # through _fail. Replies may arrive out of order after a service stops.
        with self._lock:
            key = message.get("call_id")
            if (type(key) is not int or key not in self._controls
                    or sum(field in message for field in ("value", "missing", "error")) != 1):
                raise RuntimeError("Invalid serving control reply")
            releasing, future = self._controls[key]
            error = None
            if "missing" in message:
                if releasing is None or message["missing"] is not True:
                    raise RuntimeError("Invalid serving session acknowledgement")
                error = SessionNotFoundError(releasing)
            elif "error" in message:
                error = _exception(message["error"])
            elif releasing is not None and message["value"] is not None:
                raise RuntimeError("Invalid serving release acknowledgement")
            self._available = self._available and message["available"]
            del self._controls[key]
        if error is None:
            future.set_result(message["value"])
        else:
            future.set_exception(error)

    def _done(self, message):
        identifier = message["request_id"]
        retirement = _exception(message["retirement_error"]) if "retirement_error" in message else None
        failure = _exception(message["error"]) if "error" in message else None
        if not message.get("cancelled") and failure is None:
            result = message["result"]
            value = GenerationResult(identifier, tuple(result["prompt_tokens"]), tuple(result["token_ids"]),
                                     result["finish_reason"], result["model_version"])
        with self._lock:
            handle = self._handles.pop(identifier)
            self._cancelled.discard(identifier)
            self._available = self._available and message["available"] and retirement is None
        # Publish retirement before the public result, matching the local
        # service. Session continuation and ID reuse may begin at result().
        if retirement is None:
            handle.retired.set_result(None)
        else:
            handle.retired.set_exception(retirement)
        if message.get("cancelled"):
            handle.future.cancel()
        elif handle.future.set_running_or_notify_cancel():
            if failure is not None:
                handle.future.set_exception(failure)
            else:
                handle.future.set_result(value)
        handle._events.put_nowait(_END)

    def _read(self):
        try:
            while True:
                message = _receive(self._connection)
                operation = message["op"]
                if operation == "closed":
                    with self._lock:
                        if self._handles or self._controls or not self._closing:
                            raise RuntimeError("Serving connection closed before outstanding operations retired")
                    if message.get("error") is None:
                        self._closed.set_result(None)
                    else:
                        self._closed.set_exception(_exception(message["error"]))
                    return
                if operation == "reply":
                    self._reply(message)
                elif operation == "token":
                    identifier = message["request_id"]
                    with self._lock:
                        handle = self._handles[identifier]
                    handle._events.put_nowait(TokenEvent(identifier, message["token_id"], message["index"],
                                                         message.get("logprob")))
                elif operation == "done":
                    self._done(message)
                else:
                    raise ValueError("Unknown serving connection response")
        except BaseException as error:
            self._fail(error)
        finally:
            self._connection.close()

    def close(self):
        if current_thread() is self._reader:
            raise RuntimeError("Close the serving client outside its reader thread")
        with self._send_lock:
            with self._lock:
                send = not self._closing and self._failure is None
                self._closing = True
            if send:
                self._send(_encode({"op": "close"}))
        try:
            self._closed.result()
        finally:
            self._reader.join()
            self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def serve_connection(service: Any, connection: Any) -> None:
    """Run one trusted endpoint, closing its exclusively borrowed service on exit.

    Every generation has one bounded forwarding thread; session-release waits
    use a separate bounded set so cancellation and shutdown keep progressing.
    The service and endpoint must not be used by another admission owner.
    """
    send_lock, state_lock = Lock(), Lock()
    failed = Event()
    handles, threads = {}, set()
    requests = BoundedSemaphore(service.max_pending + service.max_batch_size)
    controls = BoundedSemaphore(service.max_sessions + 1)

    def send(message):
        try:
            if message["op"] == "reply":
                message["available"] = service.available
            payload = _encode(message)
            with send_lock:
                connection.send_bytes(payload)
        except BaseException:
            failed.set()
            raise

    def run_thread(action, capacity):
        def run():
            try:
                action()
            except BaseException:
                failed.set()
            finally:
                capacity.release()
                with state_lock:
                    threads.discard(current_thread())
        thread = Thread(target=run, name="tierweave-serving-forward", daemon=True)
        with state_lock:
            threads.add(thread)
        try:
            thread.start()
        except BaseException:
            capacity.release()
            with state_lock:
                threads.discard(thread)
            raise

    def finish_rejected(identifier, error):
        send({"op": "done", "request_id": identifier, "error": _error(error), "available": service.available})

    def forward(identifier, handle):
        response = {"op": "done", "request_id": identifier}
        try:
            for token in handle:
                send({"op": "token", **asdict(token)})
            response["result"] = asdict(handle.result())
        except CancelledError:
            response["cancelled"] = True
        except BaseException as error:
            response["error"] = _error(error)
        try:
            handle.retired.result()
        except BaseException as error:
            response["retirement_error"] = _error(error)
        response["available"] = service.available and "retirement_error" not in response
        with state_lock:
            handles.pop(identifier, None)
        send(response)

    def release(message):
        response = {"op": "reply", "call_id": message["call_id"]}
        try:
            service.release_session(message["session_id"])
        except SessionNotFoundError:
            response["missing"] = True
        except BaseException as error:
            response["error"] = _error(error)
        else:
            response["value"] = None
        send(response)

    closing = False
    try:
        send({"op": "hello", "version": _VERSION,
              "limits": (service.limits.vocab_size, service.limits.max_seq_len),
              "model_version": service.model_version, "max_pending": service.max_pending,
              "max_batch_size": service.max_batch_size, "max_sessions": service.max_sessions,
              "available": service.available})
        while not failed.is_set():
            if not connection.poll(0.1):
                continue
            message = _receive(connection)
            operation = message["op"]
            if operation == "close":
                closing = True
                break
            if operation == "submit":
                identifier = message["request_id"]
                if not requests.acquire(blocking=False):
                    finish_rejected(identifier, Full("Serving endpoint request capacity is full"))
                    continue
                try:
                    with state_lock:
                        if identifier in handles:
                            raise ValueError("request_id is already in use")
                    handle = service.submit(message["prompt"], SamplingParams(**message["sampling"]),
                                            request_id=identifier, session_id=message["session_id"])
                    with state_lock:
                        handles[identifier] = handle
                except BaseException as error:
                    requests.release()
                    finish_rejected(identifier, error)
                    continue
                run_thread(lambda identifier=identifier, handle=handle: forward(identifier, handle), requests)
            elif operation == "cancel":
                with state_lock:
                    handle = handles.get(message["request_id"])
                if handle is not None:
                    handle.cancel()
            elif operation == "create_session":
                response = {"op": "reply", "call_id": message["call_id"]}
                try:
                    response["value"] = service.create_session(message["session_id"])
                except BaseException as error:
                    response["error"] = _error(error)
                send(response)
            elif operation == "release_session":
                if controls.acquire(blocking=False):
                    run_thread(lambda message=message: release(message), controls)
                else:
                    send({"op": "reply", "call_id": message["call_id"],
                          "error": _error(Full("Serving endpoint session-operation capacity is full"))})
            else:
                raise ValueError("Unknown serving connection command")
    except (EOFError, BrokenPipeError, ConnectionError):
        pass
    finally:
        error = None
        try:
            service.close()
        except BaseException as cause:
            error = cause
        with state_lock:
            pending = tuple(threads)
        for thread in pending:
            thread.join()
        try:
            if closing and not failed.is_set():
                send({"op": "closed", "error": None if error is None else _error(error)})
        finally:
            connection.close()
        if error is not None:
            raise error


__all__ = ("ServingClient", "serve_connection")

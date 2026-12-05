"""Cached execution policy over an explicit model adapter and shared runtime.

The engine owns append transactions, weight readers and completion. It does not
inspect model families, component registries, module trees or native devices.
"""
from __future__ import annotations

from contextlib import contextmanager
from threading import Lock
from typing import Any, Mapping, Sequence

from ..core.graph import Lane, Task, TaskGraph
from ..runtime.backends.device import prepare_device_operations
from ..runtime.backends.torch import TorchBackend
from ..runtime.executor import Executor
from ..runtime.weights import WeightStore
from .cache import PagedKVCache
from .contracts import InferenceAdapter
from .weights import load_weights


class InferenceEngine:
    """Serial cached execution; use InferenceServing for concurrent clients.

    The adapter defines model limits, state requirements and weight injection.
    A supplied WeightStore is borrowed at one fixed version, with resident or
    already-retained compute weights. Alternatively, canonical ``weight_values``
    initialize an engine-owned store at version zero. Without either, parameters
    are copied from the model template. No model discovery occurs in the engine.
    """

    def __init__(self, adapter: InferenceAdapter, *, device: Any = "cpu",
                 num_pages: int = 256, page_size: int = 16, max_batch_size: int = 16,
                 weights: WeightStore | None = None, weight_values: Mapping[str, Any] | None = None,
                 model_version: int = 0) -> None:
        if weights is not None and weight_values is not None:
            raise ValueError("weights and weight_values are mutually exclusive")
        if weight_values is not None and not isinstance(weight_values, Mapping):
            raise TypeError("weight_values must be a canonical parameter mapping")
        if type(max_batch_size) is not int or max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if type(model_version) is not int or model_version < 0:
            raise ValueError("model_version must be a nonnegative integer")
        if weights is None and model_version != 0:
            raise ValueError("A newly initialized WeightStore starts at model_version=0")
        operations = prepare_device_operations(device)
        if weights is not None and weights.device != operations.device:
            raise ValueError("WeightStore and inference execution devices must match")
        self.adapter, self.limits = adapter, adapter.limits
        # Device interpretation is prepared once by the runtime backend.
        self.device = operations.device
        self._owns_weights = weights is None
        self.weights = weights
        self._keys = adapter.parameter_keys
        self._model_version = model_version
        self.max_batch_size = max_batch_size
        self._operations = operations
        self._lock = Lock()
        self._closed = False
        self._failed = False
        self._drain_error: BaseException | None = None
        self._quarantined: Any = None
        self.backend = TorchBackend(self.device)
        self.executor = Executor(self.backend, trace=False)
        self.cache: PagedKVCache | None = None
        prepared = False
        try:
            adapter.prepare(operations)
            prepared = True
            if self._owns_weights:
                values = (weight_values if weight_values is not None else
                          {name: value.detach().cpu() for name, value in adapter.parameters.items()})
                self.weights = load_weights(adapter, values, device=self.device)
            self._validate_weights()
            probe = self.weights.acquire_weights(self._keys, model_version)
            self.weights.release_weights(probe)
            self.cache = PagedKVCache(adapter.cache_specs, num_pages=num_pages, page_size=page_size,
                                     max_seq_len=self.limits.max_seq_len, dtype=adapter.cache_dtype,
                                     device=self.device, model_version=model_version,
                                     backends=adapter.cache_backends)
            record = operations.record_external_event
            self._ready = record() if record is not None else None
            self._graph = TaskGraph()
            self._graph.add(Task("compute", Lane.COMPUTE, self._compute))
            self._graph.add(Task("logits", Lane.D2H, self._download, dependencies=("compute",)))
        except BaseException:
            self.backend.close()
            if self.cache is not None:
                self.cache.close()
            if prepared:
                adapter.close()
            if self._owns_weights and self.weights is not None:
                self.weights.entries.clear()
            raise

    def _validate_weights(self) -> None:
        for name, key in self.adapter.parameter_names.items():
            entry = self.weights.entries.get(key)
            dtype_name = str(self.adapter.parameter_dtypes[name]).removeprefix("torch.")
            if (entry is None or tuple(entry.backing.shape) != tuple(self.adapter.parameters[name].shape)
                    or entry.spec.dtype != dtype_name
                    or entry.backing.dtype != self.adapter.parameter_dtypes[name]):
                raise ValueError(f"Incompatible compute weight for {name!r}")

    @property
    def model_version(self) -> int:
        return self._model_version

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("InferenceEngine is already in use; use InferenceServing for concurrency")
        try:
            if self._closed or self._failed:
                raise RuntimeError("InferenceEngine is closed or failed")
            yield
        finally:
            self._lock.release()

    def create(self, sequence_id: str) -> None:
        with self._exclusive():
            self.cache.create(sequence_id)

    def release(self, sequence_id: str) -> None:
        with self._lock:
            if self._drain_error is not None:
                raise RuntimeError("Runtime drain was not confirmed; inference resources remain retained") from self._drain_error
            if not self._closed:
                self.cache.release(sequence_id)

    def cached_length(self, sequence_id: str) -> int:
        with self._exclusive():
            return self.cache.length(sequence_id)

    def prefill(self, sequence_ids: Sequence[str], tokens: Any) -> Any:
        return self._run(sequence_ids, tokens, "prefill")

    def decode(self, sequence_ids: Sequence[str], tokens: Any) -> Any:
        return self._run(sequence_ids, tokens, "decode")

    def _run(self, sequence_ids: Sequence[str], tokens: Any, phase: str) -> Any:
        import torch

        with self._exclusive():
            self.adapter.check()
            if isinstance(sequence_ids, (str, bytes)):
                raise TypeError("sequence_ids must be a sequence of identities")
            ids = tuple(sequence_ids)
            if (not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu"
                    or tokens.dtype != torch.long or tokens.ndim != 2
                    or tokens.shape[0] != len(ids) or not 0 < len(ids) <= self.max_batch_size
                    or tokens.shape[1] < 1):
                raise ValueError("tokens must be a nonempty CPU int64 [batch, query] tensor within max_batch_size")
            if phase == "decode" and tokens.shape[1] != 1:
                raise ValueError("decode requires exactly one token per sequence")
            if tokens.min().item() < 0 or tokens.max().item() >= self.limits.vocab_size:
                raise ValueError("Token identity is outside the model vocabulary")
            staged = self._operations.stage_input(tokens.clone())
            reservation = self.cache.reserve(ids, tokens.shape[1])
            lease = None
            try:
                lease = self.weights.acquire_weights(self._keys, self.model_version)
                graph = self._graph.bind((staged, reservation, lease, phase))
                try:
                    result = self.executor.run(graph, outputs=("logits",))
                except BaseException:
                    self._failed = True
                    try:
                        self.backend.close()
                    except BaseException as error:
                        self._drain_error = error
                        self._quarantined = (reservation, lease)
                    raise
                reservation.commit()
                return result.outputs["logits"]
            except BaseException:
                if self._quarantined is None:
                    reservation.rollback()
                raise
            finally:
                if lease is not None and self._quarantined is None:
                    self.weights.release_weights(lease)

    def _compute(self, context: Any) -> Any:
        tokens, reservation, lease, phase = context.bindings
        if self._ready is not None:
            self._operations.wait_external_event(self._ready, context)
        context.retain(tokens, reservation, lease, self.adapter)
        # The adapter owns the tensor library's inference context and model call.
        views = reservation.views(phase)
        return self.adapter.forward(self._operations.copy_input(tokens), lease,
                                    positions=reservation.positions, cache=views)

    def _download(self, context: Any) -> Any:
        return self._operations.copy_to_host(context.get("compute"), context)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._drain_error is not None:
                raise RuntimeError("Runtime drain was not confirmed; inference resources remain retained") from self._drain_error
            try:
                self.backend.close()
            except BaseException as error:
                self._drain_error = error
                raise
            self.cache.close()
            self.adapter.close()
            if self._owns_weights:
                self.weights.entries.clear()
            self._closed = True

    def __enter__(self) -> InferenceEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = ("InferenceEngine",)

"""Cached execution policy over an explicit model adapter and shared runtime.

The engine owns append transactions, weight readers and completion. It does not
inspect model families, component registries, module trees or native devices.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from os import PathLike
from threading import Lock
from typing import Any, Mapping, Sequence

from ...resharding.layout import Layout
from ...runtime.backends.device import IncompleteNativeCompletion, prepare_device_operations
from ...runtime.backends.torch import TorchBackend
from ...runtime.executor import Executor
from ...runtime.weights import Residency, WeightStore
from ..state.cache import PagedKVCache
from ..backends.generation import generation_output
from ..contracts import GenerationRows, InferenceAdapter
from ..weights import load_weights
from ..weight_source import WeightReader
from .graph import build_execution_graph
from .resources import plan_inference


_FULL_LOGITS = object()
_DECODE_POLL_SECONDS = 0.00002


class InferenceEngine:
    """Serial cached execution for a local model or a collective model replica.

    Single-rank clients may share an InferenceServing instance. With a parallel
    adapter, every group rank supplies identical calls in the same order.

    The adapter defines model limits, state requirements and weight injection.
    A supplied WeightStore is borrowed at one fixed version, with resident or
    already-retained compute weights. Alternatively, canonical ``weight_values``
    initialize an engine-owned store at version zero. Without either, parameters
    are copied from the model template. No model discovery occurs in the engine.
    """

    def __init__(self, adapter: InferenceAdapter, *, device: Any = "cpu",
                 num_pages: int = 256, page_size: int = 16, max_batch_size: int = 16,
                 max_batch_tokens: int | None = None, memory_budget_bytes: int | None = None,
                 reserve_bytes: int = 0,
                 weights: WeightStore | None = None,
                 weight_values: WeightReader | Mapping[str, Any] | str | PathLike[str] | None = None,
                 target_layout: Layout | None = None, target_participant: int | None = None,
                 model_version: int = 0) -> None:
        operations = prepare_device_operations(device)
        self.adapter, self.limits = adapter, adapter.limits
        self.parallel = adapter.parallel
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
        self._distributed = None
        self._pipeline = None
        implementations = ()
        if self.parallel is not None:
            from ..backends.distributed import DistributedInferenceBackend, native_distributed_fused_implementations

            self._distributed = DistributedInferenceBackend(
                self.parallel.group, self.parallel.process_group, operations)
            implementations = native_distributed_fused_implementations()
        self.backend: TorchBackend | None = None
        self.cache: PagedKVCache | None = None
        prepared = False
        try:
            error, descriptor = None, ()
            try:
                if weights is not None and weight_values is not None:
                    raise ValueError("weights and weight_values are mutually exclusive")
                if weight_values is not None and not isinstance(weight_values, (Mapping, str, PathLike, WeightReader)):
                    raise TypeError("weight_values must be a canonical parameter mapping, file or weight rectangle reader")
                if weight_values is None and (target_layout is not None or target_participant is not None):
                    raise ValueError("Explicit target layout options require weight_values")
                if type(max_batch_size) is not int or max_batch_size < 1:
                    raise ValueError("max_batch_size must be a positive integer")
                if type(model_version) is not int or model_version < 0:
                    raise ValueError("model_version must be a nonnegative integer")
                if weights is None and model_version != 0:
                    raise ValueError("A newly initialized WeightStore starts at model_version=0")
                if weights is not None and weights.device != operations.device:
                    raise ValueError("WeightStore and inference execution devices must match")
                if self.parallel is not None and self.parallel.rank != self._distributed.rank:
                    raise ValueError("Declared execution rank differs from the native process group")
                bind_residency = getattr(adapter, "bind_weight_residency", None)
                if bind_residency is not None:
                    # Engine-owned weights are resident. Retained external slots
                    # can return to their pool between invocation leases.
                    all_resident = weights is None or all(
                        key in weights.entries and weights.entries[key].spec.residency is Residency.RESIDENT
                        for key in self._keys)
                    bind_residency(all_resident=all_resident)
                resolve = getattr(adapter, "resolve_execution", None)
                selection = (() if resolve is None else resolve(operations, num_pages=num_pages,
                    page_size=page_size, max_batch_size=max_batch_size))
                self._plan = plan_inference(adapter, device_type=self.device.type,
                    num_pages=num_pages, page_size=page_size, max_batch_size=max_batch_size,
                    max_batch_tokens=max_batch_tokens, memory_budget_bytes=memory_budget_bytes,
                    reserve_bytes=reserve_bytes)
                self.plan.require_budget()
                descriptor = (self.device.type, num_pages, page_size, max_batch_size,
                              self.max_batch_tokens, model_version,
                              self.limits.vocab_size, self.limits.max_seq_len,
                              str(adapter.output_dtype), str(adapter.cache_dtype), selection)
            except BaseException as cause:
                error = cause
            # Only the small control binding exists at this point. All ranks
            # reject an infeasible local plan before allocating model/KV state.
            self._agree("resource configuration", descriptor, error=error)
            error, descriptor = None, ()
            try:
                self.backend = TorchBackend(self.device, fused_implementations=implementations)
                self.executor = Executor(self.backend, trace=False)
                if self.parallel is not None and self.parallel.pipeline is not None:
                    from ..backends.pipeline import PipelineTransport

                    self._pipeline = PipelineTransport(self.parallel.group, self.parallel.process_group, self.device)
                adapter.prepare(operations)
                prepared = True
                if self._owns_weights:
                    values = (weight_values if weight_values is not None else
                              {name: value.detach().cpu() for name, value in adapter.parameters.items()})
                    self.weights = load_weights(adapter, values, device=self.device,
                                                target_layout=target_layout, target_participant=target_participant)
                self._validate_weights()
                probe = self.weights.acquire_weights(self._keys, model_version)
                prepare_weights = getattr(adapter, "prepare_weights", None)
                prepare_decode = getattr(adapter, "prepare_decode", None)
                try:
                    if prepare_weights is not None:
                        prepare_weights(probe)
                    self.cache = PagedKVCache(adapter.cache_specs, num_pages=self.plan.num_pages,
                                             page_size=self.plan.page_size,
                                             max_seq_len=self.limits.max_seq_len, dtype=adapter.cache_dtype,
                                             device=self.device, model_version=model_version,
                                             backends=adapter.cache_backends)
                    # The adapter can now borrow actual weights and an empty cache.
                    if prepare_decode is not None:
                        prepare_decode(probe, self.cache)
                except IncompleteNativeCompletion as cause:
                    self._drain_error = cause
                    cause.retain((self, probe))
                    raise
                finally:
                    complete = operations.complete_external_event
                    if (prepare_weights is not None or prepare_decode is not None) and complete is not None:
                        try:
                            complete(None, resources=(self, probe))
                        except BaseException as cause:
                            self._drain_error = cause
                            raise
                    if self._drain_error is None:
                        self.weights.release_weights(probe)
                self._wait_decode = getattr(adapter, "wait_decode", None)
                self._prepared_decode_batches = (frozenset(getattr(adapter, "prepared_decode_batches", ()))
                                                 if self.parallel is None else frozenset())
                record = operations.record_external_event
                self._ready = record() if record is not None else None
                if self._pipeline is None:
                    self._graph = build_execution_graph(self._compute, self._download, self.parallel)
                else:
                    from .pipeline import build_pipeline_graph, _compute_stage, _transfer

                    self._graph = build_pipeline_graph(self.parallel, self._prepare_compute,
                        partial(_compute_stage, self), partial(_transfer, self), self._download)
                if self.parallel is not None:
                    from ...compiler import describe_rank_graph

                    schema = (tuple((spec.key, spec.num_heads, spec.head_dim, spec.schema) for spec in adapter.cache_specs),
                              tuple((name, adapter.parameter_names[name], tuple(value.shape), str(adapter.parameter_dtypes[name]))
                                    for name, value in adapter.parameters.items()))
                    if self.parallel.schema is not None:
                        schema = self.parallel.schema
                    descriptor = (repr(describe_rank_graph(self._graph)),
                        (self.parallel.group.name, self.parallel.group.kind, self.parallel.group.ranks), self.device.type,
                        num_pages, page_size, max_batch_size, self.max_batch_tokens, model_version,
                        self.limits.vocab_size, self.limits.max_seq_len,
                        str(adapter.output_dtype), str(adapter.cache_dtype), schema)
            except BaseException as cause:
                error = cause
            self._agree("configuration", descriptor, error=error)
        except BaseException:
            if self._drain_error is not None:
                # A failed control transport has unconfirmed work. Keep its
                # owner and propagate the original exception without retiring
                # resources or replacing it with a cleanup error.
                raise
            if self.backend is not None:
                self.backend.close()
            if prepared:
                adapter.close()
            if self.cache is not None:
                self.cache.close()
            if self._owns_weights and self.weights is not None:
                self.weights.entries.clear()
            if self._distributed is not None:
                self._distributed.close()
            if self._pipeline is not None:
                self._pipeline.close()
            raise

    def _agree(self, stage: str, descriptor: Any = (), *, tokens: Any = None,
               error: BaseException | None = None) -> None:
        if self._distributed is None:
            if error is not None:
                raise error
            return
        try:
            self._distributed.agree(stage, descriptor, tokens=tokens, error=error)
        except BaseException as cause:
            if self._distributed.failed:
                self._failed = True
                self._drain_error = cause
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
    def plan(self):
        return self._plan

    @property
    def max_batch_tokens(self) -> int:
        return self._plan.max_batch_tokens

    @property
    def model_version(self) -> int:
        return self._model_version

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("InferenceEngine is already in use; serialize engine calls")
        try:
            if self._closed or self._failed:
                raise RuntimeError("InferenceEngine is closed or failed")
            yield
        finally:
            self._lock.release()

    def create(self, sequence_id: str) -> None:
        with self._exclusive():
            created, error = False, None
            try:
                self.cache.create(sequence_id)
                created = True
            except BaseException as cause:
                error = cause
            try:
                self._agree("create", (sequence_id, self.model_version), error=error)
            except BaseException:
                if created:
                    self.cache.release(sequence_id)
                raise

    def release(self, sequence_id: str) -> None:
        with self._lock:
            if self._drain_error is not None:
                raise RuntimeError("Runtime drain was not confirmed; inference resources remain retained") from self._drain_error
            if not self._closed:
                error, length = None, None
                try:
                    length = self.cache.length(sequence_id)
                except BaseException as cause:
                    error = cause
                self._agree("release", (sequence_id, length, self.model_version), error=error)
                self.cache.release(sequence_id)

    def cached_length(self, sequence_id: str) -> int:
        with self._exclusive():
            return self.cache.length(sequence_id)

    def prefill(self, sequence_ids: Sequence[str], tokens: Any) -> Any:
        return self._run(sequence_ids, tokens, "prefill")

    def decode(self, sequence_ids: Sequence[str], tokens: Any) -> Any:
        return self._run(sequence_ids, tokens, "decode")

    def generation_step(self, sequence_ids: Sequence[str], tokens: Any, *,
                        phase: str, rows: GenerationRows) -> tuple[Any, Any]:
        """Append tokens and return compact CPU outputs to the local replica leader.

        The pair contains greedy IDs and last-position scores in the designated
        row orders. Empty parts and follower outputs are None. A negative ID
        identifies a nonfinite greedy row.
        """
        return self._run(sequence_ids, tokens, phase, rows)

    def _run(self, sequence_ids: Sequence[str], tokens: Any, phase: str, output: Any = _FULL_LOGITS) -> Any:
        import torch

        with self._exclusive():
            reservation = lease = None
            try:
                error, descriptor = None, ()
                try:
                    if self.adapter.parallel is not self.parallel:
                        raise RuntimeError("Parallel execution binding changed; rebuild the inference engine")
                    self.adapter.check()
                    if isinstance(sequence_ids, (str, bytes)):
                        raise TypeError("sequence_ids must be a sequence of identities")
                    ids = tuple(sequence_ids)
                    rows = None if output is _FULL_LOGITS else output
                    if output is not _FULL_LOGITS:
                        if not isinstance(rows, GenerationRows):
                            raise TypeError("Compact generation requires a GenerationRows selection")
                        rows.validate(len(ids))
                    if phase not in ("prefill", "decode"):
                        raise ValueError("Cached inference phase must be prefill or decode")
                    if (not isinstance(tokens, torch.Tensor) or tokens.device.type != "cpu"
                            or tokens.dtype != torch.long or tokens.ndim != 2
                            or tokens.shape[0] != len(ids) or not 0 < len(ids) <= self.max_batch_size
                            or tokens.shape[1] < 1):
                        raise ValueError("tokens must be a nonempty CPU int64 [batch, query] tensor within max_batch_size")
                    if phase == "decode" and tokens.shape[1] != 1:
                        raise ValueError("decode requires exactly one token per sequence")
                    if tokens.shape[0] * tokens.shape[1] > self.max_batch_tokens:
                        raise ValueError("Batch tokens exceed the prepared max_batch_tokens capacity")
                    if tokens.min().item() < 0 or tokens.max().item() >= self.limits.vocab_size:
                        raise ValueError("Token identity is outside the model vocabulary")
                    # A one-token slice can be contiguous yet retain its source
                    # row stride. Stage it in the prepared decode input layout.
                    layout = (torch.contiguous_format if phase == "decode" and self._wait_decode is not None
                              else torch.preserve_format)
                    staged = self._operations.stage_input(tokens.clone(memory_format=layout))
                    lengths = tuple(self.cache.length(identifier) for identifier in ids)
                    reservation = self.cache.reserve(ids, tokens.shape[1])
                    lease = self.weights.acquire_weights(self._keys, self.model_version)
                    descriptor = (phase, ids, lengths, self.model_version, rows)
                except BaseException as cause:
                    error = cause
                # Compare the actual private input copy; caller tensors may be
                # changed after staging without changing this invocation.
                self._agree("admission", descriptor, tokens=None if error else staged, error=error)
                graph = self._graph.bind((staged, reservation, lease, phase, rows))
                error = None
                try:
                    # Replay admission can still miss inside forward. This hint applies
                    # to one local decode transaction whose exact batch was prepared.
                    poll_cap = (_DECODE_POLL_SECONDS if phase == "decode" and len(ids) in self._prepared_decode_batches
                                else None)
                    result = self.executor.run(graph, outputs=("logits",), max_poll_seconds=poll_cap)
                except BaseException as cause:
                    error = cause
                    self._failed = True
                    try:
                        self.backend.close()
                    except BaseException as drain_error:
                        self._drain_error = drain_error
                        self._quarantined = (reservation, lease)
                        # The model group may still have outstanding work. Do
                        # not launch another collective without confirmed drain.
                        raise error
                try:
                    self._agree("completion", error=error)
                except BaseException:
                    self._failed = True
                    raise
                reservation.commit()
                return result.outputs["logits"]
            except BaseException:
                if self._drain_error is not None:
                    self._quarantined = (reservation, lease)
                if reservation is not None and self._quarantined is None:
                    reservation.rollback()
                raise
            finally:
                if lease is not None and self._quarantined is None:
                    self.weights.release_weights(lease)

    def _prepare_compute(self, context: Any) -> Any:
        tokens, reservation, lease, phase, _ = context.bindings
        context.retain(tokens, reservation, lease, self.adapter)
        error = None
        try:
            if self._ready is not None:
                self._operations.wait_external_event(self._ready, context)
            if self._distributed is not None:
                self._distributed.validate_context(context, signature=self.parallel.signature)
            if self._wait_decode is not None:
                self._wait_decode()
            views = reservation.views(phase)
            inputs = self._operations.copy_input(tokens)
        except BaseException as cause:
            error = cause
        # Device metadata is prepared on the execution lane. All peers must
        # finish this local preparation before entering model collectives.
        self._agree("prepared", error=error)
        return inputs, views

    def _compute(self, context: Any) -> Any:
        inputs, views = self._prepare_compute(context)
        _, reservation, lease, _, rows = context.bindings
        logits = self.adapter.forward(inputs, lease, positions=reservation.positions, cache=views)
        if rows is None:
            return logits
        if self.parallel is not None and self.parallel.rank != 0:
            return None, None
        return generation_output(logits, rows, (*inputs.shape, self.limits.vocab_size))

    def _download(self, context: Any) -> Any:
        source = "compute" if self._pipeline is None else "pipeline.logits"
        value = context.get(source)
        if context.bindings[-1] is None:
            return self._operations.copy_to_host(value, context)
        return tuple(None if part is None else self._operations.copy_to_host(part, context)
                     for part in value)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            if self._drain_error is not None:
                raise RuntimeError("Runtime drain was not confirmed; inference resources remain retained") from self._drain_error
            if not self._failed:
                self._agree("close", (self.model_version,))
            try:
                self.backend.close()
            except BaseException as error:
                self._failed = True
                self._drain_error = error
                raise
            # Retire any model calculation borrowing KV storage before releasing pages.
            try:
                self.adapter.close()
            except BaseException:
                # Execution has stopped. Only retirement can be retried.
                self._failed = True
                raise
            self._wait_decode = None
            self.cache.close()
            if self._distributed is not None:
                self._distributed.close()
            if self._pipeline is not None:
                self._pipeline.close()
            if self._owns_weights:
                self.weights.entries.clear()
            self._closed = True

    def __enter__(self) -> InferenceEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


__all__ = ("InferenceEngine",)

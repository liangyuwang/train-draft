"""Prepared CUDA replay of an explicitly admitted, atomic calculation.

The caller supplies read-only tensor operands and owns mathematical admission,
state policy and specialization selection. Preparation uses private scratch;
replay returns owned values, not an autograd graph or borrowed static outputs.
This is not an Executor, a task merger, or a detector of Python side effects.
"""
from __future__ import annotations

import threading
from typing import Any, Callable


_capture_lock = threading.Lock()
_quarantine_lock = threading.Lock()
# A failed native drain is not evidence that allocations may be freed. An owner
# may be abandoning construction, so keep failed drains until close succeeds.
_quarantined_graphs: list[Any] = []


def _context(torch: Any) -> tuple[Any, ...]:
    return (
        torch.is_grad_enabled(), torch.is_inference_mode_enabled(),
        torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"),
        torch.is_autocast_cache_enabled(), torch.get_default_dtype(), torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", None),
        torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled(),
        torch.backends.cuda.math_sdp_enabled(), torch.backends.cuda.cudnn_sdp_enabled(),
        torch.backends.cudnn.enabled, torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic, torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )


def _spec(tensor: Any, torch: Any) -> tuple[Any, ...]:
    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise TypeError("CUDA graph operands must be strided Tensors")
    if tensor.device.type != "cuda" or tensor.is_conj() or tensor.is_neg():
        raise ValueError("CUDA graph operands require ordinary CUDA tensor views")
    expected = 1
    if tensor.numel():
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if size > 1:
                if stride != expected:
                    raise ValueError("CUDA graph operands must be non-overlapping and dense")
                expected *= size
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device,
            tensor.requires_grad)


def _inputs(args: tuple[Any, ...], torch: Any) -> tuple[tuple[Any, ...], ...]:
    if type(args) is not tuple or not args:
        raise TypeError("CUDA graph operands must be a nonempty tuple of Tensors")
    specs = tuple(_spec(value, torch) for value in args)
    if len({item[3] for item in specs}) != 1:
        raise ValueError("A CUDA graph calculation requires one device")
    storage = [value.untyped_storage()._cdata for value in args]
    if len(set(storage)) != len(storage):
        raise ValueError("CUDA graph operands must not share storage")
    return specs


def _outputs(value: Any, torch: Any, device: Any) -> tuple[tuple[Any, ...], bool]:
    single = isinstance(value, torch.Tensor)
    values = (value,) if single else value
    if type(values) is not tuple or not values or any(
            item is not None and (not isinstance(item, torch.Tensor)
                                 or item.layout != torch.strided or item.device != device)
            for item in values):
        raise TypeError("CUDA graph results must be a Tensor or nonempty tuple of CUDA Tensors/None")
    return values, single


class PreparedCUDAGraph:
    """One bounded native graph and its private operand/output storage.

    Call only after the caller's dependency waits and retain this object until
    task completion. Inputs are read-only; all changing calculation values must
    be operands, not captured Python state. Results are independent detached
    copies, so later replay cannot overwrite an earlier invocation's results.
    Output alias identity and higher-order differentiation are not this API's
    contract. Forward/backward may be captured together as one atomic call.

    ``nbytes`` reports known input/output storage only. CUDA's private graph pool
    and opaque library allocations remain additional, unknown reserved memory.
    The caller must bound the number of prepared specializations.
    """

    def __init__(self, torch: Any, specs: tuple[tuple[Any, ...], ...]) -> None:
        self._torch, self._specs = torch, specs
        self._device, self._context = specs[0][3], _context(torch)
        self._inputs: tuple[Any, ...] = ()
        self._outputs: tuple[Any, ...] = ()
        self._single = False
        self._graph = None
        self._stream = None
        self._last_event = None
        self._last_stream = None
        self._pending_stream = None
        self._closed = self._failed = False
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        stores = {item.untyped_storage()._cdata: item.untyped_storage()
                  for item in (*self._inputs, *self._outputs) if item is not None}
        return sum(storage.nbytes() for storage in stores.values())

    def matches(self, args: tuple[Any, ...]) -> bool:
        if self._closed or self._failed:
            raise RuntimeError("CUDA graph calculation is closed or failed")
        if _context(self._torch) != self._context:
            return False
        try:
            return _inputs(args, self._torch) == self._specs
        except (TypeError, ValueError):
            return False

    def __call__(self, *args: Any) -> Any:
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("CUDA graph calculation is closed or failed")
            if not self.matches(args):
                raise ValueError("CUDA graph operands or execution context changed; select another calculation")
            torch = self._torch
            with torch.cuda.device(self._device):
                stream = torch.cuda.current_stream(self._device)
                # Waiting on the preceding output copies makes static-buffer
                # reuse safe even when calls move between actual streams.
                if self._last_stream is not None and self._last_stream != stream:
                    stream.wait_event(self._last_event)
                self._pending_stream = stream
                try:
                    with torch.no_grad():
                        for target, source in zip(self._inputs, args):
                            target.copy_(source)
                            source.record_stream(stream)
                        self._graph.replay()
                        result = tuple(None if item is None else item.detach().clone()
                                       for item in self._outputs)
                    self._last_event.record(stream)
                    self._last_stream = stream
                    self._pending_stream = None
                    return result[0] if self._single else result
                except BaseException:
                    self._failed = True
                    raise

    def close(self) -> None:
        """Drain actual native work before dropping graph/storage references.

        A failed drain preserves every reference and can be retried. Closing a
        successful or failed instance never retries its calculation eagerly.
        """
        with self._lock:
            if self._closed:
                return
            try:
                with self._torch.cuda.device(self._device):
                    if self._pending_stream is not None:
                        self._pending_stream.synchronize()
                    if self._last_stream is not None:
                        self._last_event.synchronize()
                    if self._stream is not None:
                        self._stream.synchronize()
            except BaseException:
                self._failed = True
                with _quarantine_lock:
                    if not any(value is self for value in _quarantined_graphs):
                        _quarantined_graphs.append(self)
                raise
            self._graph = self._stream = self._last_event = None
            self._last_stream = self._pending_stream = None
            self._inputs = self._outputs = ()
            self._closed = True
            with _quarantine_lock:
                for index, value in enumerate(_quarantined_graphs):
                    if value is self:
                        del _quarantined_graphs[index]
                        break


def prepare_cuda_graph(call: Callable[..., Any], sample_args: tuple[Any, ...], *,
                       warmup: int = 3) -> PreparedCUDAGraph:
    """Capture an admitted calculation at an explicit, quiescent boundary.

    ``call`` must perform no external state writes, Python side effects, hidden
    work or communication. Its inputs are read-only and every dynamic operand
    is explicit. These are caller promises, not properties inferred by capture.
    Preparation preserves CPU and this device's default RNG states. Additional
    generators and backend states require owner-specific admission.
    """
    import torch
    from .rng import prepare_rng

    if not callable(call):
        raise TypeError("CUDA graph calculation must be callable")
    if type(warmup) is not int or warmup < 1:
        raise ValueError("CUDA graph warmup must be a positive integer")
    if torch.is_autocast_enabled("cuda") and torch.is_autocast_cache_enabled():
        raise ValueError("CUDA graph preparation requires autocast cache_enabled=False")
    prepared = PreparedCUDAGraph(torch, _inputs(sample_args, torch))
    try:
        with _capture_lock, torch.cuda.device(prepared._device), prepare_rng(prepared._device).fork():
            stream = prepared._stream = torch.cuda.Stream(device=prepared._device)
            stream.wait_stream(torch.cuda.current_stream(prepared._device))
            with torch.cuda.stream(stream):
                # Ordinary tensors permit mutation checks even when the owner
                # prepares an inference call under inference_mode.
                with torch.inference_mode(False), torch.no_grad():
                    prepared._inputs = tuple(value.detach().clone(memory_format=torch.preserve_format)
                                             .requires_grad_(value.requires_grad) for value in sample_args)
                if tuple(_spec(value, torch) for value in prepared._inputs) != prepared._specs:
                    raise ValueError("CUDA graph scratch cannot preserve the operand layouts")
                versions = tuple(value._version for value in prepared._inputs)
                for _ in range(warmup):
                    _outputs(call(*prepared._inputs), torch, prepared._device)
                stream.synchronize()
                if tuple(value._version for value in prepared._inputs) != versions:
                    raise ValueError("CUDA graph calculation mutated its read-only operands")
                prepared._graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(prepared._graph, stream=stream):
                    result = call(*prepared._inputs)
                outputs, prepared._single = _outputs(result, torch, prepared._device)
                # Replay needs storage, never the preparation's Python autograd
                # nodes or objects retained by a custom backward context.
                prepared._outputs = tuple(None if value is None else value.detach() for value in outputs)
                if tuple(value._version for value in prepared._inputs) != versions:
                    raise ValueError("CUDA graph calculation mutated its read-only operands")
                prepared._last_event = torch.cuda.Event()
                stream.synchronize()
        return prepared
    except BaseException as error:
        try:
            prepared.close()
        except BaseException as drain_error:
            raise error from drain_error
        raise


__all__ = ("PreparedCUDAGraph", "prepare_cuda_graph")

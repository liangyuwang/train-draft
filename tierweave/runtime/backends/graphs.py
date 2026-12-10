"""Prepared CUDA replay of an explicitly admitted, atomic calculation.

The caller supplies read-only tensor operands and owns mathematical admission,
state policy and specialization selection. Preparation normally uses private scratch;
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
    if tensor.numel() and not tensor.is_contiguous():
        for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
            if size > 1:
                if stride != expected:
                    raise ValueError("CUDA graph operands must be non-overlapping and dense")
                expected *= size
    return (tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype, tensor.device,
            tensor.requires_grad)


def _binding(tensor: Any) -> tuple[int, int, int, int]:
    storage = tensor.untyped_storage()
    return storage._cdata, storage.nbytes(), tensor.storage_offset(), tensor.data_ptr()


def _inputs(args: tuple[Any, ...], torch: Any, borrowed: frozenset[int] = frozenset()) -> tuple[tuple[Any, ...], ...]:
    if type(args) is not tuple or not args:
        raise TypeError("CUDA graph operands must be a nonempty tuple of Tensors")
    specs = tuple(_spec(value, torch) for value in args)
    if len({item[3] for item in specs}) != 1:
        raise ValueError("A CUDA graph calculation requires one device")
    storage = [value.untyped_storage()._cdata for value in args]
    if not borrowed:
        if len(set(storage)) != len(storage):
            raise ValueError("CUDA graph operands must not share storage")
    elif len(set(storage)) != len(storage):
        # A captured model can borrow many read-only views of one weight arena.
        # Only the operands copied at replay impose an overlap restriction.
        for index, tensor in enumerate(args):
            if index in borrowed:
                continue
            if any(other != index and identity == storage[index] and _overlap(tensor, args[other])
                   for other, identity in enumerate(storage)):
                raise ValueError("CUDA graph copied operands must not overlap other operands")
    return specs


def _overlap(left: Any, right: Any) -> bool:
    # Admission already established dense, non-overlapping views on one device.
    start, other = left.data_ptr(), right.data_ptr()
    return (left.numel() > 0 and right.numel() > 0
            and start < other + right.numel() * right.element_size()
            and other < start + left.numel() * left.element_size())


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

    Explicit borrowed inputs keep stable caller-owned storage and are not copied.
    Resources are owner-managed mutable storage used by the native calculation;
    they must not overlap inputs. Call ``wait()`` before externally updating any
    borrowed input/resource, and serialize those updates with replay. The caller
    must not release or repurpose their storage before this graph closes.

    ``nbytes`` reports graph-owned input/output storage only. Borrowed storage is
    accounted by its owner. CUDA's private graph pool
    and opaque library allocations remain additional, unknown reserved memory.
    The caller must bound the number of prepared specializations.
    """

    def __init__(self, torch: Any, specs: tuple[tuple[Any, ...], ...]) -> None:
        self._torch, self._specs = torch, specs
        self._device, self._context = specs[0][3], _context(torch)
        self._inputs: tuple[Any, ...] = ()
        self._preparation_inputs: tuple[Any, ...] = ()
        self._borrowed: frozenset[int] = frozenset()
        self._borrowed_indices: tuple[int, ...] = ()
        self._borrowed_bindings: tuple[Any, ...] = ()
        self._copied_indices: tuple[int, ...] = ()
        # Last fully validated borrowed operands: (objects, data pointers,
        # resource data pointers, storage groups, stream with recorded uses).
        self._fast: Any = None
        self._resources: tuple[Any, ...] = ()
        self._resource_specs: tuple[Any, ...] = ()
        self._resource_bindings: tuple[Any, ...] = ()
        self._call = None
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
        external = {item.untyped_storage()._cdata for item in
                    (*(value for index, value in enumerate(self._inputs) if index in self._borrowed),
                     *self._resources)}
        stores = {item.untyped_storage()._cdata: item.untyped_storage()
                  for item in (*self._inputs, *self._outputs)
                  if item is not None and item.untyped_storage()._cdata not in external}
        return sum(storage.nbytes() for storage in stores.values())

    def matches(self, args: tuple[Any, ...]) -> bool:
        if self._closed or self._failed:
            raise RuntimeError("CUDA graph calculation is closed or failed")
        if _context(self._torch) != self._context:
            return False
        try:
            if _inputs(args, self._torch, self._borrowed) != self._specs:
                return False
            if self._borrowed and (
                    tuple(_binding(args[index]) for index in self._borrowed_indices) != self._borrowed_bindings
                    or tuple(_binding(self._inputs[index]) for index in self._borrowed_indices) != self._borrowed_bindings):
                return False
            return not self._resources or (
                tuple(_spec(value, self._torch) for value in self._resources) == self._resource_specs
                and tuple(_binding(value) for value in self._resources) == self._resource_bindings)
        except (TypeError, ValueError):
            return False

    def _wait(self, stream: Any) -> None:
        if self._pending_stream is not None:
            if self._pending_stream != stream:
                stream.wait_stream(self._pending_stream)
        elif self._last_stream is not None and self._last_stream != stream:
            stream.wait_event(self._last_event)
        self._pending_stream = stream

    def wait(self) -> None:
        """Order caller-owned buffer updates after prior use, without host waits.

        The caller serializes this method, external buffer updates and replay.
        Pending updates remain covered by close even if planning raises or the
        owner selects ordinary execution instead of this prepared variant.
        """
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("CUDA graph calculation is closed or failed")
            with self._torch.cuda.device(self._device):
                try:
                    self._wait(self._torch.cuda.current_stream(self._device))
                except BaseException:
                    self._failed = True
                    raise

    def _fast_matches(self, args: tuple[Any, ...]) -> bool:
        """Cheap re-admission of the previously validated borrowed operands.

        Borrowed operands must keep their prepared storage anyway, so after one
        full validation the same tensor objects at the same addresses only need
        identity and pointer checks. Copied operands are validated as usual.
        """
        fast = self._fast
        if fast is None or type(args) is not tuple or len(args) != len(self._specs):
            return False
        objects, pointers, resource_pointers, groups, _ = fast
        torch = self._torch
        if _context(torch) != self._context:
            return False
        indices = self._borrowed_indices
        if any(args[index] is not old for index, old in zip(indices, objects)):
            return False
        if (tuple(args[index].data_ptr() for index in indices) != pointers
                or tuple(value.data_ptr() for value in self._resources) != resource_pointers):
            return False
        try:
            copied = self._copied_indices
            for position, index in enumerate(copied):
                value = args[index]
                if _spec(value, torch) != self._specs[index]:
                    return False
                for other in groups.get(value.untyped_storage()._cdata, ()):
                    if _overlap(value, args[other]):
                        return False
                for other in copied[position + 1:]:
                    if (value.untyped_storage()._cdata == args[other].untyped_storage()._cdata
                            and _overlap(value, args[other])):
                        return False
        except (TypeError, ValueError):
            return False
        return True

    def __call__(self, *args: Any, allow_miss: bool = False) -> Any:
        """Return None on an allowed pre-submission miss. Native failures propagate."""
        with self._lock:
            if self._closed or self._failed:
                raise RuntimeError("CUDA graph calculation is closed or failed")
            fast = self._fast_matches(args)
            if not fast and not self.matches(args):
                if allow_miss:
                    return None
                raise ValueError("CUDA graph operands or execution context changed; select another calculation")
            torch = self._torch
            with torch.cuda.device(self._device):
                stream = torch.cuda.current_stream(self._device)
                # Waiting on the preceding output copies makes static-buffer
                # reuse safe even when calls move between actual streams.
                try:
                    self._wait(stream)
                    recorded = fast and self._fast[4] == stream
                    with torch.no_grad():
                        for index in self._copied_indices:
                            self._inputs[index].copy_(args[index])
                            args[index].record_stream(stream)
                        if not recorded:
                            for index in self._borrowed_indices:
                                args[index].record_stream(stream)
                            for resource in self._resources:
                                resource.record_stream(stream)
                        self._graph.replay()
                        result = tuple(None if item is None else item.detach().clone()
                                       for item in self._outputs)
                    self._last_event.record(stream)
                    self._last_stream = stream
                    self._pending_stream = None
                    if self._borrowed and not recorded:
                        indices = self._borrowed_indices
                        groups: dict[int, list[int]] = {}
                        for index in indices:
                            groups.setdefault(args[index].untyped_storage()._cdata, []).append(index)
                        self._fast = (tuple(args[index] for index in indices),
                                      tuple(args[index].data_ptr() for index in indices),
                                      tuple(value.data_ptr() for value in self._resources),
                                      {key: tuple(value) for key, value in groups.items()}, stream)
                    return result[0] if self._single else result
                except BaseException:
                    self._failed = True
                    self._fast = None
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
            self._inputs = self._outputs = self._resources = ()
            self._preparation_inputs = ()
            self._call = None
            self._borrowed = frozenset()
            self._fast = None
            self._copied_indices = ()
            self._borrowed_indices = self._borrowed_bindings = self._resource_specs = self._resource_bindings = ()
            self._closed = True
            with _quarantine_lock:
                for index, value in enumerate(_quarantined_graphs):
                    if value is self:
                        del _quarantined_graphs[index]
                        break


def prepare_cuda_graph(call: Callable[..., Any], sample_args: tuple[Any, ...], *,
                       warmup: int = 3, borrowed_inputs: tuple[int, ...] = (),
                       resources: tuple[Any, ...] = ()) -> PreparedCUDAGraph:
    """Capture an admitted calculation at an explicit, quiescent boundary.

    ``call`` must perform no external state writes other than declared mutable
    ``resources``, Python side effects, hidden work or communication. Inputs are
    read-only and every dynamic operand is explicit. Borrowed operands and
    resources retain caller-owned storage; their owner must prepare at a drained
    boundary, permit warmup/capture writes to those resources, and keep storage
    valid until close completes. Preparing over live state requires separate
    owner admission; capture does not provide rollback. The calculation
    callable is retained when borrowing, so it must own only prepared backend
    state, never a request or invocation. These are caller promises, not
    properties inferred by capture.
    Preparation preserves CPU and this device's default RNG states. Additional
    generators and backend states require owner-specific admission.
    """
    import torch
    from .device import IncompleteNativeCompletion
    from .rng import prepare_rng

    if not callable(call):
        raise TypeError("CUDA graph calculation must be callable")
    if type(warmup) is not int or warmup < 1:
        raise ValueError("CUDA graph warmup must be a positive integer")
    if torch.is_autocast_enabled("cuda") and torch.is_autocast_cache_enabled():
        raise ValueError("CUDA graph preparation requires autocast cache_enabled=False")
    if (type(borrowed_inputs) is not tuple or any(type(index) is not int or index < 0
            or index >= len(sample_args) for index in borrowed_inputs)
            or len(set(borrowed_inputs)) != len(borrowed_inputs)):
        raise ValueError("CUDA graph borrowed_inputs must contain distinct operand indices")
    borrowed = frozenset(borrowed_inputs)
    prepared = PreparedCUDAGraph(torch, _inputs(sample_args, torch, borrowed))
    if type(resources) is not tuple:
        raise TypeError("CUDA graph resources must be a tuple of mutable Tensors")
    resource_specs = tuple(_spec(value, torch) for value in resources)
    if any(spec[3] != prepared._device for spec in resource_specs):
        raise ValueError("CUDA graph resources and inputs must be on one device")
    for index, resource in enumerate(resources):
        if any(_overlap(resource, value) for value in (*sample_args, *resources[:index])):
            raise ValueError("CUDA graph mutable resources must not overlap operands or each other")
    prepared._borrowed = borrowed
    prepared._borrowed_indices = tuple(sorted(borrowed))
    prepared._copied_indices = tuple(index for index in range(len(sample_args)) if index not in borrowed)
    prepared._borrowed_bindings = tuple(_binding(sample_args[index]) for index in prepared._borrowed_indices)
    prepared._resources = resources
    prepared._resource_specs = resource_specs
    prepared._resource_bindings = tuple(_binding(value) for value in resources)
    # Native library wrappers can own opaque scratch referenced by capture.
    # Owners must provide a prepared calculation, never an invocation closure.
    prepared._call = call if borrowed or resources else None
    # Private clones can still read their sources when native setup fails.
    # Caller leases protect semantic reuse; these refs protect allocation life.
    prepared._preparation_inputs = sample_args
    try:
        with _capture_lock, torch.cuda.device(prepared._device), prepare_rng(prepared._device).fork():
            stream = prepared._stream = torch.cuda.Stream(device=prepared._device)
            stream.wait_stream(torch.cuda.current_stream(prepared._device))
            with torch.cuda.stream(stream):
                # Ordinary tensors permit mutation checks even when the owner
                # prepares an inference call under inference_mode.
                with torch.inference_mode(False), torch.no_grad():
                    # Disjoint pooled views can share a version counter. Give
                    # borrowed operands their own storage views so declared
                    # scratch writes do not appear to mutate read-only inputs.
                    prepared._inputs = tuple(torch.empty(0, dtype=value.dtype, device=value.device)
                                             .set_(value.untyped_storage(), value.storage_offset(),
                                                   value.shape, value.stride()).requires_grad_(value.requires_grad)
                                             if index in borrowed else
                                             value.detach().clone(memory_format=torch.preserve_format)
                                             .requires_grad_(value.requires_grad)
                                             for index, value in enumerate(sample_args))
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
        prepared._preparation_inputs = ()
        return prepared
    except BaseException as error:
        try:
            prepared.close()
        except BaseException as drain_error:
            raise IncompleteNativeCompletion(
                f"CUDA graph preparation failed ({error}); native completion was not confirmed"
            ) from drain_error
        raise


__all__ = ("PreparedCUDAGraph", "prepare_cuda_graph")

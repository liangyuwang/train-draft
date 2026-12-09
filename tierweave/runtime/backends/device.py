"""Prepared CPU/CUDA mechanics used by storage and training execution.

Navigation: get_device_capabilities supplies inert execution/transfer metadata;
prepare_device_operations binds tensor operations at construction;
device_operations_for keeps metadata-only/custom stores on a lazy fallback.
Ordinary callbacks enqueue on the current native stream; the task backend owns
completion, scheduling and failure cleanup. Explicit external-event completion
waits on the host only at setup or retirement boundaries, never a whole device.
"""
from __future__ import annotations

from dataclasses import dataclass
import threading
from types import MappingProxyType
from typing import Any, Callable

from .rng import prepare_rng


_preparation_lock = threading.Lock()
_quarantined_preparations: list[tuple[tuple[Any, ...], Any, tuple[Any, ...]]] = []


def _retain_external(target: Any, key: tuple[Any, ...], resources: tuple[Any, ...]) -> None:
    if type(resources) is not tuple:
        raise TypeError("External completion resources must be a tuple")
    # Failed constructor cleanup must keep its source/store/backend alive even
    # after the caller abandons the partly constructed owner.
    with _preparation_lock:
        for index, (saved_key, saved_target, retained) in enumerate(_quarantined_preparations):
            if saved_key == key:
                retained += tuple(value for value in resources
                                  if not any(value is existing for existing in retained))
                _quarantined_preparations[index] = saved_key, saved_target, retained
                break
        else:
            _quarantined_preparations.append((key, target, resources))


def _complete_external(target: Any, key: tuple[Any, ...], resources: tuple[Any, ...]) -> None:
    if type(resources) is not tuple:
        raise TypeError("External completion resources must be a tuple")
    try:
        target.synchronize()
    except BaseException:
        _retain_external(target, key, resources)
        raise
    with _preparation_lock:
        for index, (saved_key, _, _) in enumerate(_quarantined_preparations):
            if saved_key == key:
                del _quarantined_preparations[index]
                break


class IncompleteNativeCompletion(RuntimeError):
    """Native work remains unconfirmed after a failed preparation cleanup.

    Owners must retain semantic readers/leases as well as native allocations.
    Completing an unrelated caller stream cannot discharge this failure.
    """

    def retain(self, resources: tuple[Any, ...]) -> None:
        """Quarantine owners whose storage must not be reused or published."""
        _retain_external(self, ("incomplete_native", id(self)), resources)


@dataclass(frozen=True)
class DeviceCapabilities:
    """Supported execution-device metadata, without probing hardware or Torch.

    Transfer kinds name topology paths used by the compiler. Host pinning is
    declared separately: a transfer path alone does not require pinned memory.
    These fixed descriptions do not register additional execution backends.
    """

    device_type: str
    pin_host_memory: bool
    host_transfer_kinds: tuple[str, ...]


_DEVICE_CAPABILITIES = MappingProxyType({
    "cpu": DeviceCapabilities("cpu", False, ()),
    "cuda": DeviceCapabilities("cuda", True, ("h2d", "d2h")),
})


def get_device_capabilities(device_type: str) -> DeviceCapabilities:
    """Resolve a device type at setup/compile time; never import or probe Torch."""
    if not isinstance(device_type, str) or device_type not in _DEVICE_CAPABILITIES:
        raise ValueError(f"Unsupported execution device type {device_type!r}; expected 'cpu' or 'cuda'")
    return _DEVICE_CAPABILITIES[device_type]


@dataclass(frozen=True)
class TorchDeviceOperations:
    """Fixed device mechanics, with no tensors, events or per-step state cached.

    Input-copy callers retain the staged source through task completion. Scalar
    downloads retain both ends themselves. Event callbacks pass native events
    unchanged; ``wait_external_event(event, context)`` uses the task's stream.
    ``complete_external_event(event=None, resources=())`` confirms completion at
    an explicit setup/retirement boundary. None drains the current stream; a
    failed drain retains declared resources until a successful retry. This must
    not be used as a per-call execution fence.
    Device migration requires rebuilding the owning store/backend and plans.
    """

    device: Any
    pin_host_memory: bool
    stage_input: Callable[[Any], Any]
    copy_input: Callable[[Any], Any]
    copy_to_host: Callable[..., Any]
    copy_scalar_to_host: Callable[[Any, Any], Any]
    record_external_event: Callable[[], Any] | None
    wait_external_event: Callable[[Any, Any], None] | None
    complete_external_event: Callable[..., None] | None
    rng: Any


def _identity(value: Any) -> Any:
    return value


def prepare_device_operations(device: Any, *, torch_module: Any = None) -> TorchDeviceOperations:
    """Resolve a native tensor owner once, without allocating streams/events."""
    if torch_module is None:
        import torch as torch_module

    torch = torch_module
    device = torch.device(device)
    capabilities = get_device_capabilities(device.type)
    is_cuda = device.type == "cuda"
    if is_cuda and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    pin_host_memory = capabilities.pin_host_memory
    tensor_type = torch.Tensor

    def stage_cuda(value: Any) -> Any:
        if isinstance(value, tensor_type) and value.device.type == "cpu":
            return value if value.is_pinned() else value.pin_memory()
        return value

    def copy_input(value: Any) -> Any:
        return value.to(device, non_blocking=True) if isinstance(value, tensor_type) else value

    def copy_to_host(value: Any, ctx: Any, *, dtype: Any = None) -> Any:
        host = torch.empty(value.shape, dtype=value.dtype if dtype is None else dtype,
                           device="cpu", pin_memory=pin_host_memory)
        host.copy_(value, non_blocking=True)
        ctx.retain(value, host)
        return host

    def copy_scalar_to_host(value: Any, ctx: Any) -> Any:
        if value.device.type == "cpu":
            return value.reshape(())
        host = torch.empty((), dtype=value.dtype, device="cpu", pin_memory=pin_host_memory)
        host.copy_(value.reshape(()), non_blocking=True)
        ctx.retain(value, host)
        return host

    def record_external_event() -> Any:
        return torch.cuda.current_stream(device).record_event()

    def wait_external_event(event: Any, ctx: Any) -> None:
        torch.cuda.current_stream(device).wait_event(event)

    def complete_external_event(event: Any = None, *, resources: tuple[Any, ...] = ()) -> None:
        if event is None:
            try:
                target = torch.cuda.current_stream(device)
                key = ("stream", device.type, device.index, target.cuda_stream)
            except BaseException:
                # The original stream is unknown. A later current stream
                # cannot establish its completion, so never clear this entry
                # implicitly after an unrelated successful synchronization.
                _retain_external(None, ("unidentified_stream", object()), resources)
                raise
        else:
            target, key = event, ("event", id(event))
        _complete_external(target, key, resources)

    return TorchDeviceOperations(device, pin_host_memory, stage_cuda if pin_host_memory else _identity,
        copy_input, copy_to_host, copy_scalar_to_host, record_external_event if is_cuda else None,
        wait_external_event if is_cuda else None, complete_external_event if is_cuda else None,
        prepare_rng(device, torch_module=torch))


class _DeferredDeviceOperations:
    """Compatibility for stores without native capabilities; no tensor import
    during graph preview/compilation. Execution retains the original semantics.
    Native stores never enter this path.
    """

    rng = None

    def __init__(self, device: Any) -> None:
        self.device = device
        self.pin_host_memory = get_device_capabilities(device.type).pin_host_memory
        if not self.pin_host_memory:
            self.stage_input = _identity
        if device.type != "cuda":
            self.record_external_event = None
            self.wait_external_event = None
            self.complete_external_event = None

    def stage_input(self, value: Any) -> Any:
        import torch

        if isinstance(value, torch.Tensor) and value.device.type == "cpu":
            return value if value.is_pinned() else value.pin_memory()
        return value

    def copy_input(self, value: Any) -> Any:
        import torch

        return value.to(self.device, non_blocking=True) if isinstance(value, torch.Tensor) else value

    def copy_to_host(self, value: Any, ctx: Any, *, dtype: Any = None) -> Any:
        import torch

        host = torch.empty(value.shape, dtype=value.dtype if dtype is None else dtype,
                           device="cpu", pin_memory=self.pin_host_memory)
        host.copy_(value, non_blocking=True)
        ctx.retain(value, host)
        return host

    def copy_scalar_to_host(self, value: Any, ctx: Any) -> Any:
        if value.device.type == "cpu":
            return value.reshape(())
        import torch

        host = torch.empty((), dtype=value.dtype, device="cpu", pin_memory=self.pin_host_memory)
        host.copy_(value.reshape(()), non_blocking=True)
        ctx.retain(value, host)
        return host

    def record_external_event(self) -> Any:
        import torch

        return torch.cuda.current_stream(self.device).record_event()

    def wait_external_event(self, event: Any, ctx: Any) -> None:
        ctx.backend.torch.cuda.current_stream(self.device).wait_event(event)

    def complete_external_event(self, event: Any = None, *, resources: tuple[Any, ...] = ()) -> None:
        if event is None:
            import torch

            try:
                target = torch.cuda.current_stream(self.device)
                key = ("stream", target.device.type, target.device.index, target.cuda_stream)
            except BaseException:
                _retain_external(None, ("unidentified_stream", object()), resources)
                raise
        else:
            target, key = event, ("event", id(event))
        _complete_external(target, key, resources)


def device_operations_for(owner: Any) -> TorchDeviceOperations | _DeferredDeviceOperations:
    """Bind once per owner/compiled context, never once per task execution."""
    operations = getattr(owner, "device_operations", None)
    return operations if operations is not None else _DeferredDeviceOperations(owner.device)

"""Torch device, execution and measurement adapters. Native calls require an explicit trial."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import partial
import platform
import re
from typing import Any, Callable, NamedTuple

from ..errors import BenchmarkUnavailable


TORCH_DEVICES = ("cpu", "cuda")


def validate_device(device: str) -> None:
    """Check the request without importing PyTorch or probing hardware."""
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("device must be cpu, cuda or cuda:<index>")


def target_device(torch: Any, device: str) -> Any:
    validate_device(device)
    if device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise BenchmarkUnavailable(f"CUDA device {device} is unavailable")
    # Check the requested index before torch.device can narrow oversized ordinals.
    count = torch.cuda.device_count()
    ordinal = device.partition(":")[2]
    if len(ordinal) > len(str(count)):
        raise BenchmarkUnavailable(f"CUDA device {device[:64]} is out of range")
    index = int(ordinal) if ordinal else torch.cuda.current_device()
    if index >= count:
        raise BenchmarkUnavailable(f"CUDA device {device} is unavailable")
    target = torch.device("cuda", index)
    if target.index != index:
        raise BenchmarkUnavailable(f"PyTorch cannot address CUDA device {index}")
    return target


@contextmanager
def device_scope(torch, target):
    """Enter the resolved device and bind completion once for the whole trial."""
    cuda = target.type == "cuda"
    with torch.cuda.device(target) if cuda else nullcontext():
        yield partial(torch.cuda.synchronize, target) if cuda else _complete


def _complete():
    """CPU calls complete on return."""


def supports_bfloat16(torch, target):
    """Run only inside the selected device scope."""
    return target.type != "cuda" or torch.cuda.is_bf16_supported()


def require_bfloat16(torch, target):
    if not supports_bfloat16(torch, target):
        raise BenchmarkUnavailable(f"{target} does not support bfloat16")


@contextmanager
def module_rng(torch, target, seed):
    """Isolate module initialization on CPU and the selected accelerator only."""
    devices = [target.index] if target.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        if devices:
            torch.cuda.manual_seed(seed)
        yield


def device_metadata(torch: Any, target: Any) -> dict[str, Any]:
    return {"device": str(target),
            "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.machine(),
            "platform": platform.platform(), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch_num_threads": torch.get_num_threads()}


def _cuda_probe(device, declared):
    """Resolve one concrete device before creating events or touching allocator counters."""
    device = str(device)
    if declared is not None:
        validate_device(declared)
        if declared != device and not (device == "cuda" and declared.startswith("cuda:")):
            raise ValueError(f"Prepared device {declared} disagrees with requested device {device}")
        device = declared

    import torch

    target = target_device(torch, device)
    if target.type != "cuda":
        raise ValueError("CUDA measurements require a CUDA target")
    return torch.cuda, target


class _EventTimer(NamedTuple):
    start: Callable[[], None]
    stop: Callable[[], None]
    seconds: Callable[[], float]


def prepare_events(device, *, declared=None):
    """Initialize both events on the selected current stream outside timing."""
    cuda, target = _cuda_probe(device, declared)
    stream = cuda.current_stream(target)
    start, end = (cuda.Event(enable_timing=True) for _ in range(2))
    start.record(stream)
    end.record(stream)
    end.synchronize()

    def seconds():
        end.synchronize()
        return start.elapsed_time(end) / 1000.

    return _EventTimer(partial(start.record, stream), partial(end.record, stream), seconds)


def prepare_cuda_peaks(device, *, declared=None):
    """Reset process-wide peaks on the selected device and bind their completion read."""
    cuda, target = _cuda_probe(device, declared)
    allocator = cuda.get_allocator_backend()
    if allocator != "native":
        return str(target), f"Unavailable for {allocator} allocator", None
    cuda.synchronize(target)
    allocated, reserved = cuda.memory_allocated(target), cuda.memory_reserved(target)
    cuda.reset_peak_memory_stats(target)

    def finish():
        cuda.synchronize(target)
        return {
            "cuda.allocated_baseline": allocated, "cuda.reserved_baseline": reserved,
            "cuda.allocated_peak_delta": cuda.max_memory_allocated(target) - allocated,
            "cuda.reserved_peak_delta": cuda.max_memory_reserved(target) - reserved,
        }

    return str(target), "Reset process-wide PyTorch allocator peaks on this device after setup", finish

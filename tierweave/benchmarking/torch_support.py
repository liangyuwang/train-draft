"""Device selection and environment evidence for cases that already loaded PyTorch."""
from __future__ import annotations

import platform
import re
from typing import Any

from .runner import BenchmarkUnavailable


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
    index = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise BenchmarkUnavailable(f"CUDA device {device} is unavailable")
    target = torch.device("cuda", index)
    if target.index != index:
        raise BenchmarkUnavailable(f"PyTorch cannot address CUDA device {index}")
    return target


def device_metadata(torch: Any, target: Any) -> dict[str, Any]:
    return {"device": str(target),
            "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.machine(),
            "platform": platform.platform(), "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch_num_threads": torch.get_num_threads()}

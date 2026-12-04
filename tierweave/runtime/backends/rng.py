"""Prepared CPU/CUDA random-stream mechanics for execution and checkpoints.

``prepare_rng`` binds native callbacks without capturing or initializing random
streams. Replay uses PyTorch's original ``fork_rng`` context, so it preserves
its exception handling and takes only the snapshots needed by that context.
Checkpoint helpers normalize placement and validate formats on scratch streams;
the checkpoint participant still owns its schema and restore ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class TorchRNGOperations:
    """Native callbacks prepared once for one execution device.

    CPU callbacks are the original functions. Device callbacks are absent on
    CPU and bound to one explicit CUDA index otherwise. ``fork`` returns the
    native context manager directly, without a second replay context or state
    snapshot. These callbacks retain device metadata, never invocation state.
    """

    device: Any
    get_cpu_state: Callable[[], Any]
    set_cpu_state: Callable[[Any], None]
    get_device_state: Callable[[], Any] | None
    set_device_state: Callable[[Any], None] | None
    fork: Callable[[], Any]


def prepare_rng(device: Any, *, torch_module: Any = None) -> TorchRNGOperations:
    """Prepare CPU/CUDA callbacks without probing availability or saving state.

    An explicit CUDA index is valid as metadata on a CPU-only host. Only an
    unspecified CUDA index requires consulting the current CUDA device.
    """
    if torch_module is None:
        import torch as torch_module

    device = torch_module.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("RNG operations support only CPU or CUDA devices")
    if device.type == "cuda":
        if device.index is None:
            device = torch_module.device("cuda", torch_module.cuda.current_device())
        get_device_state = partial(torch_module.cuda.get_rng_state, device)
        set_device_state = partial(torch_module.cuda.set_rng_state, device=device)
        devices = (device.index,)
    else:
        get_device_state = set_device_state = None
        devices = ()
    return TorchRNGOperations(
        device, torch_module.get_rng_state, torch_module.set_rng_state,
        get_device_state, set_device_state,
        partial(torch_module.random.fork_rng, devices=devices),
    )


def normalize_cuda_rng_devices(
    devices: Sequence[Any] | None, *, torch_module: Any = None,
) -> tuple[Any, ...]:
    """Normalize an explicitly selected checkpoint stream list without scanning devices."""
    if torch_module is None:
        import torch as torch_module

    if isinstance(devices, (str, bytes)):
        raise TypeError("cuda_devices must be a sequence of CUDA devices")
    normalized = []
    for item in (() if devices is None else devices):
        if type(item) is bool:
            raise TypeError("A CUDA device index cannot be bool")
        device = torch_module.device("cuda", item) if type(item) is int else torch_module.device(item)
        if device.type != "cuda":
            raise ValueError("cuda_devices must contain only CUDA devices")
        if device.index is None:
            device = torch_module.device("cuda", torch_module.cuda.current_device())
        if device in normalized:
            raise ValueError("cuda_devices must not repeat a CUDA device")
        normalized.append(device)
    return tuple(normalized)


def selected_default_generators(devices: Sequence[Any]) -> tuple[Any, ...]:
    """Read live CUDA defaults; initialization may occur after preparation."""
    if not devices:
        return ()
    import torch

    defaults = torch.cuda.default_generators
    return tuple(defaults[device.index] for device in devices if device.index < len(defaults))


def validate_generator_state(state: Any, device: Any, name: str) -> None:
    """Validate a native RNG byte format without modifying any live stream."""
    import torch

    if (not isinstance(state, torch.Tensor) or state.device.type != "cpu"
            or state.dtype != torch.uint8 or state.ndim != 1 or not state.numel()):
        raise ValueError(f"Checkpoint {name} must be a nonempty CPU byte tensor")
    torch.Generator(device=device).set_state(state)


__all__ = (
    "TorchRNGOperations", "prepare_rng", "normalize_cuda_rng_devices",
    "selected_default_generators", "validate_generator_state",
)

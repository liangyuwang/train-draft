"""Shared setup for single-device and distributed examples (torch imported lazily)."""
from __future__ import annotations

from typing import Any


def make_blocks(
    *, device: str, rank: int = 0, owners: tuple[int, ...] = (0,),
    width: int = 32, depth: int = 3, residency: str = "mixed", dtype: str = "float32",
) -> tuple[Any, list[Any]]:
    import torch
    from tierweave.modeling import FunctionalBlock
    from tierweave.core import Invocation
    from tierweave.training import OptimizerConfig
    from tierweave.training import ParameterSpec, ParameterStore
    from tierweave.runtime import Residency

    if width < 1 or depth < 1 or not owners:
        raise ValueError("Width, depth, and owners must be nonempty/positive")
    torch.manual_seed(1234)  # All replicas start with the same CPU weights.
    store = ParameterStore(device=device, rank=rank, max_pinned_bytes=64 << 20)
    calls = []
    parameter_index = 0
    for index in range(depth):
        module = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU())
        names = {}
        policy = Residency.STREAMED if residency == "streamed" or (residency == "mixed" and index % 2) else Residency.RESIDENT
        for name, parameter in module.named_parameters():
            key = f"block{index}.{name}"
            names[name] = key
            optimizer = OptimizerConfig(kind="muon" if parameter.ndim >= 2 else "adamw", lr=1e-3)
            store.register(ParameterSpec(key, owners[parameter_index % len(owners)], policy, optimizer, dtype),
                           parameter.detach())
            parameter_index += 1
        # Keep only a module blueprint: the store owns the numerical weights.
        module.to("meta")
        calls.append(Invocation(f"block{index}", FunctionalBlock(module, names)))
    return store, calls


def make_batches(count: int, width: int, batch_size: int, *, seed: int, dtype: str) -> list[Any]:
    import torch
    from tierweave.training import Microbatch

    generator = torch.Generator().manual_seed(seed)
    return [Microbatch(
        torch.randn(batch_size, width, generator=generator).to(getattr(torch, dtype)),
        torch.randn(batch_size, width, generator=generator),
    ) for _ in range(count)]


def loss_sum(output: Any, target: Any) -> Any:
    return (output.float() - target.float()).square().sum()

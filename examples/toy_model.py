"""Shared setup for single-device and distributed examples (torch imported lazily)."""
from __future__ import annotations

from typing import Any


def make_blocks(
    *, device: str, rank: int = 0, owners: tuple[int, ...] = (0,),
    width: int = 32, depth: int = 3, residency: str = "mixed", dtype: str = "float32",
    replica_group: Any = None,
    activation_policy: str = "recompute",
) -> tuple[Any, list[Any]]:
    import torch
    from tierweave.training.adapters import FunctionalBlock
    from tierweave.core import GroupSpec
    from tierweave.training.adapters.contracts import Invocation
    from tierweave.training.state.layout import ParameterLayoutSpec
    from tierweave.training.planning import plan_bucket_layout
    from tierweave.training import OptimizerConfig
    from tierweave.training import ParameterSpec, ParameterStore
    from tierweave.runtime import Residency

    if width < 1 or depth < 1 or not owners:
        raise ValueError("Width, depth, and owners must be nonempty/positive")
    activation_policies = tuple(value.strip() for value in activation_policy.split(","))
    if len(activation_policies) == 1:
        activation_policies *= depth
    if len(activation_policies) != depth or any(value not in {"recompute", "retain"} for value in activation_policies):
        raise ValueError("Activation policy must be one policy or one recompute/retain entry per block")
    torch.manual_seed(1234)  # All replicas start with the same CPU weights.
    group = replica_group or GroupSpec("world", "dp", owners)
    if tuple(group.ranks) != tuple(owners):
        raise ValueError("owners must enumerate the actual replica group in rank order")
    descriptions = []
    specs = {}
    initial_values = {}
    calls = []
    for index in range(depth):
        module = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU())
        names = {}
        policy = Residency.STREAMED if residency == "streamed" or (residency == "mixed" and index % 2) else Residency.RESIDENT
        for name, parameter in module.named_parameters():
            key = f"block{index}.{name}"
            names[name] = key
            optimizer = OptimizerConfig(kind="muon" if parameter.ndim >= 2 else "adamw", lr=1e-3)
            specs[key] = ParameterSpec(key, residency=policy, optimizer=optimizer, dtype=dtype)
            initial_values[key] = parameter.detach()
            descriptions.append(ParameterLayoutSpec(
                key, tuple(parameter.shape), 0, group.name, dtype=dtype, residency=policy.value,
                state_names=("momentum",) if optimizer.kind == "muon" else ("first_moment", "second_moment"),
                ready_order=depth - index - 1,
            ))
        # Keep only a module blueprint: the store owns the numerical weights.
        module.to("meta")
        calls.append(Invocation(f"block{index}", FunctionalBlock(
            module, names, activation_policy=activation_policies[index])))
    # Use a small target for this tiny model, so automatic owner assignment has
    # several complete-parameter buckets to distribute. No rank is selected by
    # parameter-count round robin and no training storage precedes this plan.
    target = max(1, sum(value.numel() * 4 for value in initial_values.values()) // len(owners))
    plan = plan_bucket_layout(descriptions, (group,), rank_stages={owner: 0 for owner in owners},
                              bucket_target_bytes=target)
    store = ParameterStore.from_plan(plan, specs, initial_values, device=device, rank=rank,
                                     max_pinned_bytes=64 << 20)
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

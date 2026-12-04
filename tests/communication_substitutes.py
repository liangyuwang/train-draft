"""Explicit CPU providers for tests of external CUDA modeling adapters."""
from dataclasses import replace
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

from tierweave.communication.collectives.moe_routing import bind_deep_ep as _bind_deep_ep


def cpu_collectives(process_group=None, *, group_spec, **kwargs):
    """Keep real Gloo execution, or the test's single-rank dist substitute."""
    import torch.distributed as dist
    from tierweave.communication import bind_communication

    provider = SimpleNamespace(**{
        name: getattr(dist, name) for name in (
            "group", "get_rank", "all_gather", "all_reduce", "all_to_all_single", "ReduceOp",
        )
    })
    provider.get_backend = lambda group: "gloo"
    provider.get_process_group_ranks = lambda group: group_spec.ranks
    return bind_communication(process_group, group_spec=group_spec, dist_module=provider, **kwargs)


def cpu_deep_ep(buffer, **kwargs):
    """Select declared CPU substitutes while reusing the production adjoints."""
    from tierweave.communication.contracts import CommunicationConditions
    from tierweave.communication.registry import (
        get_communication_implementation, register_communication_implementation,
        resolve_communication_implementation,
    )

    selections = dict(kwargs.pop("implementations", None) or {})
    for operation in ("dispatch", "combine"):
        name = "test_cpu.deep_ep." + operation
        try:
            get_communication_implementation(name)
        except ValueError:
            original = resolve_communication_implementation(operation, "nccl")
            register_communication_implementation(replace(
                original.info, name=name, provider="test.cpu_deep_ep",
                conditions=(CommunicationConditions("nccl", ("cpu",),
                    ("bfloat16", "float32", "float64"), async_modes=(False,)),),
            ), original.execute)
        selections.setdefault(operation, name)

    # The one-rank substitute uses None for the native WORLD convention; its
    # explicit test handle avoids constructing a process group just for math.
    world = patch("torch.distributed.group", SimpleNamespace(WORLD=object())) if buffer.group is None else nullcontext()
    with world, patch("torch.distributed.get_process_group_ranks", return_value=list(kwargs["group_spec"].ranks)):
        return _bind_deep_ep(buffer, implementations=selections, **kwargs)

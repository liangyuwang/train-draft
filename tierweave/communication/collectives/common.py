"""Shared inert declarations used by the PyTorch collective families.

register takes device conditions from the selected PyTorch group backends.
Individual registrations may restrict the backend list and completion modes.
The complete registered records own dtype, reduction, split and layout support.
All ordinary collectives borrow an explicitly bound process group; TP/EP/CP/DP
roles are caller choices, not restrictions on these generic operations.
"""
from __future__ import annotations

from ..backends.torch_distributed import describe_group_backend
from ..contracts import CommunicationConditions, CommunicationImplementation
from ..catalog import register_communication_implementation
from ..comparisons import Trial


DTYPES = ("float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool")
FLOATS = ("float16", "bfloat16", "float32", "float64")


def register(name, operation, execute, *, backends=("nccl", "gloo"), reductions=("none",),
             splits=("equal",), differentiable=False, coalescing=False, async_modes=(False, True),
             default=True, constraints=(), completion=None):
    conditions = tuple(CommunicationConditions(
        backend, describe_group_backend(backend).devices, FLOATS if differentiable else DTYPES,
        reductions=reductions, split_modes=splits, async_modes=async_modes) for backend in backends)
    if completion is None:
        completion = "calling_stream_joined" if async_modes == (False,) else "calling_stream_or_work"
    return register_communication_implementation(CommunicationImplementation(
        name, operation, "torch.distributed", conditions,
        f"tierweave.communication.{operation.removeprefix('differentiable_')}.v1",
        differentiable=differentiable, coalescing_compatible=coalescing,
        constraints=constraints, completion=completion,
        dependencies=("torch>=2.5",)),
        execute, default=default)


def reduction(bound, operation):
    if operation not in ("sum", "max"):
        raise ValueError("Supported reductions are sum and max")
    return bound.dist.ReduceOp.SUM if operation == "sum" else bound.dist.ReduceOp.MAX


def reduction_equations(op, shape, *, receives=None, select_output=None, select_input=None):
    """Reduce whole tensors and independently fold the owner's local contributions."""
    if op not in ("sum", "max"):
        raise ValueError("Supported reductions are sum and max")

    def result(ctx, inputs):
        import torch

        if receives is not None and not receives(ctx):
            return {}
        stacked = torch.stack(inputs)
        value = stacked.sum(0, dtype=ctx.dtype) if op == "sum" else stacked.amax(0)
        if select_output is not None:
            value = select_output(ctx, value)
        return {"output": value}

    def reference(ctx):
        return result(ctx, [ctx.tensor(i, shape(ctx)) for i in range(ctx.size)])

    def formula(ctx):
        if receives is not None and not receives(ctx):
            return {}
        total = None
        for source in range(ctx.size):
            tensor = ctx.tensor(source, shape(ctx))
            if select_input is not None:
                tensor = select_input(ctx, tensor)
            if total is None:
                total = tensor
            else:
                total = total + tensor if op == "sum" else total.maximum(tensor)
        return {"output": total}

    def functional(ctx):
        tensor = ctx.tensor(ctx.rank, shape(ctx))
        return Trial(lambda: result(ctx, ctx.gather(tensor)))

    return reference, formula, functional

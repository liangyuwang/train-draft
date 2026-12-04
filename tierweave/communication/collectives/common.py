"""Shared inert declarations used by the PyTorch collective families.

register supplies correlated NCCL/CUDA and Gloo/CPU conditions by default;
individual registrations may restrict the backend list and completion modes.
The complete registered records own dtype, reduction, split and layout support.
All ordinary collectives borrow an explicitly bound process group; TP/EP/CP/DP
roles are caller choices, not restrictions on these generic operations.
"""
from __future__ import annotations

from ..contracts import CommunicationConditions, CommunicationImplementation
from ..catalog import register_communication_implementation


DTYPES = ("float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool")
FLOATS = ("float16", "bfloat16", "float32", "float64")


def register(name, operation, execute, *, backends=("nccl", "gloo"), reductions=("none",),
             splits=("equal",), differentiable=False, coalescing=False, async_modes=(False, True),
             default=True, constraints=(), completion=None):
    conditions = tuple(CommunicationConditions(
        backend, ("cuda",) if backend == "nccl" else ("cpu",), FLOATS if differentiable else DTYPES,
        reductions=reductions, split_modes=splits, async_modes=async_modes) for backend in backends)
    if completion is None:
        completion = "calling_stream_joined" if async_modes == (False,) else "calling_stream_or_work"
    register_communication_implementation(CommunicationImplementation(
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

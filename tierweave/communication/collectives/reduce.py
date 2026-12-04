"""Reduce implementations: only the destination has a defined reduction result.

Implementation index (backend/device):
    torch_reduce   NCCL/CUDA or Gloo/CPU; sum/max; sync or async.

Detailed conditions are registered below using the shared common.py defaults.
"""
from .common import reduction, register


def reduce(bound, tensor, *, dst, op="sum", async_op=False):
    return bound.dist.reduce(tensor, dst=dst, op=reduction(bound, op), group=bound.group, async_op=async_op)


register("torch_reduce", "reduce", reduce, reductions=("sum", "max"), coalescing=True,
         constraints=("Only the destination rank has a defined reduced result.",))

"""All-reduce implementations: every rank receives the reduction result.

Implementation index (backend/device):
    torch_all_reduce   NCCL/CUDA or Gloo/CPU; sum/max; sync or async.

Detailed conditions are registered below using the shared common.py defaults.
"""
from .common import reduction, register


def all_reduce(bound, tensor, *, op="sum", async_op=False):
    return bound.dist.all_reduce(tensor, op=reduction(bound, op), group=bound.group, async_op=async_op)


register("torch_all_reduce", "all_reduce", all_reduce, reductions=("sum", "max"), coalescing=True)

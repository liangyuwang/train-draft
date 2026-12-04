"""Barrier implementations: synchronize the participating group.

Implementation index (backend/device):
    torch_barrier   NCCL/CUDA or Gloo/CPU; sync or async group barrier.

No tensor payload is supplied. Detailed conditions are registered below using
the shared common.py defaults.
"""
from .common import register


def barrier(bound, *, async_op=False):
    return bound.dist.barrier(group=bound.group, async_op=async_op)


register("torch_barrier", "barrier", barrier)

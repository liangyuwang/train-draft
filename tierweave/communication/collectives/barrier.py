"""Barrier implementations: synchronize the participating group."""
from .common import register


def barrier(bound, *, async_op=False):
    return bound.dist.barrier(group=bound.group, async_op=async_op)


register("torch_barrier", "barrier", barrier)

"""Root broadcast semantics, including explicit asynchronous completion."""
from .common import register


def broadcast(bound, tensor, *, src, async_op=False):
    return bound.dist.broadcast(tensor, src=src, group=bound.group, async_op=async_op)


register("torch_broadcast", "broadcast", broadcast, coalescing=True)

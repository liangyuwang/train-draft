"""Barrier implementations: synchronize the participating group.

Implementation index (backend/device):
    torch_barrier   NCCL/CUDA or Gloo/CPU; sync or async group barrier.

No tensor payload is supplied. Detailed conditions are registered below using
the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison
from .common import register


def barrier(bound, *, async_op=False):
    return bound.dist.barrier(group=bound.group, async_op=async_op)


register("torch_barrier", "barrier", barrier)


@comparison("barrier", async_op=False)
def _barrier_inputs(*, async_op):
    # Synchronization has a completion contract and no numerical observable.
    def prepare(ctx):
        def run():
            ctx.wait(ctx.bound.barrier(async_op=async_op))
            return {}

        return Trial(run)

    def functional(ctx):
        import torch.distributed as dist

        def run():
            ctx.wait(dist.barrier(group=ctx.group, async_op=async_op))
            return {}

        return Trial(run)

    return Plan(lambda ctx: {}, lambda ctx: {}, prepare, functional, async_op=async_op, has_payload=False)

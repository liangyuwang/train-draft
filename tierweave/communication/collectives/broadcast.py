"""Root broadcast semantics, including explicit asynchronous completion.

Implementation index (backend/device):
    torch_broadcast   NCCL/CUDA or Gloo/CPU; sync or async.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import register


def broadcast(bound, tensor, *, src, async_op=False):
    return bound.dist.broadcast(tensor, src=src, group=bound.group, async_op=async_op)


TORCH_BROADCAST = register("torch_broadcast", "broadcast", broadcast, coalescing=True)


@comparison("broadcast", rows=8, columns=16, dtype="float32", root=0, async_op=False)
def _broadcast_inputs(*, rows, columns, dtype, root, async_op):
    shape = (rows, columns)

    def reference(ctx):
        return {"output": ctx.tensor(root, shape)}

    def formula(ctx):
        return {"output": [ctx.tensor(i, shape) for i in range(ctx.size)][root]}

    def functional(ctx):
        tensor = ctx.tensor(ctx.rank, shape)
        return Trial(lambda: {"output": ctx.gather(tensor)[root]})

    def prepare(ctx):
        tensor = ctx.inplace(shape)
        source = ctx.spec.ranks[root]

        def run():
            ctx.wait(ctx.bound.broadcast(tensor, src=source, async_op=async_op))
            return {"output": tensor}

        return Trial(run)

    metrics = payload_metrics(rows * columns, "Broadcast tensor")
    return Plan(reference, formula, prepare, functional, async_op=async_op,
                metrics=metrics)

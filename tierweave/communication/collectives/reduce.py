"""Reduce implementations: only the destination has a defined reduction result.

Implementation index (backend/device):
    torch_reduce   NCCL/CUDA or Gloo/CPU; sum/max; sync or async.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import reduction, reduction_equations, register


def reduce(bound, tensor, *, dst, op="sum", async_op=False):
    return bound.dist.reduce(tensor, dst=dst, op=reduction(bound, op), group=bound.group, async_op=async_op)


register("torch_reduce", "reduce", reduce, reductions=("sum", "max"), coalescing=True,
         constraints=("Only the destination rank has a defined reduced result.",))


@comparison("reduce", rows=8, columns=16, dtype="float32", root=0, reduction="sum", async_op=False)
def _reduce_inputs(*, rows, columns, dtype, root, reduction, async_op):
    reference, formula, functional = reduction_equations(rows, columns, reduction, root=root)

    def prepare(ctx):
        tensor = ctx.inplace((rows, columns))
        destination = ctx.spec.ranks[root]

        def run():
            ctx.wait(ctx.bound.reduce(tensor, dst=destination, op=reduction, async_op=async_op))
            return {"output": tensor} if ctx.rank == root else {}

        return Trial(run)

    metrics = payload_metrics(rows * columns, "Reduction input tensor")
    return Plan(reference, formula, prepare, functional, reduction=reduction, async_op=async_op,
                metrics=metrics)

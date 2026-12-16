"""All-reduce implementations: every rank receives the reduction result.

Implementation index (backend/device):
    torch_all_reduce   NCCL/CUDA or Gloo/CPU; sum/max; sync or async.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import reduction, reduction_equations, register


def all_reduce(bound, tensor, *, op="sum", async_op=False):
    return bound.dist.all_reduce(tensor, op=reduction(bound, op), group=bound.group, async_op=async_op)


TORCH_ALL_REDUCE = register("torch_all_reduce", "all_reduce", all_reduce, reductions=("sum", "max"), coalescing=True)


@comparison("all_reduce", rows=8, columns=16, dtype="float32", reduction="sum", async_op=False)
def _all_reduce_inputs(*, rows, columns, dtype, reduction, async_op):
    shape = (rows, columns)
    reference, formula, functional = reduction_equations(reduction, lambda ctx: shape)

    def prepare(ctx):
        tensor = ctx.inplace(shape)

        def run():
            ctx.wait(ctx.bound.all_reduce(tensor, op=reduction, async_op=async_op))
            return {"output": tensor}

        return Trial(run)

    metrics = payload_metrics(rows * columns, "Reduced tensor", bus_steps=2)
    return Plan(reference, formula, prepare, functional, reduction=reduction, async_op=async_op,
                metrics=metrics)

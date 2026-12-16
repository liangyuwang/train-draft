"""Equal rank-ordered reduce-scatter; explicit all-reduce/slice reference variant.

Implementation index (backend/device):
    torch_reduce_scatter     NCCL/CUDA; sum/max; sync or async.
    torch_all_reduce_slice   NCCL/CUDA or Gloo/CPU; sum/max; sync only;
                             explicit all-reduce followed by a local slice.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import reduction, reduction_equations, register


def reduce_scatter(bound, output, input, *, op="sum", async_op=False):
    return bound.dist.reduce_scatter_tensor(output, input, op=reduction(bound, op),
                                           group=bound.group, async_op=async_op)


def all_reduce_slice(bound, output, input, *, op="sum", async_op=False):
    if async_op:
        raise ValueError("torch_all_reduce_slice requires async_op=False and joins the calling stream")
    reduced = input.clone()
    bound.dist.all_reduce(reduced, op=reduction(bound, op), group=bound.group)
    output.copy_(reduced.narrow(0, bound.local_rank * output.shape[0], output.shape[0]))


register("torch_reduce_scatter", "reduce_scatter", reduce_scatter, backends=("nccl",), reductions=("sum", "max"))
register("torch_all_reduce_slice", "reduce_scatter", all_reduce_slice, reductions=("sum", "max"),
         async_modes=(False,), default=False,
         constraints=("Explicit all-reduce followed by group-local rank slice; allocates an input-sized clone.",))


@comparison("reduce_scatter", rows=8, columns=16, dtype="float32", reduction="sum", async_op=False)
def _reduce_scatter_inputs(*, rows, columns, dtype, reduction, async_op):
    def input_shape(ctx):
        return rows * ctx.size, columns

    # Check slicing after the full reduction against reducing only the local rows.
    reference, formula, functional = reduction_equations(
        reduction, input_shape, select_output=lambda ctx, value: value.chunk(ctx.size)[ctx.rank],
        select_input=lambda ctx, value: value.narrow(0, ctx.rank * rows, rows),
    )

    def prepare(ctx):
        tensor = ctx.tensor(ctx.rank, input_shape(ctx))
        output = ctx.output((rows, columns))

        def run():
            ctx.wait(ctx.bound.reduce_scatter_tensor(output, tensor, op=reduction, async_op=async_op))
            return {"output": output}

        return Trial(run)

    metrics = payload_metrics(rows * columns, "Full reduction input tensor", per_peer=True, bus_steps=1)
    return Plan(reference, formula, prepare, functional, reduction=reduction, async_op=async_op,
                metrics=metrics)

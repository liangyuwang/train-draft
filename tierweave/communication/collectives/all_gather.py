"""Rank-ordered all-gather; explicit list-to-tensor variant is separately named.

Implementation index (backend/device):
    torch_all_gather                  NCCL/CUDA or Gloo/CPU; sync or async.
    torch_all_gather_into_tensor      NCCL/CUDA; sync or async.
    torch_all_gather_concat           NCCL/CUDA or Gloo/CPU; sync only;
                                     explicit list-gather into output chunks.
    torch_differentiable_all_gather   NCCL/CUDA; sync only; autograd pair.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import register


def all_gather(bound, outputs, input, *, async_op=False):
    return bound.dist.all_gather(outputs, input, group=bound.group, async_op=async_op)


def into_tensor(bound, output, input, *, async_op=False):
    return bound.dist.all_gather_into_tensor(output, input, group=bound.group, async_op=async_op)


def concatenate(bound, output, input, *, async_op=False):
    if async_op:
        raise ValueError("torch_all_gather_concat requires async_op=False and joins the calling stream")
    pieces = list(output.chunk(bound.group_spec.size, dim=0))
    bound.dist.all_gather(pieces, input, group=bound.group)


def differentiable(bound, input):
    from torch.distributed.nn.functional import all_gather
    return all_gather(input, group=bound.group)


register("torch_all_gather", "all_gather", all_gather)
register("torch_all_gather_into_tensor", "all_gather_into_tensor", into_tensor, backends=("nccl",))
register("torch_all_gather_concat", "all_gather_into_tensor", concatenate, default=False,
         async_modes=(False,), constraints=("Explicit rank-ordered list all-gather into output chunks.",))
register("torch_differentiable_all_gather", "differentiable_all_gather", differentiable,
         backends=("nccl",), differentiable=True, async_modes=(False,),
         constraints=("Backward uses PyTorch functional reduce-scatter; Gloo subgroup fallback is not declared.",))


def _gather_plan(rows, columns, *, async_op=False, joined=False, backward=False):
    shape = (rows, columns)

    def cotangent(ctx, rank):
        return ctx.tensor(rank, (ctx.size * rows, columns), stream=1)

    def reference(ctx):
        import torch

        result = {"output": torch.cat([ctx.tensor(i, shape) for i in range(ctx.size)])}
        if backward:
            # Every receiver contributes the slice belonging to the original sender.
            parts = [cotangent(ctx, i).chunk(ctx.size)[ctx.rank] for i in range(ctx.size)]
            result["input_gradient"] = torch.stack(parts).sum(0)
        return result

    def formula(ctx):
        import torch

        result = {"output": torch.stack([ctx.tensor(i, shape) for i in range(ctx.size)]).flatten(0, 1)}
        if backward:
            result["input_gradient"] = sum(cotangent(ctx, i).narrow(0, ctx.rank * rows, rows)
                                           for i in range(ctx.size))
        return result

    def list_trial(ctx, run):
        import torch

        def observe(sample):
            pieces, gradient = sample
            # Check the list before concatenation can hide an incorrectly sized or promoted piece.
            if len(pieces) != ctx.size or any(
                    part.shape != shape or part.dtype != ctx.dtype or part.device != ctx.device for part in pieces):
                raise ValueError("Gather requires one matching tensor per rank")
            result = {"output": torch.cat(pieces)}
            if backward:
                result["input_gradient"] = gradient
            return result

        return Trial(run, observe=observe)

    def functional(ctx):
        import torch

        source = ctx.tensor(ctx.rank, shape)
        if joined:
            return Trial(lambda: {"output": torch.cat(ctx.gather(source))})
        if backward:
            gradient = cotangent(ctx, ctx.rank)

        def run():
            pieces = ctx.gather(source)
            grad = None
            if backward:
                received = ctx.gather(gradient)
                grad = sum(value.narrow(0, ctx.rank * rows, rows) for value in received)
            return pieces, grad

        return list_trial(ctx, run)

    def prepare(ctx):
        import torch

        source = ctx.tensor(ctx.rank, shape)
        if joined:
            destination = ctx.output((ctx.size * rows, columns))

            def run_tensor():
                ctx.wait(ctx.bound.all_gather_into_tensor(destination, source, async_op=async_op))
                return {"output": destination}

            return Trial(run_tensor)

        if backward:
            source.requires_grad_()
            gradients = cotangent(ctx, ctx.rank).chunk(ctx.size)

            def run_pair():
                outputs = ctx.bound.differentiable_all_gather(source)
                grad, = torch.autograd.grad(outputs, source, grad_outputs=gradients)
                return outputs, grad

            return list_trial(ctx, run_pair)
        outputs = [ctx.output(shape) for _ in range(ctx.size)]

        def run_list():
            ctx.wait(ctx.bound.all_gather(outputs, source, async_op=async_op))
            return outputs, None

        return list_trial(ctx, run_list)

    metrics = payload_metrics(rows * columns * (2 if backward else 1),
                              "Gathered tensor and its adjoint" if backward else "Gathered tensor",
                              per_peer=True, bus_steps=1)
    return Plan(reference, formula, prepare, async_op=async_op, functional=functional,
                metrics=metrics)


@comparison("all_gather", rows=8, columns=16, dtype="float32", async_op=False)
def _list_inputs(*, rows, columns, dtype, async_op):
    return _gather_plan(rows, columns, async_op=async_op)


@comparison("all_gather_into_tensor", rows=8, columns=16, dtype="float32", async_op=False)
def _tensor_inputs(*, rows, columns, dtype, async_op):
    return _gather_plan(rows, columns, async_op=async_op, joined=True)


@comparison("differentiable_all_gather", rows=8, columns=16, dtype="float32")
def _pair_inputs(*, rows, columns, dtype):
    return _gather_plan(rows, columns, backward=True)

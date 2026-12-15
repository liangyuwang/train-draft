"""Rank-ordered equal and variable-split exchanges and their autograd variant.

Implementation index (backend/device):
    torch_all_to_all                  NCCL/CUDA or Gloo/CPU; sync or async.
    torch_differentiable_all_to_all   NCCL/CUDA or Gloo/CPU; sync only;
                                     autograd pair with inverse splits.

Both accept equal or variable splits. Detailed conditions are registered below
using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison
from .common import register


def all_to_all(bound, output, input, *, output_split_sizes=None, input_split_sizes=None, async_op=False):
    return bound.dist.all_to_all_single(output, input, output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes, group=bound.group, async_op=async_op)


def differentiable(bound, output, input, *, output_split_sizes=None, input_split_sizes=None):
    from torch.distributed.nn.functional import all_to_all_single
    return all_to_all_single(output, input, output_split_sizes=output_split_sizes,
        input_split_sizes=input_split_sizes, group=bound.group)


register("torch_all_to_all", "all_to_all", all_to_all, splits=("equal", "variable"))
register("torch_differentiable_all_to_all", "differentiable_all_to_all", differentiable,
         differentiable=True, splits=("equal", "variable"), async_modes=(False,),
         constraints=("Backward uses the same PyTorch functional provider and inverse split vectors.",))


def _split_matrix(size, rows, split_mode):
    """Index by sender then receiver. A chain leaves different totals at its two ends."""
    counts = [[rows] * size for _ in range(size)]
    if split_mode == "variable":
        for sender in range(size - 1):
            counts[sender][sender] -= 1
            counts[sender][sender + 1] += 1
    elif split_mode != "equal":
        raise ValueError("split_mode must be equal or variable")
    return counts


def _exchange_plan(rows, columns, split_mode, *, async_op=False, backward=False):
    variable = split_mode == "variable"

    def source(ctx, rank):
        return ctx.tensor(rank, (ctx.size * rows, columns))

    def cotangent(ctx, rank):
        # The gather-based transport requires one common capacity. Inverse routing ignores the padding.
        return ctx.tensor(rank, (ctx.size * rows + int(variable), columns), stream=1)

    def route(rank, payloads, splits):
        import torch

        return torch.cat([data[:sum(counts)].split(counts)[rank]
                          for data, counts in zip(payloads, splits, strict=True)])

    def reference(ctx):
        sends = _split_matrix(ctx.size, rows, split_mode)
        result = {"output": route(ctx.rank, [source(ctx, i) for i in range(ctx.size)], sends)}
        if backward:
            gradients = [cotangent(ctx, i) for i in range(ctx.size)]
            result["input_gradient"] = route(ctx.rank, gradients, zip(*sends))
        return result

    def formula(ctx):
        import torch

        # Rebuild receive intervals directly. Each receiver gets one extra row
        # from its predecessor and passes on one of its own unless it is last.
        def received(receiver, sender):
            extra = sender + 1 == receiver
            donated = sender == receiver and sender + 1 < ctx.size
            return rows + (int(extra) - int(donated) if variable else 0)

        outputs, gradients = [], []
        for peer in range(ctx.size):
            offset = ctx.rank * rows - int(variable and peer + 1 == ctx.rank)
            outputs.append(source(ctx, peer).narrow(0, offset, received(ctx.rank, peer)))
            if backward:
                start = sum(received(peer, i) for i in range(ctx.rank))
                gradients.append(cotangent(ctx, peer).narrow(0, start, received(peer, ctx.rank)))
        result = {"output": torch.cat(outputs)}
        if backward:
            result["input_gradient"] = torch.cat(gradients)
        return result

    def functional(ctx):
        sends = _split_matrix(ctx.size, rows, split_mode)
        receives = tuple(zip(*sends))
        payload = source(ctx, ctx.rank)
        if backward:
            gradient = cotangent(ctx, ctx.rank)

        def run():
            result = {"output": route(ctx.rank, ctx.gather(payload), sends)}
            if backward:
                result["input_gradient"] = route(ctx.rank, ctx.gather(gradient), receives)
            return result

        return Trial(run)

    def prepare(ctx):
        import torch

        sends = _split_matrix(ctx.size, rows, split_mode)
        receives = [counts[ctx.rank] for counts in sends]
        payload = source(ctx, ctx.rank)
        output = ctx.output((sum(receives), columns))
        options = dict(input_split_sizes=sends[ctx.rank], output_split_sizes=receives) if variable else {}
        if backward:
            payload.requires_grad_()
            gradient = cotangent(ctx, ctx.rank)[:sum(receives)]

            def run_pair():
                value = ctx.bound.differentiable_all_to_all_single(output.detach(), payload, **options)
                grad, = torch.autograd.grad(value, payload, grad_outputs=gradient)
                return {"output": value, "input_gradient": grad}

            return Trial(run_pair)

        def run():
            ctx.wait(ctx.bound.all_to_all_single(output, payload, async_op=async_op, **options))
            return {"output": output}

        return Trial(run)

    return Plan(reference, formula, prepare, async_op=async_op, split_mode=split_mode, functional=functional)


@comparison("all_to_all", rows=8, columns=16, dtype="float32", split_mode="equal", async_op=False)
def _exchange_inputs(*, rows, columns, dtype, split_mode, async_op):
    return _exchange_plan(rows, columns, split_mode, async_op=async_op)


@comparison("differentiable_all_to_all", rows=8, columns=16, dtype="float32", split_mode="equal")
def _pair_inputs(*, rows, columns, dtype, split_mode):
    return _exchange_plan(rows, columns, split_mode, backward=True)

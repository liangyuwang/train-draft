"""Rank-ordered equal and variable-split exchanges and their autograd variant.

Implementation index (backend/device):
    torch_all_to_all                  NCCL/CUDA or Gloo/CPU; sync or async.
    torch_differentiable_all_to_all   NCCL/CUDA or Gloo/CPU; sync only;
                                     autograd pair with inverse splits.

Both accept equal or variable splits. Detailed conditions are registered below
using the shared common.py defaults.
"""
from ..comparisons import Plan, Trial, comparison, payload_metrics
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
    elif split_mode == "skewed":
        for counts_by_peer in counts:
            for peer in range(1, size):
                counts_by_peer[peer] = rows // 2
                counts_by_peer[0] += rows - rows // 2
    elif split_mode == "empty_source":
        counts[0], counts[-1] = [2 * rows] * size, [0] * size
    elif split_mode == "empty_destination":
        for counts_by_peer in counts:
            counts_by_peer[0], counts_by_peer[-1] = 2 * rows, 0
    return counts


def _exchange_plan(rows, columns, split_mode, *, async_op=False, backward=False):
    if split_mode not in ("equal", "variable", "skewed", "empty_source", "empty_destination"):
        raise ValueError("Unknown all-to-all split_mode")
    variable = split_mode != "equal"

    def data(ctx, rank, splits, stream=0):
        return ctx.tensor(rank, (sum(splits[rank]), columns), stream=stream)

    def route(rank, payloads, splits):
        import torch

        return torch.cat([data[:sum(counts)].split(counts)[rank]
                          for data, counts in zip(payloads, splits, strict=True)])

    def reference(ctx):
        sends = _split_matrix(ctx.size, rows, split_mode)
        result = {"output": route(ctx.rank, [data(ctx, i, sends) for i in range(ctx.size)], sends)}
        if backward:
            receives = tuple(zip(*sends))
            gradients = [data(ctx, i, receives, 1) for i in range(ctx.size)]
            result["input_gradient"] = route(ctx.rank, gradients, receives)
        return result

    def formula(ctx):
        import torch

        # Derive each interval independently of the split vectors passed to the provider.
        def received(receiver, sender):
            if split_mode == "variable":
                return rows + (sender + 1 == receiver) - (sender == receiver < ctx.size - 1)
            if split_mode == "skewed":
                return rows // 2 if receiver else ctx.size * rows - (ctx.size - 1) * (rows // 2)
            if split_mode in ("empty_source", "empty_destination"):
                index = sender if split_mode == "empty_source" else receiver
                return rows * (1 + (index == 0) - (index == ctx.size - 1))
            return rows

        outputs, gradients = [], []
        for peer in range(ctx.size):
            counts = [received(i, peer) for i in range(ctx.size)]
            source = ctx.tensor(peer, (sum(counts), columns))
            outputs.append(source.narrow(0, sum(counts[:ctx.rank]), counts[ctx.rank]))
            if backward:
                counts = [received(peer, i) for i in range(ctx.size)]
                gradient = ctx.tensor(peer, (sum(counts), columns), stream=1)
                gradients.append(gradient.narrow(0, sum(counts[:ctx.rank]), counts[ctx.rank]))
        result = {"output": torch.cat(outputs)}
        if backward:
            result["input_gradient"] = torch.cat(gradients)
        return result

    def functional(ctx):
        sends = _split_matrix(ctx.size, rows, split_mode)
        receives = tuple(zip(*sends))

        def padded(splits, stream):
            # Only the all-gather baseline needs uniform transfer sizes.
            import torch.nn.functional as F

            tensor = data(ctx, ctx.rank, splits, stream)
            extra = max(map(sum, splits)) - tensor.shape[0]
            return F.pad(tensor, (0, 0, 0, extra)) if extra else tensor

        payload = padded(sends, 0)
        if backward:
            gradient = padded(receives, 1)

        def run():
            result = {"output": route(ctx.rank, ctx.gather(payload), sends)}
            if backward:
                result["input_gradient"] = route(ctx.rank, ctx.gather(gradient), receives)
            return result

        return Trial(run)

    def prepare(ctx):
        import torch

        sends = _split_matrix(ctx.size, rows, split_mode)
        receives = tuple(zip(*sends))
        payload = data(ctx, ctx.rank, sends)
        output = ctx.output((sum(receives[ctx.rank]), columns))
        options = dict(input_split_sizes=sends[ctx.rank], output_split_sizes=list(receives[ctx.rank])) if variable else {}
        if backward:
            payload.requires_grad_()
            gradient = data(ctx, ctx.rank, receives, 1)

            def run_pair():
                value = ctx.bound.differentiable_all_to_all_single(output.detach(), payload, **options)
                grad, = torch.autograd.grad(value, payload, grad_outputs=gradient)
                return {"output": value, "input_gradient": grad}

            return Trial(run_pair)

        def run():
            ctx.wait(ctx.bound.all_to_all_single(output, payload, async_op=async_op, **options))
            return {"output": output}

        return Trial(run)

    metrics = payload_metrics(rows * columns * (2 if backward else 1),
                              "Mean send and adjoint including self" if backward else "Mean send including self",
                              per_peer=True, bus_steps=0 if variable else 1)
    return Plan(reference, formula, prepare, async_op=async_op, split_mode="variable" if variable else "equal",
                functional=functional, metrics=metrics)


@comparison("all_to_all", rows=8, columns=16, dtype="float32", split_mode="equal", async_op=False)
def _exchange_inputs(*, rows, columns, dtype, split_mode, async_op):
    return _exchange_plan(rows, columns, split_mode, async_op=async_op)


@comparison("differentiable_all_to_all", rows=8, columns=16, dtype="float32", split_mode="equal")
def _pair_inputs(*, rows, columns, dtype, split_mode):
    return _exchange_plan(rows, columns, split_mode, backward=True)

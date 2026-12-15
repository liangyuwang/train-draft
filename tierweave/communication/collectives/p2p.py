"""Point-to-point implementations with explicit global peers and posting order.

Implementation index (backend/device):
    torch_p2p   NCCL/CUDA or Gloo/CPU; async; per-transfer or aggregate Work.

Detailed conditions are registered below using the shared common.py defaults.
"""
from ...core.communication import P2PTransfer
from ...core.graph import wait_for_works
from ..comparisons import Plan, Trial, comparison, payload_metrics
from .common import register


def batch_p2p(bound, transfers):
    operations = []
    for item in transfers:
        if item.direction not in ("send", "recv"):
            raise ValueError("P2P direction must be send or recv")
        operation = bound.dist.isend if item.direction == "send" else bound.dist.irecv
        operations.append(bound.dist.P2POp(operation, item.tensor, item.peer, group=bound.group))
    return tuple(bound.dist.batch_isend_irecv(operations))


register("torch_p2p", "p2p", batch_p2p, async_modes=(True,), completion="work_sequence",
         constraints=("Peers are global ranks; caller supplies a globally matched posting order and joins every returned Work.",))


@comparison("p2p", rows=8, columns=16, dtype="float32")
def _p2p_inputs(*, rows, columns, dtype):
    shape = (rows, columns)

    def reference(ctx):
        return {"output": ctx.tensor((ctx.rank - 1) % ctx.size, shape)}

    def formula(ctx):
        sender, = (i for i in range(ctx.size) if (i + 1) % ctx.size == ctx.rank)
        return {"output": ctx.tensor(sender, shape)}

    def functional(ctx):
        tensor = ctx.tensor(ctx.rank, shape)
        return Trial(lambda: {"output": ctx.gather(tensor)[ctx.rank - 1]})

    def prepare(ctx):
        outgoing = ctx.tensor(ctx.rank, shape)
        incoming = ctx.output(shape)
        ranks = ctx.spec.ranks
        transfers = (P2PTransfer("send", outgoing, ranks[(ctx.rank + 1) % ctx.size]),
                     P2PTransfer("recv", incoming, ranks[ctx.rank - 1]))

        def run():
            works = ctx.bound.batch_p2p(transfers)
            if not works:
                raise RuntimeError("P2P batch returned no completion handles")
            wait_for_works(works)
            return {"output": incoming}

        return Trial(run)

    metrics = payload_metrics(rows * columns, "Outgoing tensor")
    return Plan(reference, formula, prepare, functional, async_op=True,
                metrics=metrics)

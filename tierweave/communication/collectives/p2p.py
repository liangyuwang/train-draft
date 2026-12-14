"""Point-to-point implementations with explicit global peers and posting order.

Implementation index (backend/device):
    torch_p2p   NCCL/CUDA or Gloo/CPU; async; per-transfer or aggregate Work.

Detailed conditions are registered below using the shared common.py defaults.
"""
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

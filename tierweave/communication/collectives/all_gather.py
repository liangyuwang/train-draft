"""Rank-ordered all-gather; explicit list-to-tensor variant is separately named.

Implementation index (backend/device):
    torch_all_gather                  NCCL/CUDA or Gloo/CPU; sync or async.
    torch_all_gather_into_tensor      NCCL/CUDA; sync or async.
    torch_all_gather_concat           NCCL/CUDA or Gloo/CPU; sync only;
                                     explicit list-gather into output chunks.
    torch_differentiable_all_gather   NCCL/CUDA; sync only; autograd pair.

Detailed conditions are registered below using the shared common.py defaults.
"""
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

"""Rank-ordered equal and variable-split exchanges and their autograd variant.

Implementation index (backend/device):
    torch_all_to_all                  NCCL/CUDA or Gloo/CPU; sync or async.
    torch_differentiable_all_to_all   NCCL/CUDA or Gloo/CPU; sync only;
                                     autograd pair with inverse splits.

Both accept equal or variable splits. Detailed conditions are registered below
using the shared common.py defaults.
"""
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

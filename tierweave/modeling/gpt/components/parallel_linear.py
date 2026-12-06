"""TP projection execution over TierWeave-owned local parameter storage.

Entry points:
    make_tensor_parallel_reductions prepares replicated-token native adjoints.
    make_torch_parallel_linears prepares official QKV and output projections.
ColwiseParallel/RowwiseParallel own distributed linear semantics; public
PrepareModuleInput/Output provide synchronous layout redistribution and its
autograd. Native replicated-token projections reuse bound communication for the
input-gradient SUM and output SUM, preserving independent parameter shards.

Registered parameters remain ordinary local tensors. Each invocation creates
differentiable DTensor views over the currently injected weights, without
retaining a weight lease or caching graph-connected tensors. Official hooks are
installed once using temporary meta parameters; no full weight is allocated.

The QKV execution tensor uses rank-major rows [Q0,K0,V0,Q1,K1,V1,...]. This is
only an execution coordinate system: each local result is consumed immediately
as [Q_local,K_local,V_local]. Canonical checkpoint/optimizer coordinates remain
the three disjoint ranges declared by the attention component. No packing,
permutation kernel or change of optimizer units is needed.
"""
from __future__ import annotations

from typing import Any

from ....core.communication import GroupSpec


def make_tensor_parallel_reductions(communication: Any, size: int) -> tuple[Any, Any]:
    """Prepare input-copy/output-SUM adjoints for replicated TP token tensors.

    Callers supply the same output cotangent on every rank. Input gradients sum
    disjoint projection contributions; output gradients pass through unchanged.
    The supplied binding owns collective selection and completion.
    """
    import torch
    from torch.autograd.function import once_differentiable

    class CopyToTensorParallel(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return value.view_as(value)

        @staticmethod
        @once_differentiable
        def backward(ctx, gradient):
            output = gradient.clone()
            if size > 1:
                communication.all_reduce(output)
            return output

    class ReduceTensorParallel(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            output = value.clone()
            if size > 1:
                communication.all_reduce(output)
            return output

        @staticmethod
        @once_differentiable
        def backward(ctx, gradient):
            return gradient

    return CopyToTensorParallel.apply, ReduceTensorParallel.apply


def make_torch_parallel_linears(
    hidden_size: int,
    local_width: int,
    bias: bool,
    group: GroupSpec,
    process_group: Any,
    sequence_parallel: bool,
) -> tuple[Any, Any]:
    """Return local-storage QKV/O projections using an existing native TP group.

    Output-projection bias stays registered but is intentionally excluded from
    its linear operation. The attention caller adds it after redistribution,
    preserving SP's token-local bias-gradient contribution and replica SUM.

    Construction respects the caller's default device, including ``meta``;
    the DeviceMesh borrows the supplied process group. PyTorch >=2.5 supplies
    the public ``DeviceMesh.from_group`` and TP style APIs used here.
    """
    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.nn import functional as F
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
    from torch.distributed.tensor.parallel import (
        ColwiseParallel, PrepareModuleInput, PrepareModuleOutput,
        RowwiseParallel, parallelize_module,
    )

    if local_width * group.size != hidden_size:
        raise ValueError("TP projection width must exactly partition the hidden dimension")
    handle = dist.group.WORLD if process_group is None else process_group
    mesh = DeviceMesh.from_group(
        handle, "cuda" if dist.get_backend(handle) == "nccl" else "cpu",
        mesh=list(group.ranks), mesh_dim_names=("tp",),
    )

    class LocalStorageLinear(nn.Linear):
        def forward(self, value):
            # from_local can silently move storage to the mesh device. Reject
            # that before wrapping: leases must already contain local weights
            # on the runtime input device, including the externally added bias.
            for name, parameter in (("weight", self.weight), ("bias", self.bias)):
                if parameter is None and name == "bias":
                    continue
                if not isinstance(parameter, torch.Tensor) or isinstance(parameter, DTensor):
                    raise ValueError(f"Official TP {name} must be an ordinary local Tensor")
                if parameter.is_meta or parameter.device != value.device:
                    raise ValueError(
                        f"Official TP {name} must be materialized on the input device; "
                        "implicit parameter device copies are not supported"
                    )
            weight = DTensor.from_local(
                self.weight, mesh, self._weight_placements, run_check=False,
                shape=self._global_weight_shape, stride=self._global_weight_stride,
            )
            projected_bias = None
            if self._include_bias and self.bias is not None:
                projected_bias = DTensor.from_local(
                    self.bias, mesh, (Shard(0),), run_check=False,
                    shape=self._global_bias_shape, stride=(1,),
                )
            return F.linear(value, weight, projected_bias)

    def prepare(axis: int, global_in: int, global_out: int, local_in: int, local_out: int):
        # Only the official styles see global-shaped parameters, all on meta.
        # Replacing them with fresh local parameters also preserves ordinary
        # Linear initialization under the caller's device/dtype context.
        module = LocalStorageLinear(global_in, global_out, bias=bias, device="meta")
        module._weight_placements = (Shard(axis),)
        module._global_weight_shape = torch.Size((global_out, global_in))
        module._global_weight_stride = (global_in, 1)
        module._global_bias_shape = torch.Size((global_out,))
        module._include_bias = axis == 0
        if axis == 0:
            if sequence_parallel:
                parallelize_module(module, mesh, PrepareModuleInput(
                    input_layouts=Shard(1), desired_input_layouts=Replicate(),
                    use_local_output=False,
                ))
            parallelize_module(module, mesh, ColwiseParallel())
        else:
            # Retain the partial until PrepareModuleOutput. Its public
            # redistribute uses async_op=False, so both forward and backward
            # join communication to the current stream before returning.
            # Calling AsyncCollectiveTensor.wait() after to_local would detach
            # the differentiable wrapper on some supported PyTorch versions.
            parallelize_module(module, mesh, RowwiseParallel(
                output_layouts=Partial(), use_local_output=False,
            ))
            parallelize_module(module, mesh, PrepareModuleOutput(
                output_layouts=Partial(),
                desired_output_layouts=Shard(1) if sequence_parallel else Replicate(),
                use_local_output=True,
            ))
        module.in_features = local_in
        module.out_features = local_out
        module.weight = nn.Parameter(torch.empty((local_out, local_in)))
        if bias:
            module.bias = nn.Parameter(torch.empty(local_out))
        module.reset_parameters()
        return module

    return (prepare(0, hidden_size, 3 * hidden_size, hidden_size, 3 * local_width),
            prepare(1, hidden_size, hidden_size, local_width, hidden_size))


__all__ = ("make_tensor_parallel_reductions", "make_torch_parallel_linears")

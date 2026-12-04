"""MoE routing communication; DeepEP implements the expanded routing protocol.

Implementation index (backend/device):
    deep_ep.dispatch   NCCL/CUDA; BF16 payload; calling-stream joined.
    deep_ep.combine    NCCL/CUDA; BF16 payload; calling-stream joined.

Navigation: dispatch sends tokens to experts; combine returns expert results to
token owners. They have distinct operation/semantic IDs within this paired
protocol, and alternative implementations must preserve each operation's math.
bind_deep_ep prepares immutable selections and first-order autograd adjoints;
BoundDeepEPRouting checks the borrowed buffer before each use. Router scoring,
expert GEMMs and fused compute/communication kernels belong to modeling.
Registrations below own detailed conditions. No dependency is installed or
vendored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ...core.communication import GroupSpec
from ..contracts import CommunicationConditions, CommunicationImplementation
from ..catalog import register_communication_implementation, resolve_registered_implementation


_SYNCHRONOUS = {"async_with_compute_stream": False, "allocate_on_comm_stream": False,
                "defer_epilogue": False}


def _dispatch(bound, tensor, indices=None, gates=None, *, handle=None):
    options = dict(num_experts=bound.num_experts, do_expand=True, do_zero_padding=True, **_SYNCHRONOUS)
    if handle is None:
        return bound.buffer.dispatch(tensor, indices, gates, num_max_tokens_per_rank=bound.max_tokens_per_rank,
                                     expert_alignment=bound.expert_alignment, do_cpu_sync=True, **options)
    return bound.buffer.dispatch(tensor, handle=handle, num_sms=handle.num_sms, **options)


def _combine(bound, tensor, handle, *, gates=None):
    options = {} if gates is None else {"topk_weights": gates}
    return bound.buffer.combine(tensor, handle, **options, **_SYNCHRONOUS)


for _operation, _execute in (("dispatch", _dispatch), ("combine", _combine)):
    register_communication_implementation(CommunicationImplementation(
        name=f"deep_ep.{_operation}", operation=_operation, provider="deep_ep",
        conditions=(CommunicationConditions("nccl", ("cuda",), ("bfloat16",), async_modes=(False,)),),
        semantics=f"tierweave.routing.expanded_{_operation}.v1", differentiable=True,
        completion="calling_stream_joined",
        dependencies=("torch>=2.10", "deep-ep"),
        constraints=("Caller-owned live DeepEP EPBuffer bound to the declared rank group",
                     "Expanded aligned expert routing with BF16 payload and FP32 gate weights",
                     "First-order adjoints only; no deferred epilogue or allocation on communication stream"),
    ), _execute, default=True)


@dataclass(frozen=True)
class BoundDeepEPRouting:
    """Prepared routing recipe; buffer/runtime handles are borrowed, never closed."""

    buffer: Any = field(repr=False, compare=False)
    group: Any = field(repr=False, compare=False)
    _buffer_group: Any = field(repr=False, compare=False)
    runtime: Any = field(repr=False, compare=False)
    group_spec: GroupSpec
    num_experts: int
    max_tokens_per_rank: int
    expert_alignment: int
    _dispatch_registration: Any = field(repr=False, compare=False)
    _combine_registration: Any = field(repr=False, compare=False)
    _dispatch_apply: Any = field(repr=False, compare=False)
    _combine_apply: Any = field(repr=False, compare=False)
    signature: tuple[Any, ...]

    def check(self) -> None:
        if (getattr(self.buffer, "runtime", None) is not self.runtime
                or getattr(self.buffer, "group", None) is not self._buffer_group):
            raise RuntimeError("DeepEP routing buffer was destroyed or rebound")

    def _require(self, registration: Any, tensor: Any) -> None:
        self.check()
        registration.info.require(backend="nccl", device=tensor.device.type,
            dtype=str(tensor.dtype).removeprefix("torch."), group_size=self.group_spec.size,
            layout="contiguous" if tensor.is_contiguous() else "strided", async_op=False)
        if tensor.ndim != 2:
            raise ValueError("Expanded DeepEP routing payload must be a matrix")

    def _dispatch(self, tensor, indices=None, gates=None, *, handle=None):
        self._require(self._dispatch_registration, tensor)
        return self._dispatch_registration.execute(self, tensor, indices, gates, handle=handle)

    def _combine(self, tensor, handle, *, gates=None):
        self._require(self._combine_registration, tensor)
        return self._combine_registration.execute(self, tensor, handle, gates=gates)

    def dispatch(self, tensor, indices, gates):
        self.check()
        if tensor.ndim != 2:
            raise ValueError("Expanded DeepEP routing payload must be a matrix")
        if tensor.shape[0] > self.max_tokens_per_rank:
            raise ValueError("DeepEP routing token count exceeds its declared capacity")
        if (indices.ndim != 2 or indices.shape != gates.shape or indices.shape[0] != tensor.shape[0]
                or str(indices.dtype).removeprefix("torch.") not in ("int32", "int64")
                or str(gates.dtype).removeprefix("torch.") != "float32"
                or indices.device != tensor.device or gates.device != tensor.device):
            raise ValueError("DeepEP routing requires matching integer indices and FP32 gate matrices")
        return self._dispatch_apply(tensor, indices, gates)

    def combine(self, tensor, handle):
        self.check()
        return self._combine_apply(tensor, handle)

    def describe(self) -> dict[str, Any]:
        return {"provider": "deep_ep", "backend": "nccl", "group": self.group_spec.name,
                "ranks": list(self.group_spec.ranks), "num_experts": self.num_experts,
                "max_tokens_per_rank": self.max_tokens_per_rank, "expert_alignment": self.expert_alignment,
                "implementations": {"dispatch": self._dispatch_registration.info.to_dict(),
                                    "combine": self._combine_registration.info.to_dict()},
                "ownership": "borrowed"}


def bind_deep_ep(buffer: Any, *, group_spec: GroupSpec, num_experts: int,
                 max_tokens_per_rank: int, expert_alignment: int,
                 implementations: Mapping[str, str] | None = None) -> BoundDeepEPRouting:
    """Bind an existing expanded DeepEP buffer without allocating a new context."""
    import torch
    import torch.distributed as dist
    from torch.autograd.function import once_differentiable

    if not isinstance(group_spec, GroupSpec):
        raise TypeError("group_spec must be a GroupSpec")
    for name, value in (("num_experts", num_experts), ("max_tokens_per_rank", max_tokens_per_rank),
                        ("expert_alignment", expert_alignment)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if num_experts % group_spec.size:
        raise ValueError("Expert count must divide evenly across routing participants")
    runtime = getattr(buffer, "runtime", None)
    buffer_group = getattr(buffer, "group", None)
    group = dist.group.WORLD if buffer_group is None else buffer_group
    if runtime is None or group is None or not all(callable(getattr(buffer, name, None))
                                                 for name in ("dispatch", "combine")):
        raise ValueError("Routing requires a live caller-owned DeepEP buffer")
    if (str(dist.get_backend(group)).lower() != "nccl"
            or tuple(dist.get_process_group_ranks(group)) != group_spec.ranks
            or dist.get_rank() not in group_spec.ranks):
        raise ValueError("DeepEP buffer must use the declared NCCL process group")
    selected = dict(implementations or {})
    if selected.keys() - {"dispatch", "combine"}:
        raise ValueError("Unknown DeepEP routing operation selection")
    dispatch = resolve_registered_implementation("dispatch", "nccl", name=selected.get("dispatch"),
                                                   group_size=group_spec.size)
    combine = resolve_registered_implementation("combine", "nccl", name=selected.get("combine"),
                                                  group_size=group_spec.size)
    for registration, operation in ((dispatch, "dispatch"), (combine, "combine")):
        if registration.info.semantics != f"tierweave.routing.expanded_{operation}.v1":
            raise ValueError("Selected routing implementation changes expanded routing semantics")

    class Dispatch(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor, indices, gates):
            received, _, weights, handle, _ = bound._dispatch(tensor, indices, gates)
            ctx.handle = handle
            return received, weights, handle

        @staticmethod
        @once_differentiable
        def backward(ctx, dx, dgates, unused_handle):
            dx, dgates, _ = bound._combine(dx.contiguous(), ctx.handle, gates=dgates.contiguous())
            return dx, None, dgates

    class Combine(torch.autograd.Function):
        @staticmethod
        def forward(ctx, tensor, handle):
            ctx.handle = handle
            output, _, _ = bound._combine(tensor, handle)
            return output

        @staticmethod
        @once_differentiable
        def backward(ctx, dy):
            dx, _, _, _, _ = bound._dispatch(dy.contiguous(), handle=ctx.handle)
            return dx, None

    signature = ("deep_ep", "nccl", group_spec.name, group_spec.ranks, num_experts,
                 max_tokens_per_rank, expert_alignment, dispatch.info.signature, combine.info.signature)
    bound = BoundDeepEPRouting(buffer, group, buffer_group, runtime, group_spec, num_experts, max_tokens_per_rank,
                              expert_alignment, dispatch, combine, Dispatch.apply, Combine.apply, signature)
    return bound


__all__ = ("BoundDeepEPRouting", "bind_deep_ep")

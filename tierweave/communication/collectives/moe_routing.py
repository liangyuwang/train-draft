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
from ..comparisons import Plan, Trial, comparison, payload_metrics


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


def validate_deep_ep_buffer(buffer: Any, group: Any, *, max_tokens_per_rank: int,
                            hidden_size: int, top_k: int, allow_implicit_world: bool = False) -> Any:
    """Check a borrowed BF16 EPBuffer once and return the native index dtype.

    Standalone routing accepts the default world alias. A model and its
    training adapter require the exact group handle for their lifetime.
    """
    try:
        import deep_ep
    except ImportError as error:
        raise ImportError("Install the reviewed external DeepEP V2.6 build; "
                          "see docs/component_backends.md") from error
    if not hasattr(deep_ep, "EPBuffer") or not isinstance(buffer, deep_ep.EPBuffer):
        raise TypeError("buffer must be a caller-owned DeepEP V2.6 EPBuffer")
    handle = buffer.group
    if handle is None and allow_implicit_world:
        import torch.distributed as dist

        handle = dist.group.WORLD
    if handle is not group or getattr(buffer, "runtime", None) is None:
        raise ValueError("EPBuffer must be live and bound to the supplied process group")
    try:
        minimum = buffer.get_buffer_size_hint(
            group, max_tokens_per_rank, hidden_size, num_topk=top_k, use_fp8_dispatch=False,
            allow_hybrid_mode=buffer.allow_hybrid_mode, allow_multiple_reduction=buffer.allow_multiple_reduction,
        )
    except (ImportError, TypeError, ValueError) as error:
        # A failed native query cannot establish that the buffer is too small.
        raise RuntimeError("DeepEP failed to determine the required BF16 buffer capacity") from error
    capacity = buffer.num_bytes
    if type(minimum) is not int or minimum <= 0 or type(capacity) is not int or capacity < 0:
        raise RuntimeError("DeepEP reported an invalid BF16 buffer capacity")
    if capacity < minimum:
        raise ValueError("EPBuffer capacity is smaller than the configured BF16 routing requirement")
    return deep_ep.topk_idx_t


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


_ROUTING_DEFAULTS = dict(rows=8, columns=128, dtype="bfloat16", experts_per_rank=2, top_k=2, expert_alignment=16)


@comparison("dispatch", requires_buffer=True, **_ROUTING_DEFAULTS)
def _dispatch_inputs(**settings):
    return _routing_inputs("dispatch", **settings)


@comparison("combine", requires_buffer=True, **_ROUTING_DEFAULTS)
def _combine_inputs(**settings):
    return _routing_inputs("combine", **settings)


def _routing_inputs(operation, *, rows, columns, dtype, experts_per_rank, top_k, expert_alignment):
    """Exercise the expanded protocol and its first-order adjoint without expert computation."""
    if dtype != "bfloat16":
        raise ValueError("Expanded routing requires bfloat16 payloads")
    if any(type(n) is not int or n < 1 for n in (experts_per_rank, top_k, expert_alignment)):
        raise ValueError("experts_per_rank, top_k and expert_alignment must be positive integers")
    dispatch = operation == "dispatch"
    shape = (rows, columns)

    def routes(ctx):
        import torch

        count = ctx.size * rows * top_k
        if top_k > experts_per_rank * ctx.size or count > 2**24:
            raise ValueError("Routing needs distinct experts per token and exactly representable FP32 route labels")
        # Distinct dyadic gates label source rank, token and slot without changing the BF16 payload.
        slots = torch.arange(count, device=ctx.device).reshape(-1, top_k)
        ids = (slots[:, :1] // top_k + slots[:1]) % (experts_per_rank * ctx.size)
        weights = (slots + 1).to(ctx.dtype if ctx.high else torch.float32) / (1 << count.bit_length())
        local = ids.flatten().argsort(stable=True)
        local = local[ids.flatten()[local] // experts_per_rank == ctx.rank]
        return ids, weights, local

    def payload(ctx):
        import torch

        return torch.cat([ctx.tensor(rank, shape, stream=int(not dispatch)) for rank in range(ctx.size)])

    def experts(ctx, local):
        import torch

        values = [ctx.source_values(rank, (rows, top_k, columns)) for rank in range(ctx.size)]
        return torch.cat(values).flatten(0, 1)[local]

    def own(ctx):
        return slice(ctx.rank * rows, (ctx.rank + 1) * rows)

    def reference(ctx):
        _, weights, local = routes(ctx)
        tokens = payload(ctx)
        if dispatch:
            return dict(output=tokens[local // top_k], weights=weights.flatten()[local],
                        input_gradient=tokens[own(ctx)] * top_k, gate_gradient=weights[own(ctx)])
        return dict(output=ctx.tensor(ctx.rank, (rows, top_k, columns)).sum(1),
                    input_gradient=tokens[local // top_k])

    def formula(ctx):
        import torch

        ids, weights, _ = routes(ctx)
        tokens = payload(ctx)
        # Enumerate each expert independently and accumulate its reverse routes.
        first = ctx.rank * experts_per_rank
        selected = [(ids == e).nonzero() for e in range(ctx.size * experts_per_rank)]
        token, slot = torch.cat(selected[first:first + experts_per_rank]).unbind(1)
        if dispatch:
            source, choice = torch.cat(selected).unbind(1)
            gradient = torch.zeros_like(tokens).index_add_(0, source, tokens[source])
            gates = torch.zeros_like(weights)
            gates[source, choice] = weights[source, choice]
            return dict(output=tokens[token], weights=weights[token, slot],
                        input_gradient=gradient[own(ctx)], gate_gradient=gates[own(ctx)])
        return dict(output=sum(ctx.tensor(ctx.rank, (rows, top_k, columns)).unbind(1)), input_gradient=tokens[token])

    def functional(ctx):
        import torch

        ids, weights, local = routes(ctx)
        tokens = ctx.tensor(ctx.rank, shape, stream=int(not dispatch))
        # Gather padded local segments, then invert the expert permutation for this token owner.
        counts = (ids.flatten() // experts_per_rank).bincount(minlength=ctx.size).tolist()
        inverse = ids.flatten().argsort(stable=True).argsort().view_as(ids)[own(ctx)]

        def expand(value):
            return torch.cat(ctx.gather(value))[local // top_k]

        def restore(value):
            padded = value.new_zeros((max(counts), *value.shape[1:]))
            padded[:value.shape[0]].copy_(value)
            parts = ctx.gather(padded)
            return torch.cat([part[:n] for part, n in zip(parts, counts, strict=True)])[inverse]

        if dispatch:
            supplied = ctx.track(weights[own(ctx)])

            def run():
                output = expand(tokens)
                gates = torch.cat(ctx.gather(supplied)).flatten()[local]
                return dict(output=output, weights=gates, input_gradient=restore(output).sum(1),
                            gate_gradient=restore(gates))
        else:
            values = ctx.track(experts(ctx, local))

            def run():
                return dict(output=restore(values).sum(1), input_gradient=expand(tokens))

        return Trial(run)

    def prepare(ctx):
        import torch

        buffer = ctx.buffer
        if buffer is None:
            return "Expanded routing requires a caller-owned DeepEP EPBuffer"
        try:
            index_dtype = validate_deep_ep_buffer(buffer, ctx.group, max_tokens_per_rank=rows,
                                                  hidden_size=columns, top_k=top_k, allow_implicit_world=True)
        except (ImportError, TypeError, ValueError) as error:
            return str(error)
        bound = bind_deep_ep(buffer, group_spec=ctx.spec, num_experts=experts_per_rank * ctx.size,
                            max_tokens_per_rank=rows, expert_alignment=expert_alignment,
                            implementations={operation: ctx.name})
        ids, weights, local = routes(ctx)
        indices = ctx.track(ids[own(ctx)].to(index_dtype))
        gates = ctx.track(weights[own(ctx)]).requires_grad_(dispatch)
        tokens = ctx.tensor(ctx.rank, shape, stream=int(not dispatch)).requires_grad_(dispatch)
        counts = ids.flatten()[local].remainder(experts_per_rank).bincount(minlength=experts_per_rank).tolist()
        # The logical counts determine the aligned intervals independently of the returned handle.
        segments, length = [], 0
        for count in counts:
            end = length + count
            segments.append((length, end))
            length = (end + expert_alignment - 1) // expert_alignment * expert_alignment
        padding = torch.ones(length, device="cpu", dtype=torch.bool)
        for start, end in segments:
            padding[start:end] = False
        padding = padding.to(ctx.device)

        def check_payload(received):
            if received.shape != (length, columns):
                raise ValueError("Expanded routing returned an invalid padded layout")
            if received[padding].count_nonzero().item():
                raise ValueError("Expanded dispatch did not zero payload padding")

        def canonical(received, routed, handle):
            check_payload(received)
            if handle.psum_num_recv_tokens_per_expert.tolist() != [end for _, end in segments]:
                raise ValueError("Unexpected number of routes for a local expert")
            if routed.shape != (length,):
                raise ValueError("Expanded routing returned an invalid padded layout")
            return torch.cat([routed[start:end].argsort() + start for start, end in segments])

        if dispatch:
            def run():
                received, routed, handle = bound.dispatch(tokens, indices, gates)
                # Padding gates are unspecified, so never forward them to the inverse transport.
                cotangents = (received.detach(), routed.detach().masked_fill(padding, 0))
                dx, dw = torch.autograd.grad((received, routed), (tokens, gates), cotangents)
                return received, routed, handle, dx, dw

            def observe(sample):
                received, routed, handle, dx, dw = sample
                order = canonical(received, routed, handle)
                return dict(output=received[order], weights=routed[order], input_gradient=dx, gate_gradient=dw)

            return Trial(run, observe=observe)

        # Only combine and its cached inverse are timed. Prepare the native handle once, after admission.
        handle = order = values = None

        def start():
            nonlocal handle, order, values
            received, routed, handle = bound.dispatch(tokens, indices, gates)
            ctx.check_inputs()
            order = canonical(received, routed, handle)
            if not torch.equal(routed[order], weights.flatten()[local]):
                raise ValueError("Dispatch returned unexpected routes for the combine handle")
            padded = torch.zeros_like(received)
            padded[order] = experts(ctx, local)
            values = ctx.track(padded).requires_grad_()

        def run():
            output = bound.combine(values, handle)
            gradient, = torch.autograd.grad(output, values, tokens)
            return output, gradient

        def observe(sample):
            output, gradient = sample
            check_payload(gradient)
            return dict(output=output, input_gradient=gradient[order])

        return Trial(run, start=start, observe=observe)

    extra = {"weights": "float32", "gate_gradient": "float32"} if dispatch else {}
    metrics = payload_metrics(rows * columns * top_k * 2,
                              "Mean routed activation and gradient bytes excluding gates, indices and padding")
    return Plan(reference, formula, prepare, functional=functional, extra_dtypes=extra, bind_group=False,
                metrics=metrics)


__all__ = ("BoundDeepEPRouting", "bind_deep_ep")

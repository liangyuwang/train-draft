"""Prepare immutable communication selections over a borrowed native group.

Bindings own metadata and selected callables only. The runtime/application owns
group lifetime, rank agreement, streams, Work completion and tensor lifetimes.
Native work is never waited on implicitly by an async operation.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..core.communication import GroupSpec, P2PTransfer, validate_splits
from .backends.torch_distributed import describe_group_backend, distributed
from .registry import CommunicationRegistration, default_operations, resolve_communication_implementation


@dataclass(frozen=True)
class BoundCommunication:
    group: Any
    group_spec: GroupSpec
    backend: str
    local_rank: int
    dist: Any
    topology: str
    _selected: Mapping[str, CommunicationRegistration]
    provider: str = "torch.distributed"

    def __post_init__(self) -> None:
        selected = MappingProxyType(dict(self._selected))
        object.__setattr__(self, "_selected", selected)
        object.__setattr__(self, "implementations", MappingProxyType({key: item.info.name for key, item in selected.items()}))
        object.__setattr__(self, "signature", (
            self.provider, self.backend, self.group_spec.name, self.group_spec.kind,
            self.group_spec.ranks, self.topology,
            tuple((key, value.info.signature) for key, value in sorted(selected.items()))))

    @property
    def process_group(self) -> Any:
        return self.group

    @property
    def global_rank(self) -> int:
        return self.group_spec.ranks[self.local_rank]

    @property
    def coalescing_compatible(self) -> bool:
        from .collectives.coalesced import NCCL_PRIMITIVES

        selected = self._selected.keys() & NCCL_PRIMITIVES.keys()
        return bool(selected) and all(self._selected[key] is NCCL_PRIMITIVES[key] for key in selected)

    def to_dict(self) -> dict[str, Any]:
        return {"provider": self.provider, "backend": self.backend,
                "group": {"name": self.group_spec.name, "kind": self.group_spec.kind,
                          "ranks": list(self.group_spec.ranks)}, "topology": self.topology,
                "implementations": {key: value.info.to_dict() for key, value in self._selected.items()}}

    describe = to_dict

    def _registration(self, operation: str) -> CommunicationRegistration:
        try:
            return self._selected[operation]
        except KeyError as error:
            raise ValueError(f"Communication operation {operation!r} was not bound for {self.backend!r}") from error

    def _require(self, operation: str, *tensors: Any, reduction: str = "none",
                 split_mode: str = "equal", async_op: bool = False) -> CommunicationRegistration:
        registration = self._registration(operation)
        if type(async_op) is not bool:
            raise TypeError("async_op must be a bool")
        if not tensors:
            raise ValueError("A payload operation requires tensors")
        first = tensors[0]
        for tensor in tensors:
            if tensor.dtype != first.dtype or tensor.device != first.device:
                raise ValueError("Communication payload tensors must share dtype and device")
            layout = "contiguous" if tensor.is_contiguous() else "strided"
            registration.info.require(backend=self.backend, device=tensor.device.type,
                dtype=str(tensor.dtype).removeprefix("torch."), topology=self.topology,
                group_size=self.group_spec.size, reduction=reduction, split_mode=split_mode,
                layout=layout, async_op=async_op)
        return registration

    def _root(self, rank: int) -> None:
        if type(rank) is not int or rank not in self.group_spec.ranks:
            raise ValueError("Communication root must be a global rank in the bound group")

    def all_reduce(self, tensor: Any, *, op: str = "sum", async_op: bool = False) -> Any:
        selected = self._require("all_reduce", tensor, reduction=op, async_op=async_op)
        return selected.execute(self, tensor, op=op, async_op=async_op)

    def reduce(self, tensor: Any, *, dst: int, op: str = "sum", async_op: bool = False) -> Any:
        self._root(dst)
        selected = self._require("reduce", tensor, reduction=op, async_op=async_op)
        return selected.execute(self, tensor, dst=dst, op=op, async_op=async_op)

    def broadcast(self, tensor: Any, *, src: int, async_op: bool = False) -> Any:
        self._root(src)
        selected = self._require("broadcast", tensor, async_op=async_op)
        return selected.execute(self, tensor, src=src, async_op=async_op)

    def _exchange(self, operation: str, output: Any, input: Any, output_split_sizes: Any,
                  input_split_sizes: Any, async_op: bool = False) -> CommunicationRegistration:
        if input.ndim < 1 or output.ndim < 1 or input.shape[1:] != output.shape[1:]:
            raise ValueError("All-to-all payloads require a leading split dimension and matching tails")
        validate_splits(input_split_sizes, input.shape[0], self.group_spec.size)
        validate_splits(output_split_sizes, output.shape[0], self.group_spec.size)
        if self.group_spec.size == 1 and input.shape != output.shape:
            raise ValueError("Single-rank exchange requires matching shapes")
        mode = "variable" if input_split_sizes is not None or output_split_sizes is not None else "equal"
        return self._require(operation, output, input, split_mode=mode, async_op=async_op)

    def all_to_all_single(self, output: Any, input: Any, *, output_split_sizes: Any = None,
                          input_split_sizes: Any = None, async_op: bool = False) -> Any:
        selected = self._exchange("all_to_all", output, input, output_split_sizes, input_split_sizes, async_op)
        return selected.execute(self, output, input, output_split_sizes=output_split_sizes,
                                input_split_sizes=input_split_sizes, async_op=async_op)

    def differentiable_all_to_all_single(self, output: Any, input: Any, *, output_split_sizes: Any = None,
                                         input_split_sizes: Any = None) -> Any:
        selected = self._exchange("differentiable_all_to_all", output, input, output_split_sizes, input_split_sizes)
        return selected.execute(self, output, input, output_split_sizes=output_split_sizes,
                                input_split_sizes=input_split_sizes)

    functional_all_to_all_single = differentiable_all_to_all_single

    def all_gather(self, outputs: Sequence[Any], input: Any, *, async_op: bool = False) -> Any:
        outputs = tuple(outputs)
        if len(outputs) != self.group_spec.size or any(value.shape != input.shape for value in outputs):
            raise ValueError("All-gather requires one equal-shaped output per group rank")
        selected = self._require("all_gather", input, *outputs, async_op=async_op)
        return selected.execute(self, list(outputs), input, async_op=async_op)

    def all_gather_into_tensor(
        self, output: Any, input: Any, *, async_op: bool = False,
        on_post_error: Callable[[BaseException], None] | None = None,
    ) -> Any:
        if input.ndim < 1 or output.shape != (input.shape[0] * self.group_spec.size, *input.shape[1:]):
            raise ValueError("All-gather tensor output must concatenate equal input shapes on dimension zero")
        selected = self._require("all_gather_into_tensor", output, input, async_op=async_op)
        try:
            return selected.execute(self, output, input, async_op=async_op)
        except BaseException as error:
            if on_post_error is not None:
                on_post_error(error)
            raise

    def differentiable_all_gather(self, input: Any) -> Any:
        selected = self._require("differentiable_all_gather", input)
        return selected.execute(self, input)

    functional_all_gather = differentiable_all_gather

    def reduce_scatter_tensor(
        self, output: Any, input: Any, *, op: str = "sum", async_op: bool = False,
        on_post_error: Callable[[BaseException], None] | None = None,
    ) -> Any:
        if output.ndim < 1 or input.shape != (output.shape[0] * self.group_spec.size, *output.shape[1:]):
            raise ValueError("Reduce-scatter input must concatenate equal output shapes on dimension zero")
        selected = self._require("reduce_scatter", output, input, reduction=op, async_op=async_op)
        try:
            return selected.execute(self, output, input, op=op, async_op=async_op)
        except BaseException as error:
            if on_post_error is not None:
                on_post_error(error)
            raise

    def batch_p2p(
        self, transfers: Sequence[P2PTransfer], *,
        on_post_error: Callable[[BaseException], None] | None = None,
    ) -> tuple[Any, ...]:
        """Notify the owner of a possibly partial post only after validation."""
        transfers = tuple(transfers)
        if not transfers:
            return ()
        for transfer in transfers:
            if not isinstance(transfer, P2PTransfer) or transfer.direction not in ("send", "recv"):
                raise ValueError("P2P requires declared send/recv transfers")
            self._root(transfer.peer)
            if transfer.peer == self.global_rank:
                raise ValueError("P2P peer must be another group member")
            self._require("p2p", transfer.tensor, async_op=True)
        selected = self._registration("p2p")
        try:
            return tuple(selected.execute(self, transfers))
        except BaseException as error:
            if on_post_error is not None:
                on_post_error(error)
            raise

    def barrier(self, *, async_op: bool = False) -> Any:
        if type(async_op) is not bool:
            raise TypeError("async_op must be a bool")
        selected = self._registration("barrier")
        if not any(item.matches_group(self.backend, self.topology, self.group_spec.size)
                   and async_op in item.async_modes for item in selected.info.conditions):
            raise ValueError("Selected barrier implementation does not support the requested completion mode")
        return selected.execute(self, async_op=async_op)


def bind_communication(process_group: Any = None, *, group_spec: GroupSpec | None = None,
                       implementations: Mapping[str, str] | None = None, topology: str = "unknown",
                       operations: Sequence[str] | None = None, backend: str | None = None,
                       dist_module: Any = None, global_rank: int | None = None) -> BoundCommunication:
    """Resolve selections once; no process group is created or destroyed here.

An injected provider is useful for executable test adapters. Explicit metadata
may supply observations absent from such a provider; real provider observations
always take precedence and must agree with requested backend/group/rank metadata.
Without a rank observer, an explicit global_rank is required.
"""
    dist = distributed(dist_module)
    if dist_module is None and not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before binding communication")
    group = dist.group.WORLD if process_group is None else process_group
    observe_backend = getattr(dist, "get_backend", None)
    actual_backend = observe_backend(group) if callable(observe_backend) else None
    if isinstance(actual_backend, str):
        actual_backend = actual_backend.lower()
        if backend is not None and backend != actual_backend:
            raise ValueError("Requested communication backend differs from the actual process group")
        backend = actual_backend
    backend = describe_group_backend(backend).name
    if type(topology) is not str or not topology:
        raise ValueError("topology must be an explicit nonempty label")
    observe_members = getattr(dist, "get_process_group_ranks", None)
    observed = observe_members(group) if callable(observe_members) else None
    members = tuple(observed) if isinstance(observed, (tuple, list)) else None
    if group_spec is None:
        if members is None:
            raise ValueError("A communication binding requires observable group membership or group_spec")
        group_spec = GroupSpec("communication", "communication", members)
    elif not isinstance(group_spec, GroupSpec):
        raise TypeError("group_spec must be GroupSpec")
    elif members is not None and members != group_spec.ranks:
        raise ValueError("Declared communication members differ from the actual process group")
    if global_rank is not None and (type(global_rank) is not int or global_rank not in group_spec.ranks):
        raise ValueError("global_rank must belong to the bound group")
    observe_rank = getattr(dist, "get_rank", None)
    if callable(observe_rank):
        local_rank = observe_rank(group)
        if type(local_rank) is not int or not 0 <= local_rank < group_spec.size:
            raise ValueError(f"Invalid observed communication group-local rank: {local_rank!r}")
        if global_rank is not None and group_spec.ranks[local_rank] != global_rank:
            raise ValueError(
                f"Declared global_rank {global_rank} differs from observed group-local rank "
                f"{local_rank} (global rank {group_spec.ranks[local_rank]})")
    elif global_rank is not None:
        local_rank = group_spec.ranks.index(global_rank)
    else:
        raise ValueError("global_rank is required when the provider has no group-rank observer")
    requested = {} if implementations is None else dict(implementations)
    if any(type(key) is not str or type(value) is not str for key, value in requested.items()):
        raise TypeError("implementations must map operation names to implementation names")
    selected_operations = tuple(default_operations(backend) if operations is None else operations)
    if len(set(selected_operations)) != len(selected_operations):
        raise ValueError("Communication operations must be distinct")
    if operations is None:
        selected_operations = tuple(dict.fromkeys((*selected_operations, *requested)))
    elif set(requested) - set(selected_operations):
        raise ValueError("Implementation selections include operations outside the binding")
    selected = {operation: resolve_communication_implementation(operation, backend, name=requested.get(operation),
                topology=topology, group_size=group_spec.size) for operation in selected_operations}
    return BoundCommunication(group, group_spec, backend, local_rank, dist, topology, selected)


__all__ = ("BoundCommunication", "bind_communication")

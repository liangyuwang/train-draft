"""Synchronous publication of a compute-weight version between disjoint rank groups.

All participants call bind once and publish/receive in matching order. Groups
are borrowed. The caller owns the training-step boundary and rollout schedule.
"""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any, Callable, Mapping

from ..communication.backends.torch_distributed import describe_group_backend, transport_device
from ..communication.binding import bind_communication
from ..core.communication import P2PTransfer
from ..core.graph import wait_for_works
from ..resharding.layout import Layout
from ..runtime.backends.device import IncompleteNativeCompletion
from ..runtime.backends.placement import prepare_transfer, resolve_device
from ..runtime.weights import WeightSpec, WeightStore
from ._transfer_plan import compile_batches


@dataclass(frozen=True)
class WeightViews:
    """Local slot schemas and a lease on one committed generation of tensor views."""

    device: Any
    entries: Mapping[str, tuple[tuple[int, ...], str]]
    export_weights: Callable[[Iterable[str], int], AbstractContextManager[Mapping[str, Any]]]


@dataclass(frozen=True)
class Source:
    """Compute-weight slots in one local store. Equivalent mappings declare replicas."""

    store: WeightStore | WeightViews
    layout: Layout


@dataclass(frozen=True)
class Target:
    """Local destination slots, their physical storage specs and execution device."""

    layout: Layout
    specs: Mapping[str, WeightSpec]
    device: Any


@dataclass(frozen=True)
class PublishedWeights:
    store: WeightStore
    version: int


@dataclass(frozen=True)
class _Placement:
    device: Any
    wire_device: Any
    status_device: Any
    device_scope: Callable[[], Any]
    current_completion: Callable[[], Callable[[], None] | None]


class HandoffError(RuntimeError):
    """At least one participant could not complete this handoff."""


def _agree(group, phase, action, *args, gather=False, status=None):
    """Coordinate local validation before any rank enters the next phase."""
    import torch.distributed as dist

    value, error = None, None
    try:
        value = action(*args)
    except Exception as cause:
        error = f"{type(cause).__name__}: {cause}"
    if status is not None:
        # The steady-state data path exchanges a flag; gather descriptions
        # only when at least one rank needs to report a failure.
        status.fill_(int(error is not None))
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=group)
        if not status.item():
            return value
    packets = [None] * dist.get_world_size(group)
    dist.all_gather_object(packets, (dist.get_rank(), error, value if gather else None), group=group)
    errors = [f"rank {rank}: {detail}" for rank, detail, _ in packets if detail is not None]
    if errors:
        raise HandoffError(f"Weight handoff {phase} failed: " + "; ".join(errors))
    return [record for _, _, record in packets] if gather else value


def _local_slots(endpoint):
    if not isinstance(endpoint, (Source, Target)) or not isinstance(endpoint.layout, Layout):
        raise TypeError("Expected a rank-local weight Source or Target with a Layout")
    slots, participants = {}, set()
    for tensor in endpoint.layout.tensors:
        for shard in tensor.shards:
            for slot in shard.slots:
                participants.add(slot.participant)
                slots[slot.key] = (shard.local_shape, tensor.dtype)
    if len(participants) > 1:
        raise ValueError("Each endpoint must declare only its own participant's slots")
    if isinstance(endpoint, Source) and isinstance(endpoint.store, WeightViews):
        if not callable(endpoint.store.export_weights) or slots != endpoint.store.entries:
            raise ValueError("Source weight views must match the local layout and provide an export lease")
    elif isinstance(endpoint, Source):
        if not isinstance(endpoint.store, WeightStore):
            raise TypeError("Source requires a WeightStore")
        for key, (shape, dtype) in slots.items():
            entry = endpoint.store.entries[key]
            if tuple(entry.backing.shape) != shape or entry.spec.dtype != dtype:
                raise ValueError(f"Source weight {key!r} differs from its declared shape or dtype")
    else:
        if slots.keys() != endpoint.specs.keys():
            raise ValueError("Target storage specs must cover the local layout")
        if len({spec.key for spec in endpoint.specs.values()}) != len(slots):
            raise ValueError("Target storage keys must be unique")
        for key, (_, dtype) in slots.items():
            if not isinstance(endpoint.specs[key], WeightSpec) or endpoint.specs[key].dtype != dtype:
                raise ValueError(f"Target weight {key!r} differs from its declared dtype")
    return slots


def _pack(batch, wire, weights):
    operations, receives = [], []
    for chunk in batch:
        raw = wire.narrow(0, chunk.start, chunk.nbytes)
        view = raw.view(chunk.dtype).view(chunk.shape)
        local = weights[chunk.key][chunk.region]
        if chunk.direction == "send":
            view.copy_(local)
        else:
            receives.append((local, view))
        operations.append(P2PTransfer(chunk.direction, raw, chunk.peer))
    return operations, receives


def _transfer(data, wire, complete, operations, receives):
    works = ()
    try:
        works = data.batch_p2p(operations)
        # Idle ranks can have an empty batch. Active ranks need at least
        # one completion, which may represent multiple transfers.
        if operations and not works:
            raise RuntimeError("Weight handoff P2P batch returned no completion")
        wait_for_works(works)
    except BaseException as cause:
        # Native P2P can fail after posting only some of the operations.
        # Its sole payload allocation is the wire buffer.
        failure = IncompleteNativeCompletion("Unconfirmed handoff P2P completion")
        failure.retain((wire, operations, works, data))
        raise failure from cause
    for local, view in receives:
        local.copy_(view)
    if complete is not None:
        # NCCL Work.wait orders the stream. Host retirement and scratch reuse
        # on other devices require actual completion.
        complete()


class _Link:
    def __init__(self, data, control, endpoint, placement, slots, batches, staging_bytes):
        self._data, self._control = data, control
        self._endpoint, self._placement, self._slots = endpoint, placement, slots
        self._batches = batches
        self._staging_bytes = staging_bytes
        self._broken = False
        self._lock = Lock()

    @property
    def staging_bytes(self) -> int:
        """Bytes of wire scratch this rank needs per publication."""
        return self._staging_bytes

    @property
    def host_staging_bytes(self) -> int:
        """Peak host wire payload, excluding target storage, control data and backend allocations."""
        import torch

        return self._staging_bytes if torch.device(self._placement.wire_device).type == "cpu" else 0

    def publish(self, *, version: int) -> None:
        """Publish a completed training step. Returns after all destinations commit."""
        with self._lock:
            self._run(True, version)

    def receive(self) -> PublishedWeights:
        """Receive the next publication into a fresh, caller-owned local store."""
        with self._lock:
            return self._run(False, None)

    def _run(self, sending, version):
        import torch

        def announce():
            if self._broken:
                raise HandoffError("Payload transport failed; rebind with healthy process groups")
            if sending != isinstance(self._endpoint, Source):
                raise ValueError("Sources must publish and targets must receive")
            if sending and (type(version) is not int or version < 0):
                raise ValueError("Publication version must be a nonnegative integer")
            return version

        placement = self._placement
        with placement.device_scope(), torch.no_grad(), ExitStack() as stack:
            votes = _agree(self._control, "version admission", announce, gather=True)
            versions = {v for v in votes if v is not None}
            if len(versions) != 1:
                raise HandoffError(f"Source ranks disagree on the publication version: {votes}")
            generation = versions.pop()
            store = None
            readers = stack.enter_context(ExitStack())

            def prepare():
                nonlocal store
                # The caller may publish successive generations on different streams.
                complete = placement.current_completion()
                wire = torch.empty(self.staging_bytes, dtype=torch.uint8, device=placement.wire_device)
                status = torch.empty((), dtype=torch.int32, device=placement.status_device)
                if sending:
                    weights = readers.enter_context(self._endpoint.store.export_weights(self._slots, generation))
                    for key, (shape, dtype) in self._slots.items():
                        if tuple(weights[key].shape) != shape or weights[key].dtype != getattr(torch, dtype):
                            raise ValueError(f"Published tensor {key!r} differs from the bound source layout")
                else:
                    store = WeightStore(device=placement.device, rank=self._data.global_rank)
                    weights = {key: store.allocate_received(spec, self._slots[key][0], generation)
                               for key, spec in self._endpoint.specs.items()}
                return wire, weights, status, complete

            wire, weights, status, complete = _agree(self._control, "storage admission", prepare)

            def retire_on_error(exc_type, exc, traceback):
                if exc_type is not None and complete is not None:
                    try:
                        complete()
                    except BaseException as cause:
                        self._broken = True
                        failure = IncompleteNativeCompletion("Could not retire handoff copies after failure")
                        failure.retain((readers.pop_all(), weights, wire, store))
                        raise failure from cause
            stack.push(retire_on_error)
            for batch in self._batches:
                operations, receives = _agree(self._control, "packing", _pack, batch, wire, weights, status=status)
                try:
                    _agree(self._control, "payload transfer", _transfer, self._data, wire,
                           complete, operations, receives, status=status)
                except Exception:
                    self._broken = True
                    raise

            def finish():
                if store is not None:
                    if weights:
                        store.finish_received()
                    if complete is not None:
                        complete()
                    return PublishedWeights(store, generation)
                return None

            return _agree(self._control, "publication", finish)


def bind(*, group, endpoint: Source | Target | Callable[[], Source | Target], control_group=None,
         max_staging_bytes: int = 64 << 20) -> _Link:
    """Collectively bind one local endpoint per rank and cache its transfer plan.

    The data group uses Gloo/CPU or NCCL/CUDA. An optional separate control
    group has the same members. The minimum requested budget bounds each
    rank's wire buffer, excluding final model storage and backend-internal memory.
    An endpoint factory runs inside collective admission so local model schema
    errors are reported to every participant.
    """
    import torch
    import torch.distributed as dist

    data = bind_communication(group, operations=("p2p",))
    data_group = data.process_group
    control = data_group if control_group is None else control_group

    def control_binding():
        if set(dist.get_process_group_ranks(control)) != set(data.group_spec.ranks):
            raise ValueError("Control and data groups must have the same participants")
        return control.group_name, describe_group_backend(dist.get_backend(control)).name

    # Use the common data group before depending on the chosen control group.
    # This also initializes an NCCL communicator with every participant present.
    controls = _agree(data_group, "control group admission", control_binding, gather=True)
    if len(set(controls)) != 1:
        raise HandoffError("Participants supplied different handoff control groups")
    slots, placement = None, None

    def describe():
        nonlocal slots, placement, endpoint
        if callable(endpoint):
            endpoint = endpoint()
        slots = _local_slots(endpoint)
        source = isinstance(endpoint, Source)
        device = resolve_device(torch, endpoint.store.device if source else endpoint.device, execution=True)
        wire_device = transport_device(data_group, data.backend, device)
        status_device = transport_device(control, controls[0][1], device)
        device_scope, current_completion = prepare_transfer(torch, device)
        placement = _Placement(device, wire_device, status_device, device_scope, current_completion)
        if type(max_staging_bytes) is not int or max_staging_bytes <= 0:
            raise ValueError("max_staging_bytes must be a positive integer")
        if not source:
            # The new independent store is owned by this receiving global rank.
            specs = {key: replace(spec, owner_rank=data.global_rank) for key, spec in endpoint.specs.items()}
            endpoint = Target(endpoint.layout, specs, device)
        return (data.global_rank, "source" if source else "target", endpoint.layout), max_staging_bytes

    reports = _agree(control, "endpoint admission", describe, gather=True)
    local_layouts, budgets = zip(*reports)
    with placement.device_scope():
        batches, capacity = _agree(control, "planning", lambda:
            compile_batches(local_layouts, data.global_rank, min(budgets)))
    return _Link(data, control, endpoint, placement, slots, batches, capacity)


__all__ = ("Source", "WeightViews", "Target", "PublishedWeights", "HandoffError", "bind")

"""Communication contracts, mesh metadata and pure manifest validation.

All ranks and roots are global ranks. This module owns no process groups or
execution state and does not import a tensor library.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .fused import FusedOpContract, ordered_completion_predecessors


def _rank_value(value: Any, name: str = "rank") -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


@dataclass(frozen=True)
class GroupSpec:
    name: str
    kind: str
    ranks: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name or not self.ranks:
            raise ValueError("Groups need a name and nonnegative ranks")
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError("Group kind must be a nonempty string")
        for rank in self.ranks:
            _rank_value(rank)
        if len(set(self.ranks)) != len(self.ranks):
            raise ValueError("Group ranks must be unique")
        object.__setattr__(self, "ranks", tuple(self.ranks))

    @property
    def size(self) -> int:
        return len(self.ranks)


@dataclass(frozen=True)
class ParallelMesh:
    nodes: int
    gpus_per_node: int
    pp_degree: int = 1
    # Explicit module-owned groups share the same registry and validation as
    # built-in groups. Their names/kinds do not implement parallel algorithms.
    extra_groups: tuple[GroupSpec, ...] = ()

    def __post_init__(self) -> None:
        for name in ("nodes", "gpus_per_node", "pp_degree"):
            _rank_value(getattr(self, name), name)
        if min(self.nodes, self.gpus_per_node, self.pp_degree) < 1:
            raise ValueError("Mesh dimensions must be positive")
        if self.nodes % self.pp_degree:
            raise ValueError("pp_degree must divide the number of nodes")
        extra = tuple(self.extra_groups)
        if any(not isinstance(group, GroupSpec) for group in extra):
            raise TypeError("extra_groups must contain GroupSpec values")
        if any(rank >= self.world_size for group in extra for rank in group.ranks):
            raise ValueError("Extra group contains a rank outside the mesh")
        # The supported process-group creation path uses ascending global-rank
        # order. Split vectors and peer metadata must describe that same order.
        if any(group.ranks != tuple(sorted(group.ranks)) for group in extra):
            raise ValueError("Extra group ranks must be in ascending global-rank order")
        object.__setattr__(self, "extra_groups", tuple(sorted(extra, key=lambda group: group.name)))
        names = [group.name for group in self.groups()]
        if len(names) != len(set(names)):
            raise ValueError("Group names must be unique, including built-in groups")

    @property
    def world_size(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def rank_hosts(self) -> Mapping[int, int]:
        """Physical host ids for this mesh's contiguous per-node rank layout."""
        return {rank: rank // self.gpus_per_node for rank in range(self.world_size)}

    @property
    def expert_dp_degree(self) -> int:
        return self.nodes // self.pp_degree

    @property
    def dense_dp_degree(self) -> int:
        return self.world_size // self.pp_degree

    def rank(self, replica: int, stage: int, local_rank: int) -> int:
        for name, value in (("replica", replica), ("stage", stage), ("local_rank", local_rank)):
            _rank_value(value, name)
        if not (0 <= replica < self.expert_dp_degree
                and 0 <= stage < self.pp_degree
                and 0 <= local_rank < self.gpus_per_node):
            raise ValueError("Coordinate outside mesh")
        return (replica * self.pp_degree + stage) * self.gpus_per_node + local_rank

    def coordinates(self, rank: int) -> tuple[int, int, int]:
        _rank_value(rank)
        if not 0 <= rank < self.world_size:
            raise ValueError("Rank outside mesh")
        node, local_rank = divmod(rank, self.gpus_per_node)
        replica, stage = divmod(node, self.pp_degree)
        return replica, stage, local_rank

    def groups(self) -> tuple[GroupSpec, ...]:
        result = [GroupSpec("world", "world", tuple(range(self.world_size)))]
        for node in range(self.nodes):
            start = node * self.gpus_per_node
            result.append(GroupSpec(f"ep/{node}", "ep", tuple(range(start, start + self.gpus_per_node))))
        for stage in range(self.pp_degree):
            for local_rank in range(self.gpus_per_node):
                result.append(GroupSpec(
                    f"expert_dp/{stage}/{local_rank}", "expert_dp",
                    tuple(self.rank(replica, stage, local_rank)
                          for replica in range(self.expert_dp_degree)),
                ))
            result.append(GroupSpec(
                f"dense_dp/{stage}", "dense_dp",
                tuple(self.rank(replica, stage, local_rank)
                      for replica in range(self.expert_dp_degree)
                      for local_rank in range(self.gpus_per_node)),
            ))
        for replica in range(self.expert_dp_degree):
            for local_rank in range(self.gpus_per_node):
                result.append(GroupSpec(
                    f"pp/{replica}/{local_rank}", "pp",
                    tuple(self.rank(replica, stage, local_rank) for stage in range(self.pp_degree)),
                ))
        return (*result, *self.extra_groups)

    def group_for_rank(self, kind: str, rank: int) -> GroupSpec:
        self.coordinates(rank)
        matches = [group for group in self.groups() if group.kind == kind and rank in group.ranks]
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind!r} group for rank {rank}")
        return matches[0]


@dataclass(frozen=True)
class P2PMessage:
    """One tensor transfer inside an atomic, same-peer P2P batch."""

    direction: str
    peer: int
    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if self.direction not in {"send", "recv"}:
            raise ValueError("P2P direction must be send or recv")
        _rank_value(self.peer, "P2P peer")
        for dimension in self.shape:
            _rank_value(dimension, "tensor dimension")
        object.__setattr__(self, "shape", tuple(self.shape))
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError("P2P dtype must be a nonempty string")


@dataclass(frozen=True)
class CommunicationCall:
    """A preflight declaration, not an implicit runtime communication.

    ``order`` is a globally assigned collective identifier; a rank may skip
    identifiers for groups it does not belong to. P2P calls use local sequence
    order; matching peer sequences are checked separately. Split lengths are
    measured along dimension zero, in group rank order. ``batch_p2p`` describes
    one atomic completion with ordered ``transfers`` to one peer, not several
    sequential communication completions. Both peers must use matching batch
    boundaries and complementary transfer order.
    """

    order: int
    group: str
    operation: str
    shape: tuple[int, ...]
    dtype: str
    root: int | None = None
    peer: int | None = None
    input_splits: tuple[int, ...] | None = None
    output_splits: tuple[int, ...] | None = None
    transfers: tuple[P2PMessage, ...] = ()
    fused: FusedOpContract | None = None
    domain: str = "device"

    def __post_init__(self) -> None:
        _rank_value(self.order, "communication order")
        if self.domain not in {"device", "cpu"}:
            raise ValueError("Communication domain must be 'device' or 'cpu'")
        if self.domain == "cpu" and self.operation not in {
            "reduce", "broadcast", "all_reduce_sum", "all_reduce_max",
        }:
            raise ValueError("CPU communication supports declared reduction/publication collectives")
        for name in ("group", "operation", "dtype"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a nonempty string")
        for dimension in self.shape:
            _rank_value(dimension, "tensor dimension")
        object.__setattr__(self, "shape", tuple(self.shape))
        for name in ("root", "peer"):
            value = getattr(self, name)
            if value is not None:
                _rank_value(value, name)
        for name in ("input_splits", "output_splits"):
            values = getattr(self, name)
            if values is not None:
                for value in values:
                    _rank_value(value, name)
                object.__setattr__(self, name, tuple(values))
        transfers = tuple(self.transfers)
        if any(not isinstance(message, P2PMessage) for message in transfers):
            raise TypeError("P2P batch transfers must be P2PMessage values")
        if self.operation == "batch_p2p":
            if len(transfers) < 2 or len({message.peer for message in transfers}) != 1:
                raise ValueError("Atomic P2P batches require at least two transfers to one peer")
            if (self.shape or self.dtype != "batch" or self.root is not None or self.peer is not None
                    or self.input_splits is not None or self.output_splits is not None):
                raise ValueError("P2P batch tensor signatures belong in transfers")
        elif transfers:
            raise ValueError("Only batch_p2p declarations can contain transfers")
        object.__setattr__(self, "transfers", transfers)
        if self.operation == "fused":
            if not isinstance(self.fused, FusedOpContract) or self.fused.group != self.group:
                raise ValueError("Fused calls require a matching group contract")
            if (self.shape or self.dtype != "fused" or self.root is not None or self.peer is not None
                    or self.input_splits is not None or self.output_splits is not None or transfers):
                raise ValueError("Fused signatures belong in the operation contract")
        elif self.fused is not None:
            raise ValueError("Only fused calls can contain a fused contract")


@dataclass(frozen=True)
class P2PTransfer:
    direction: str
    tensor: Any
    peer: int


def validate_splits(splits: Sequence[int] | None, count: int, size: int) -> None:
    if count < 0:
        raise ValueError("All-to-all tensors require at least one dimension")
    if splits is None:
        if count % size:
            raise ValueError("Equal all-to-all splits must divide dimension zero")
    else:
        for value in splits:
            _rank_value(value, "split size")
        if len(splits) != size or sum(splits) != count:
            raise ValueError("Split sizes must be nonnegative and sum to dimension zero")


def validate_manifests(
    groups: Sequence[GroupSpec], manifests: Mapping[int, Sequence[CommunicationCall]],
) -> None:
    """Check signatures, peer matching, launch order and completion barriers.

    Legacy calls and atomic same-peer P2P batches are completion-ordered.
    Adjacent launch-ordered fused contracts in one domain share a cohort;
    their local launches remain ordered without an inter-member completion
    barrier. Matched completions are collapsed, while launch nodes stay local.
    Cycles are rejected even if every pairwise tensor signature matches.

    This check covers communication dependencies, not arbitrary model callback
    dependencies or unreported communication inside an action.
    """
    manifests = {rank: tuple(calls) for rank, calls in manifests.items()}
    specs = {group.name: group for group in groups}
    if len(specs) != len(groups):
        raise ValueError("Duplicate group names")
    world = set(specs["world"].ranks) if "world" in specs else set(manifests)
    for rank in manifests:
        _rank_value(rank)
    if set(manifests) != world:
        raise ValueError("A manifest is required for every global rank")
    if any(set(spec.ranks) - world for spec in groups):
        raise ValueError("Every subgroup rank must belong to the declared world")
    # Keys include the local order rather than assuming matching peers assigned
    # the same number to their send and receive. Pair-index matching below is
    # valid even when peer-local order numbers differ or a pair is reused.
    completion_nodes: dict[tuple[int, int], tuple[Any, ...]] = {}
    p2p_operations = {"send", "recv", "batch_p2p"}
    supported = {"reduce", "broadcast", "all_reduce_sum", "all_reduce_max", "all_to_all", "fused", *p2p_operations}
    for rank, calls in manifests.items():
        orders = [call.order for call in calls]
        if orders != sorted(set(orders)):
            raise ValueError(f"Rank {rank} communication order is not strictly increasing")
        for call in calls:
            spec = specs.get(call.group)
            if spec is None or rank not in spec.ranks:
                raise ValueError(f"Rank {rank} is not a member of {call.group}")
            if call.operation not in supported or not call.dtype or any(n < 0 for n in call.shape):
                raise ValueError("Invalid communication signature")
            if call.operation in {"reduce", "broadcast"} and call.root not in spec.ranks:
                raise ValueError("Collective root is not in its group")
            if call.operation in {"send", "recv"} and (call.peer not in spec.ranks or call.peer == rank):
                raise ValueError("P2P peer must be another member of its group")
            if call.operation == "batch_p2p" and any(
                message.peer not in spec.ranks or message.peer == rank for message in call.transfers
            ):
                raise ValueError("P2P batch peer must be another member of its group")
    for spec in groups:
        sequences = {
            rank: [call for call in manifests[rank]
                   if call.group == spec.name and call.operation not in p2p_operations]
            for rank in spec.ranks
        }
        first = sequences[spec.ranks[0]]
        if any(len(calls) != len(first) for calls in sequences.values()):
            raise ValueError(f"Collective count mismatch for {spec.name}")
        for index, reference in enumerate(first):
            node = ("collective", spec.name, reference.order)
            for rank, calls in sequences.items():
                call = calls[index]
                completion_nodes[rank, call.order] = node
                signature = (call.order, call.operation, call.dtype, call.root, call.domain)
                expected = (reference.order, reference.operation, reference.dtype, reference.root, reference.domain)
                if signature != expected:
                    raise ValueError(f"Collective signature/order mismatch for {spec.name}")
                if call.fused != reference.fused:
                    raise ValueError(f"Fused protocol/signature mismatch for {spec.name}")
                if call.operation != "all_to_all" and call.shape != reference.shape:
                    raise ValueError(f"Collective shape mismatch for {spec.name}")
                if call.operation == "all_to_all":
                    validate_splits(call.input_splits, call.shape[0] if call.shape else -1, spec.size)
                    if call.output_splits is None or len(call.output_splits) != spec.size:
                        raise ValueError("All-to-all manifests require explicit output splits")
                    if any(count < 0 for count in call.output_splits):
                        raise ValueError("Split sizes cannot be negative")
                    if call.shape[1:] != reference.shape[1:]:
                        raise ValueError("All-to-all tensor tails differ")
            if reference.operation == "all_to_all":
                for source_index, source in enumerate(spec.ranks):
                    for destination_index, destination in enumerate(spec.ranks):
                        send = sequences[source][index].input_splits
                        receive = sequences[destination][index].output_splits
                        if send is None or receive is None or send[destination_index] != receive[source_index]:
                            raise ValueError(f"All-to-all split mismatch: {source} -> {destination}")
        for first_index, source in enumerate(spec.ranks):
            for destination in spec.ranks[first_index + 1:]:
                left = [call for call in manifests[source]
                        if call.group == spec.name and call.operation in p2p_operations
                        and (call.transfers[0].peer if call.transfers else call.peer) == destination]
                right = [call for call in manifests[destination]
                         if call.group == spec.name and call.operation in p2p_operations
                         and (call.transfers[0].peer if call.transfers else call.peer) == source]
                if len(left) != len(right):
                    raise ValueError(f"Unmatched P2P count: {source}, {destination}")
                for index, (send, receive) in enumerate(zip(left, right)):
                    if send.operation == "batch_p2p" or receive.operation == "batch_p2p":
                        if (send.operation != receive.operation or len(send.transfers) != len(receive.transfers)
                                or any(
                                    {a.direction, b.direction} != {"send", "recv"}
                                    or (a.shape, a.dtype) != (b.shape, b.dtype)
                                    for a, b in zip(send.transfers, receive.transfers)
                                )):
                            raise ValueError(f"P2P batch signature/order mismatch: {source}, {destination}")
                    elif ({send.operation, receive.operation} != {"send", "recv"}
                          or (send.shape, send.dtype) != (receive.shape, receive.dtype)):
                        raise ValueError(f"P2P signature mismatch: {source}, {destination}")
                    node = ("p2p", spec.name, source, destination, index)
                    completion_nodes[source, send.order] = node
                    completion_nodes[destination, receive.order] = node
    _validate_completion_order(manifests, completion_nodes)


def _validate_completion_order(
    manifests: Mapping[int, Sequence[CommunicationCall]],
    completion_nodes: Mapping[tuple[int, int], tuple[Any, ...]],
) -> None:
    dependencies: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {
        node: set() for node in completion_nodes.values()
    }
    for rank, calls in manifests.items():
        for domain in ("device", "cpu"):
            sequence = [call for call in calls if call.domain == domain]
            completion_predecessors = ordered_completion_predecessors([call.fused for call in sequence])
            previous_launch = None
            for index, call in enumerate(sequence):
                launch = ("launch", rank, call.order)
                done = completion_nodes[rank, call.order]
                dependencies[launch] = {
                    completion_nodes[rank, sequence[previous].order]
                    for previous in completion_predecessors[index]
                }
                if previous_launch is not None:
                    dependencies[launch].add(previous_launch)
                dependencies[done].add(launch)
                previous_launch = launch
    successors: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {node: [] for node in dependencies}
    indegrees = {node: len(deps) for node, deps in dependencies.items()}
    for node, deps in dependencies.items():
        for dependency in deps:
            successors[dependency].append(node)
    ready = [node for node, degree in indegrees.items() if degree == 0]
    visited = 0
    while ready:
        node = ready.pop()
        visited += 1
        for successor in successors[node]:
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                ready.append(successor)
    if visited != len(dependencies):
        blocked = sorted((repr(node) for node, degree in indegrees.items() if degree), key=str)
        raise ValueError(f"Global communication dependency cycle: {blocked}")

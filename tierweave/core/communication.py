"""Communication contracts, mesh metadata and pure manifest validation.

All ranks and roots are global ranks. This module owns no process groups or
execution state and does not import a tensor library.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .fused import FusedOpContract, ordered_completion_predecessors
from .topology import ResourceTopology


SHARD_COLLECTIVES = frozenset({"all_gather_into_tensor", "reduce_scatter"})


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
class GroupRegistry:
    """Algorithm-neutral, globally agreed process-group declarations.

    Group names identify distinct communication contexts, even when their
    participants are identical. ``kind`` is descriptive metadata; the runtime
    does not infer a module algorithm or parameter replication from it.
    Creation order is canonical: WORLD first, then group names. Rank order
    within each communicator is ascending global-rank order.
    """

    world_size: int
    groups: tuple[GroupSpec, ...] = ()

    def __post_init__(self) -> None:
        _rank_value(self.world_size, "world_size")
        if self.world_size < 1:
            raise ValueError("world_size must be positive")
        if isinstance(self.groups, (str, bytes)):
            raise TypeError("groups must contain GroupSpec values")
        groups = tuple(self.groups)
        if any(not isinstance(group, GroupSpec) for group in groups):
            raise TypeError("groups must contain GroupSpec values")
        if len({group.name for group in groups}) != len(groups):
            raise ValueError("Group names must be unique")
        for group in groups:
            if any(rank >= self.world_size for rank in group.ranks):
                raise ValueError("Group contains a rank outside the world")
            if group.ranks != tuple(sorted(group.ranks)):
                raise ValueError("Group ranks must be in ascending global-rank order")
        world = next((group for group in groups if group.name == "world"), None)
        if world is None:
            groups += (GroupSpec("world", "world", tuple(range(self.world_size))),)
        elif world.ranks != tuple(range(self.world_size)):
            raise ValueError("The world group must contain every global rank")
        object.__setattr__(self, "groups", tuple(sorted(groups, key=lambda group: (group.name != "world", group.name))))

    def resolve(self, name: str) -> GroupSpec:
        for group in self.groups:
            if group.name == name:
                return group
        raise KeyError(f"Unknown process group {name!r}")


@dataclass(frozen=True)
class PipelinePath:
    """One rank per stage, in execution order, with an explicit communicator.

    Paths preserve the current one-to-one PP boundary protocol. They do not
    redistribute tensors or describe module-internal parallelism. A singleton
    path needs no PP communicator; longer paths name a registered group.
    """

    ranks: tuple[int, ...]
    group: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.ranks, (str, bytes)):
            raise TypeError("Pipeline path ranks must be a sequence")
        ranks = tuple(self.ranks)
        if not ranks:
            raise ValueError("Pipeline paths cannot be empty")
        for rank in ranks:
            _rank_value(rank)
        if len(set(ranks)) != len(ranks):
            raise ValueError("Pipeline path ranks must be unique")
        if self.group is not None and (not isinstance(self.group, str) or not self.group.strip()):
            raise ValueError("Pipeline communicator must be a nonempty group name")
        if len(ranks) > 1 and self.group is None:
            raise ValueError("Multi-stage pipeline paths require a communicator group")
        object.__setattr__(self, "ranks", ranks)


@dataclass(frozen=True)
class ParallelTopology:
    """Independent group registry, PP paths and optional physical placement.

    Module participation is declared by each block's phase contract; parameter
    replication by each ParameterPlacement. Neither is inferred from a rank's
    pipeline path, a group label, or physical host placement. Paths currently
    cover every rank exactly once and have the same stage count. Different
    boundary distributions require an explicit adapter protocol, not an
    implicit conversion by this topology.
    """

    registry: GroupRegistry
    pipeline_paths: tuple[PipelinePath, ...] = ()
    topology: ResourceTopology | None = None
    _locations: tuple[tuple[int, int], ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.registry, GroupRegistry):
            raise TypeError("registry must be a GroupRegistry")
        if isinstance(self.pipeline_paths, (str, bytes)):
            raise TypeError("pipeline_paths must contain PipelinePath values")
        paths = tuple(self.pipeline_paths)
        if any(not isinstance(path, PipelinePath) for path in paths):
            raise TypeError("pipeline_paths must contain PipelinePath values")
        if not paths:
            paths = tuple(PipelinePath((rank,)) for rank in range(self.world_size))
        if len({len(path.ranks) for path in paths}) != 1:
            raise ValueError("Pipeline paths must have the same number of stages")
        ranks = tuple(rank for path in paths for rank in path.ranks)
        if len(ranks) != self.world_size or set(ranks) != set(range(self.world_size)):
            raise ValueError("Pipeline paths must cover every global rank exactly once")
        locations = [None] * self.world_size
        for index, path in enumerate(paths):
            if path.group is not None:
                try:
                    group = self.registry.resolve(path.group)
                except KeyError as error:
                    raise ValueError("Pipeline communicator is not registered") from error
                if group.ranks != tuple(sorted(path.ranks)):
                    raise ValueError("Pipeline communicator members must match its path")
            for stage, rank in enumerate(path.ranks):
                locations[rank] = (index, stage)
        object.__setattr__(self, "pipeline_paths", paths)
        object.__setattr__(self, "_locations", tuple(locations))
        if self.topology is not None:
            if not isinstance(self.topology, ResourceTopology):
                raise TypeError("topology must be a ResourceTopology")
            if self.topology.ranks != tuple(range(self.world_size)):
                raise ValueError("Resource topology must cover exactly the declared ranks")

    @property
    def world_size(self) -> int:
        return self.registry.world_size

    @property
    def pp_degree(self) -> int:
        return len(self.pipeline_paths[0].ranks)

    @property
    def pipeline_width(self) -> int:
        return len(self.pipeline_paths)

    @property
    def rank_hosts(self) -> Mapping[int, int]:
        return {} if self.topology is None else self.topology.rank_hosts

    def groups(self) -> tuple[GroupSpec, ...]:
        return self.registry.groups

    def _location(self, rank: int) -> tuple[int, int]:
        _rank_value(rank)
        if rank >= self.world_size:
            raise ValueError("Rank outside topology")
        return self._locations[rank]

    def stage_of(self, rank: int) -> int:
        return self._location(rank)[1]

    def path_index(self, rank: int) -> int:
        return self._location(rank)[0]

    def path_for_rank(self, rank: int) -> PipelinePath:
        return self.pipeline_paths[self.path_index(rank)]

    def group_for_rank(self, kind: str, rank: int) -> GroupSpec:
        """Convenience lookup only; plans reference explicit group names."""
        self._location(rank)
        matches = [group for group in self.groups() if group.kind == kind and rank in group.ranks]
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind!r} group for rank {rank}")
        return matches[0]


@dataclass(frozen=True)
class ParallelMesh:
    """Compatibility constructor for the original EP/DP/PP logical layout.

    The legacy nodes/gpus_per_node constructor supplies the old logical shape
    and its contiguous physical-host topology. Explicit logical construction
    never infers memory sharing or host placement from a parallelism axis.
    ``to_topology`` lowers this preset into neutral groups and explicit paths;
    training policies consume those relationships without interpreting EP.
    """

    nodes: int | None = None
    gpus_per_node: int | None = None
    pp_degree: int = 1
    # Explicit module-owned groups share the same registry and validation as
    # built-in groups. Their names/kinds do not implement parallel algorithms.
    extra_groups: tuple[GroupSpec, ...] = ()
    logical_shape: tuple[int, int, int] | None = field(default=None, kw_only=True)
    rank_order: tuple[int, ...] | None = field(default=None, kw_only=True)
    topology: ResourceTopology | None = field(default=None, kw_only=True)
    _shape: tuple[int, int, int] = field(init=False, repr=False, compare=False)
    _coordinates: tuple[tuple[int, int, int], ...] = field(init=False, repr=False, compare=False)
    _parallel: ParallelTopology = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _rank_value(self.pp_degree, "pp_degree")
        if self.pp_degree < 1:
            raise ValueError("Mesh dimensions must be positive")
        declared_shape = None
        if self.logical_shape is not None:
            if (isinstance(self.logical_shape, (str, bytes))
                    or not isinstance(self.logical_shape, Sequence) or len(self.logical_shape) != 3):
                raise ValueError("logical_shape must contain expert replicas, pipeline stages and expert lanes")
            declared_shape = tuple(self.logical_shape)
            for dimension in declared_shape:
                _rank_value(dimension, "logical dimension")
            if min(declared_shape) < 1:
                raise ValueError("Logical dimensions must be positive")
        legacy = self.nodes is not None or self.gpus_per_node is not None
        if legacy:
            for name in ("nodes", "gpus_per_node"):
                _rank_value(getattr(self, name), name)
            if min(self.nodes, self.gpus_per_node) < 1:
                raise ValueError("Mesh dimensions must be positive")
            if self.nodes % self.pp_degree:
                raise ValueError("pp_degree must divide legacy nodes; use from_logical_shape for independent topology")
            shape = (self.nodes // self.pp_degree, self.pp_degree, self.gpus_per_node)
            if declared_shape is not None and declared_shape != shape:
                raise ValueError("Logical shape conflicts with the legacy mesh dimensions")
        else:
            if declared_shape is None:
                raise ValueError("Explicit meshes require logical_shape=(expert replicas, pipeline stages, expert lanes)")
            shape = declared_shape
            if shape[1] != self.pp_degree:
                raise ValueError("Logical dimensions must be positive and agree with pp_degree")
        # Keep an implicit legacy shape implicit so dataclasses.replace can
        # change pp_degree without carrying the old inferred dimensions.
        object.__setattr__(self, "logical_shape", declared_shape)
        object.__setattr__(self, "_shape", shape)
        if self.rank_order is None:
            ranks = tuple(range(self.world_size))
        else:
            if isinstance(self.rank_order, (str, bytes)) or not isinstance(self.rank_order, Sequence):
                raise TypeError("rank_order must be an ordered sequence of global ranks")
            ranks = tuple(self.rank_order)
            for rank in ranks:
                _rank_value(rank)
            if len(ranks) != self.world_size or set(ranks) != set(range(self.world_size)):
                raise ValueError("rank_order must be a permutation of every global rank")
        object.__setattr__(self, "rank_order", ranks)
        coordinates = [None] * self.world_size
        for position, rank in enumerate(ranks):
            group, lane = divmod(position, self.ep_degree)
            replica, stage = divmod(group, self.pp_degree)
            coordinates[rank] = (replica, stage, lane)
        object.__setattr__(self, "_coordinates", tuple(coordinates))
        topology = self.topology
        if topology is None and legacy:
            topology = ResourceTopology.from_hosts({rank: rank // self.gpus_per_node for rank in ranks})
        if topology is not None:
            if not isinstance(topology, ResourceTopology):
                raise TypeError("topology must be a ResourceTopology")
            if topology.ranks != tuple(range(self.world_size)):
                raise ValueError("Resource topology must cover exactly the mesh ranks")
        object.__setattr__(self, "topology", topology)
        extra = tuple(self.extra_groups)
        if any(not isinstance(group, GroupSpec) for group in extra):
            raise TypeError("extra_groups must contain GroupSpec values")
        if any(rank >= self.world_size for group in extra for rank in group.ranks):
            raise ValueError("Extra group contains a rank outside the mesh")
        # Process groups and split vectors use global-rank order, independently
        # of logical pipeline stage order. Peers are resolved through rank().
        if any(group.ranks != tuple(sorted(group.ranks)) for group in extra):
            raise ValueError("Extra group ranks must be in ascending global-rank order")
        object.__setattr__(self, "extra_groups", tuple(sorted(extra, key=lambda group: group.name)))
        names = [group.name for group in self.groups()]
        if len(names) != len(set(names)):
            raise ValueError("Group names must be unique, including built-in groups")
        object.__setattr__(self, "_parallel", ParallelTopology(
            GroupRegistry(self.world_size, self.groups()), self._build_pipeline_paths(), self.topology,
        ))

    @classmethod
    def from_logical_shape(
        cls, *, expert_dp_degree: int, pp_degree: int = 1, ep_degree: int = 1,
        rank_order: Sequence[int] | None = None, topology: ResourceTopology | None = None,
        extra_groups: Sequence[GroupSpec] = (),
    ) -> ParallelMesh:
        """Map logical axes onto ranks without assigning a physical machine shape.

        rank_order enumerates global ranks in replica/stage/expert-lane order.
        Without topology, memory domains and physical hosts remain unspecified.
        """
        return cls(pp_degree=pp_degree, extra_groups=tuple(extra_groups),
                   logical_shape=(expert_dp_degree, pp_degree, ep_degree),
                   rank_order=rank_order, topology=topology)

    @property
    def world_size(self) -> int:
        return self.shape[0] * self.shape[1] * self.shape[2]

    @property
    def shape(self) -> tuple[int, int, int]:
        """Canonical logical (expert replicas, pipeline stages, expert lanes)."""
        return self._shape

    @property
    def rank_hosts(self) -> Mapping[int, int]:
        """Declared physical placement, empty when no topology supplies it."""
        return {} if self.topology is None else self.topology.rank_hosts

    @property
    def expert_dp_degree(self) -> int:
        return self.shape[0]

    @property
    def ep_degree(self) -> int:
        return self.shape[2]

    @property
    def dense_dp_degree(self) -> int:
        return self.expert_dp_degree * self.ep_degree

    def rank(self, replica: int, stage: int, local_rank: int) -> int:
        for name, value in (("replica", replica), ("stage", stage), ("local_rank", local_rank)):
            _rank_value(value, name)
        if not (0 <= replica < self.expert_dp_degree
                and 0 <= stage < self.pp_degree
                and 0 <= local_rank < self.ep_degree):
            raise ValueError("Coordinate outside mesh")
        return self.rank_order[(replica * self.pp_degree + stage) * self.ep_degree + local_rank]

    def coordinates(self, rank: int) -> tuple[int, int, int]:
        _rank_value(rank)
        if not 0 <= rank < self.world_size:
            raise ValueError("Rank outside mesh")
        return self._coordinates[rank]

    def _build_pipeline_paths(self) -> tuple[PipelinePath, ...]:
        return tuple(PipelinePath(
            tuple(self.rank(replica, stage, lane) for stage in range(self.pp_degree)),
            f"pp/{replica}/{lane}",
        ) for replica in range(self.expert_dp_degree) for lane in range(self.ep_degree))

    @property
    def pipeline_paths(self) -> tuple[PipelinePath, ...]:
        return self._parallel.pipeline_paths

    @property
    def pipeline_width(self) -> int:
        return self.expert_dp_degree * self.ep_degree

    def stage_of(self, rank: int) -> int:
        return self.coordinates(rank)[1]

    def path_index(self, rank: int) -> int:
        replica, _, lane = self.coordinates(rank)
        return replica * self.ep_degree + lane

    def path_for_rank(self, rank: int) -> PipelinePath:
        return self.pipeline_paths[self.path_index(rank)]

    def to_topology(self) -> ParallelTopology:
        """Preserve paths, members and names while canonicalizing group order."""
        return self._parallel

    def groups(self) -> tuple[GroupSpec, ...]:
        result = [GroupSpec("world", "world", tuple(range(self.world_size)))]
        for replica in range(self.expert_dp_degree):
            for stage in range(self.pp_degree):
                group_id = replica * self.pp_degree + stage
                result.append(GroupSpec(f"ep/{group_id}", "ep", tuple(sorted(
                    self.rank(replica, stage, lane) for lane in range(self.ep_degree)
                ))))
        for stage in range(self.pp_degree):
            for lane in range(self.ep_degree):
                result.append(GroupSpec(
                    f"expert_dp/{stage}/{lane}", "expert_dp",
                    tuple(sorted(self.rank(replica, stage, lane)
                                 for replica in range(self.expert_dp_degree))),
                ))
            result.append(GroupSpec(
                f"dense_dp/{stage}", "dense_dp",
                tuple(sorted(self.rank(replica, stage, lane)
                             for replica in range(self.expert_dp_degree)
                             for lane in range(self.ep_degree))),
            ))
        for replica in range(self.expert_dp_degree):
            for lane in range(self.ep_degree):
                result.append(GroupSpec(
                    f"pp/{replica}/{lane}", "pp",
                    tuple(sorted(self.rank(replica, stage, lane) for stage in range(self.pp_degree))),
                ))
        return (*result, *self.extra_groups)

    def group_for_rank(self, kind: str, rank: int) -> GroupSpec:
        self.coordinates(rank)
        matches = [group for group in self.groups() if group.kind == kind and rank in group.ranks]
        if len(matches) != 1:
            raise ValueError(f"Expected one {kind!r} group for rank {rank}")
        return matches[0]


ParallelLayout = ParallelMesh | ParallelTopology


def as_parallel_topology(layout: ParallelLayout) -> ParallelTopology:
    """Normalize compatibility presets once at an application boundary."""
    if isinstance(layout, ParallelTopology):
        return layout
    if isinstance(layout, ParallelMesh):
        return layout.to_topology()
    raise TypeError("layout must be a ParallelTopology or ParallelMesh")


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

    ``communication_queue`` opts ordinary device calls into an independently
    scheduled process-group queue. It asserts that the compiler has represented
    real buffer/version dependencies; a different group alone proves no such
    independence. Unknown/custom work keeps the conservative ``None`` boundary.

    ``coalesced`` declares one atomic completion for multiple same-operation
    device collectives. Members retain their original global ordinals, roots
    and tensor signatures; all participants agree the same batch boundaries.
    The first member supplies the outer ordinal. This does not pack tensors.

    For equal-size shard collectives, ``shape`` describes the input and
    ``output_shape`` the result. Dimension zero is concatenated or split in
    ``rank_order``. Reduce-scatter declares a sum and may reserve scratch
    bytes for an implementation that needs a temporary input copy.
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
    communication_queue: str | None = None
    # An atomic completion for ordered collectives, without packing their data.
    # Child ordinals remain visible for certification and plan inspection.
    coalesced: tuple[CommunicationCall, ...] = ()
    output_shape: tuple[int, ...] | None = None
    rank_order: tuple[int, ...] | None = None
    reduction: str | None = None
    temporary_bytes: int = 0

    def __post_init__(self) -> None:
        _rank_value(self.order, "communication order")
        if self.domain not in {"device", "cpu"}:
            raise ValueError("Communication domain must be 'device' or 'cpu'")
        if self.communication_queue is not None and (
            not isinstance(self.communication_queue, str) or not self.communication_queue.strip()
            or self.communication_queue != self.group or self.domain != "device"
            or self.operation == "fused" or self.fused is not None
        ):
            raise ValueError("Communication queue must name the ordinary device call's process group")
        if self.domain == "cpu" and self.operation not in {
            "reduce", "broadcast", "all_reduce_sum", "all_reduce_max", *SHARD_COLLECTIVES,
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
        _rank_value(self.temporary_bytes, "temporary_bytes")
        if self.operation in SHARD_COLLECTIVES:
            self._validate_shard_collective()
        elif (self.output_shape is not None or self.rank_order is not None
              or self.reduction is not None or self.temporary_bytes):
            raise ValueError("Only shard collectives can declare shard metadata")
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
        coalesced = tuple(self.coalesced)
        if self.operation == "coalesced":
            if len(coalesced) < 2 or any(not isinstance(call, CommunicationCall) for call in coalesced):
                raise ValueError("Coalesced collectives require at least two CommunicationCall members")
            if (self.shape or self.root is not None or self.peer is not None
                    or self.input_splits is not None or self.output_splits is not None
                    or self.transfers or self.fused is not None or self.domain != "device"
                    or self.communication_queue != self.group):
                raise ValueError("Coalesced collective signatures belong in their device members")
            first = coalesced[0]
            orders = tuple(call.order for call in coalesced)
            if orders != tuple(sorted(set(orders))) or self.order != orders[0]:
                raise ValueError("Coalesced member ordinals must increase from the batch ordinal")
            for call in coalesced:
                if (call.operation not in {"reduce", "broadcast", "all_reduce_sum", "all_reduce_max"}
                        or call.operation != first.operation or call.group != self.group
                        or call.dtype != self.dtype or call.domain != "device"
                        or call.communication_queue != self.group or call.coalesced
                        or call.fused is not None or call.transfers or call.peer is not None
                        or call.input_splits is not None or call.output_splits is not None):
                    raise ValueError("Coalesced members must share group, operation, dtype and device queue")
                if ((call.operation in {"reduce", "broadcast"}) != (call.root is not None)):
                    raise ValueError("Coalesced member roots must match their collective operation")
        elif coalesced:
            raise ValueError("Only coalesced declarations can contain collective members")
        object.__setattr__(self, "coalesced", coalesced)

    def _validate_shard_collective(self) -> None:
        if (self.root is not None or self.peer is not None
                or self.input_splits is not None or self.output_splits is not None):
            raise ValueError("Equal-size shard collectives cannot declare roots, peers or split sizes")
        for name in ("output_shape", "rank_order"):
            values = getattr(self, name)
            if not isinstance(values, (tuple, list)) or not values:
                raise ValueError(f"{self.operation} requires a nonempty {name}")
            for value in values:
                _rank_value(value, name)
            object.__setattr__(self, name, tuple(values))
        if len(set(self.rank_order)) != len(self.rank_order):
            raise ValueError("Shard rank_order must contain unique ranks")
        if not self.shape or 0 in self.shape or 0 in self.output_shape:
            raise ValueError("Shard collective shapes require positive dimensions")
        if self.operation == "reduce_scatter":
            if self.reduction != "sum":
                raise ValueError("reduce_scatter requires reduction='sum'")
            shard, full = self.output_shape, self.shape
        else:
            if self.reduction is not None or self.temporary_bytes:
                raise ValueError("all_gather_into_tensor cannot declare a reduction or temporary_bytes")
            shard, full = self.shape, self.output_shape
        if full != (shard[0] * len(self.rank_order), *shard[1:]):
            raise ValueError(f"{self.operation} input/output shapes must match equal shards along dimension zero")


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


def _peer_pairs(spec: GroupSpec, directed: Mapping[tuple[int, int], Sequence[CommunicationCall]]):
    """Include one-sided declarations and preserve group order for deterministic diagnostics."""
    if not directed:
        return
    position = {rank: i for i, rank in enumerate(spec.ranks)}
    pairs = set()
    for source, destination in directed:
        i, j = position[source], position[destination]
        pairs.add((i, j) if i < j else (j, i))
    for i, j in sorted(pairs):
        yield spec.ranks[i], spec.ranks[j]


def validate_manifests(
    groups: Sequence[GroupSpec], manifests: Mapping[int, Sequence[CommunicationCall]],
    *, communication_concurrency: bool = True,
) -> None:
    """Check signatures, peer matching, launch order and completion barriers.

    Legacy calls and unqueued atomic same-peer P2P batches are completion-ordered.
    Explicit ordinary queues preserve queue FIFO and global launch order; the
    negotiated serial mode restores their domain-wide completion chain.
    Adjacent launch-ordered fused contracts in one domain share a cohort;
    their local launches remain ordered without an inter-member completion
    barrier. Matched completions are collapsed, while launch nodes stay local.
    Cycles are rejected even if every pairwise tensor signature matches.

    This check covers communication dependencies, not arbitrary model callback
    dependencies or unreported communication inside an action.
    """
    if type(communication_concurrency) is not bool:
        raise TypeError("Communication concurrency must be a bool")
    manifests = {rank: tuple(calls) for rank, calls in manifests.items()}
    specs = {group.name: group for group in groups}
    if len(specs) != len(groups):
        raise ValueError("Duplicate group names")
    world = set(specs["world"].ranks) if "world" in specs else set(manifests)
    for rank in manifests:
        _rank_value(rank)
    if set(manifests) != world:
        raise ValueError("A manifest is required for every global rank")
    # The per-group sequences also index membership, including idle ranks.
    collectives = {spec.name: {rank: [] for rank in spec.ranks} for spec in groups}
    peers = {spec.name: defaultdict(list) for spec in groups}
    if any(not world.issuperset(members) for members in collectives.values()):
        raise ValueError("Every subgroup rank must belong to the declared world")
    # Keys include the local order rather than assuming matching peers assigned
    # the same number to their send and receive. Pair-index matching below is
    # valid even when peer-local order numbers differ or a pair is reused.
    completion_nodes: dict[tuple[int, int], tuple[Any, ...]] = {}
    p2p_operations = {"send", "recv", "batch_p2p"}
    supported = {"reduce", "broadcast", "all_reduce_sum", "all_reduce_max", "all_to_all",
                 "fused", "coalesced", *p2p_operations, *SHARD_COLLECTIVES}
    for rank, calls in manifests.items():
        orders = [call.order for call in calls]
        if orders != sorted(set(orders)):
            raise ValueError(f"Rank {rank} communication order is not strictly increasing")
        expanded_orders = [member.order for call in calls for member in (call.coalesced or (call,))]
        if len(expanded_orders) != len(set(expanded_orders)):
            raise ValueError(f"Rank {rank} coalesced member order overlaps communication")
        for domain in ("device", "cpu"):
            domain_orders = [member.order for call in calls if call.domain == domain
                             for member in (call.coalesced or (call,))]
            if domain_orders != sorted(domain_orders):
                raise ValueError(f"Rank {rank} coalesced members reorder communication")
        for call in calls:
            spec = specs.get(call.group)
            members = collectives.get(call.group)
            if members is None or rank not in members:
                raise ValueError(f"Rank {rank} is not a member of {call.group}")
            if call.operation not in supported or not call.dtype or any(n < 0 for n in call.shape):
                raise ValueError("Invalid communication signature")
            if call.operation in SHARD_COLLECTIVES and call.rank_order != spec.ranks:
                raise ValueError(f"Shard rank_order differs from process group {spec.name}")
            if call.operation in {"reduce", "broadcast"} and call.root not in members:
                raise ValueError("Collective root is not in its group")
            if any(member.operation in {"reduce", "broadcast"} and member.root not in members
                   for member in call.coalesced):
                raise ValueError("Coalesced collective root is not in its group")
            if call.operation in {"send", "recv"} and (call.peer not in members or call.peer == rank):
                raise ValueError("P2P peer must be another member of its group")
            if call.operation == "batch_p2p" and any(
                message.peer not in members or message.peer == rank for message in call.transfers
            ):
                raise ValueError("P2P batch peer must be another member of its group")
            if call.operation in p2p_operations:
                peer = call.transfers[0].peer if call.transfers else call.peer
                peers[call.group][rank, peer].append(call)
            else:
                members[rank].append(call)
    for spec in groups:
        sequences = collectives[spec.name]
        first = sequences[spec.ranks[0]]
        if any(len(calls) != len(first) for calls in sequences.values()):
            raise ValueError(f"Collective count mismatch for {spec.name}")
        for index, reference in enumerate(first):
            node = ("collective", spec.name, reference.order)
            for rank, calls in sequences.items():
                call = calls[index]
                completion_nodes[rank, call.order] = node
                signature = (call.order, call.operation, call.dtype, call.root, call.domain, call.communication_queue)
                expected = (reference.order, reference.operation, reference.dtype, reference.root,
                            reference.domain, reference.communication_queue)
                if signature != expected:
                    raise ValueError(f"Collective signature/order mismatch for {spec.name}")
                if call.fused != reference.fused:
                    raise ValueError(f"Fused protocol/signature mismatch for {spec.name}")
                if call.coalesced != reference.coalesced:
                    raise ValueError(f"Coalesced collective members/boundaries mismatch for {spec.name}")
                if call.operation != "all_to_all" and call.shape != reference.shape:
                    raise ValueError(f"Collective shape mismatch for {spec.name}")
                if call.operation in SHARD_COLLECTIVES and call != reference:
                    raise ValueError(f"Shard collective output, reduction or temporary_bytes mismatch for {spec.name}")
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
        for source, destination in _peer_pairs(spec, peers[spec.name]):
            left = peers[spec.name].get((source, destination), ())
            right = peers[spec.name].get((destination, source), ())
            if len(left) != len(right):
                raise ValueError(f"Unmatched P2P count: {source}, {destination}")
            for index, (send, receive) in enumerate(zip(left, right)):
                if send.domain != receive.domain or send.communication_queue != receive.communication_queue:
                    raise ValueError(f"P2P communication queue/domain mismatch: {source}, {destination}")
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
    _validate_completion_order(manifests, completion_nodes, communication_concurrency=communication_concurrency)


def _validate_completion_order(
    manifests: Mapping[int, Sequence[CommunicationCall]],
    completion_nodes: Mapping[tuple[int, int], tuple[Any, ...]],
    *, communication_concurrency: bool = True,
) -> None:
    dependencies: dict[tuple[Any, ...], set[tuple[Any, ...]]] = {
        node: set() for node in completion_nodes.values()
    }
    for rank, calls in manifests.items():
        for domain in ("device", "cpu"):
            sequence = [call for call in calls if call.domain == domain]
            completion_predecessors = ordered_completion_predecessors(
                [call.fused for call in sequence], [call.communication_queue for call in sequence],
                concurrent=communication_concurrency,
            )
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

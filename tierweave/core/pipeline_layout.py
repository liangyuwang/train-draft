"""Immutable logical chunks hosted by a physical pipeline topology.

This contract describes placement only. Schedule selection, graph lowering and
profile-driven partitioning belong to their callers. Chunk counts are uniform;
their invocation counts, storage and execution costs need not be.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math

from .communication import ParallelLayout, ParallelTopology, as_parallel_topology


PipelineChunks = tuple[tuple[tuple[str, ...], ...], ...]


def _integer(value: int, name: str, *, positive: bool = False) -> None:
    if type(value) is not int or value < int(positive):
        raise ValueError(f"{name} must be a {'positive' if positive else 'nonnegative'} integer")


def normalize_pipeline_chunks(virtual_chunks: int, chunks: Sequence) -> PipelineChunks:
    """Freeze rank/chunk invocation IDs, independently of the physical topology.

    Empty metadata is valid for low-level callback plans. Integrated training
    additionally requires an invocation registry when more than one chunk is
    hosted per rank.
    """
    _integer(virtual_chunks, "virtual_chunks", positive=True)
    if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
        raise TypeError("chunks must be an ordered rank-indexed sequence")
    result = []
    for row in chunks:
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence):
            raise TypeError("Each rank's chunks must be an ordered sequence")
        if len(row) != virtual_chunks:
            raise ValueError("Every rank must have exactly virtual_chunks chunks")
        frozen = []
        for chunk in row:
            if isinstance(chunk, (str, bytes)) or not isinstance(chunk, Sequence):
                raise TypeError("Each chunk must list invocation IDs in forward order")
            if not chunk or any(not isinstance(name, str) or not name for name in chunk):
                raise ValueError("Chunks must contain nonempty invocation IDs")
            frozen.append(tuple(chunk))
        names = tuple(name for chunk in frozen for name in chunk)
        if len(set(names)) != len(names):
            raise ValueError("Invocation IDs must be unique across a rank's chunks")
        result.append(tuple(frozen))
    return tuple(result)


def normalize_stage_costs(
    costs: Sequence[Sequence[float]], logical_stages: int | None = None,
) -> tuple[tuple[float, float], ...]:
    """Freeze optional per-logical-stage forward/backward ordering estimates."""
    if isinstance(costs, (str, bytes)) or not isinstance(costs, Sequence):
        raise TypeError("stage_costs must be an ordered sequence of forward/backward pairs")
    if logical_stages is not None:
        _integer(logical_stages, "logical_stages", positive=True)
        if costs and len(costs) != logical_stages:
            raise ValueError("stage_costs must describe every logical pipeline stage")
    result = []
    for pair in costs:
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError("Each stage cost must contain forward and backward estimates")
        values = []
        for value in pair:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("Stage costs must be finite nonnegative numbers")
            try:
                converted = float(value)
            except OverflowError as error:
                raise ValueError("Stage costs must be finite nonnegative numbers") from error
            if not math.isfinite(converted) or converted < 0:
                raise ValueError("Stage costs must be finite nonnegative numbers")
            values.append(converted)
        result.append(tuple(values))
    return tuple(result)


@dataclass(frozen=True)
class PipelineLayout:
    """Logical stage ``chunk * physical_stages + position`` on every PP path.

    ``chunks[global_rank][local_chunk]`` optionally declares complete invocation
    IDs in forward order. Its absence describes only placement coordinates for
    low-level callback plans. All stored values are immutable and pickle-friendly.
    """

    topology: ParallelLayout
    virtual_chunks: int = 1
    chunks: PipelineChunks = ()

    def __post_init__(self) -> None:
        topology = as_parallel_topology(self.topology)
        chunks = normalize_pipeline_chunks(self.virtual_chunks, self.chunks)
        if chunks and len(chunks) != topology.world_size:
            raise ValueError("Chunk registry must describe every global rank exactly once")
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "chunks", chunks)

    @property
    def physical_stages(self) -> int:
        return self.topology.pp_degree

    @property
    def logical_stages(self) -> int:
        return self.physical_stages * self.virtual_chunks

    def physical_stage(self, logical_stage: int) -> int:
        _integer(logical_stage, "logical stage")
        if logical_stage >= self.logical_stages:
            raise ValueError("Logical stage outside pipeline layout")
        return logical_stage % self.physical_stages

    def stage_for_chunk(self, rank: int, chunk: int) -> int:
        _integer(chunk, "chunk")
        if chunk >= self.virtual_chunks:
            raise ValueError("Chunk outside pipeline layout")
        return self.topology.stage_of(rank) + chunk * self.physical_stages

    def stages_for_rank(self, rank: int) -> tuple[int, ...]:
        position = self.topology.stage_of(rank)
        return tuple(position + chunk * self.physical_stages for chunk in range(self.virtual_chunks))

    @property
    def rank_stages(self) -> dict[int, tuple[int, ...]]:
        """A fresh mapping suitable for bucket planning; mutation cannot alter this layout."""
        return {rank: self.stages_for_rank(rank) for rank in range(self.topology.world_size)}

    def rank_for_stage(self, path_index: int, logical_stage: int) -> int:
        _integer(path_index, "pipeline path")
        if path_index >= self.topology.pipeline_width:
            raise ValueError("Pipeline path outside topology")
        return self.topology.pipeline_paths[path_index].ranks[self.physical_stage(logical_stage)]

    def hosts(self, rank: int, logical_stage: int) -> bool:
        position = self.topology.stage_of(rank)
        _integer(logical_stage, "logical stage")
        return logical_stage < self.logical_stages and logical_stage % self.physical_stages == position

    def chunks_for_rank(self, rank: int) -> dict[int, tuple[str, ...]]:
        stages = self.stages_for_rank(rank)
        return dict(zip(stages, self.chunks[rank])) if self.chunks else {}

    def invocation_stages(self, rank: int) -> dict[str, int]:
        return {name: stage for stage, names in self.chunks_for_rank(rank).items() for name in names}

    def validate_invocations(self, rank: int, invocation_ids: Sequence[str]) -> None:
        self.topology.stage_of(rank)
        if not self.chunks:
            if self.virtual_chunks > 1:
                raise ValueError("VPP requires an explicit chunk registry for every rank")
            return
        expected = tuple(name for chunk in self.chunks[rank] for name in chunk)
        if tuple(invocation_ids) != expected:
            raise ValueError("Local invocations must concatenate the declared pipeline chunks in order")

    def validate_hosted_stages(self, rank_stages: Mapping[int, Sequence[int]]) -> None:
        """Validate storage declarations, permitting parameterless chunk omissions."""
        for rank, stages in rank_stages.items():
            if any(not self.hosts(rank, stage) for stage in stages):
                raise ValueError("Bucket layout hosted stages differ from the pipeline mapping")

    def require_topology(self, topology: ParallelLayout) -> ParallelTopology:
        canonical = as_parallel_topology(topology)
        if canonical != self.topology:
            raise ValueError("Pipeline layout topology differs from the communicator topology")
        return canonical

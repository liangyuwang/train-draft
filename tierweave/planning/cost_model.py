"""Shared segment accounting; schedule liveness and placement stay in planners.

All quantities describe declared payloads. Gradients are device resident and
authoritative master/optimizer state is on CPU. A rank may aggregate several
segments, but its shared windows must be counted only once.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from .profiles import BandwidthProfile, InvocationProfile, ParameterProfile


@dataclass(frozen=True)
class SegmentProfile:
    """Immutable work and storage summary independent of a pipeline schedule."""

    start: int
    stop: int
    invocations: tuple[str, ...]
    parameters: tuple[str, ...]
    resident_weight_bytes: int
    gradient_bytes: int
    retained_weight_bytes: int
    streaming_bytes_by_dtype: tuple[tuple[str, int], ...]
    activation_bytes: int
    compute_workspace_bytes: int
    optimizer_workspace_bytes: int
    cpu_weight_backing_bytes: int
    cpu_optimizer_bytes_unsharded: int
    input_bytes: int
    output_bytes: int
    forward_seconds: float
    backward_seconds: float
    h2d_bytes_per_phase: int

    @property
    def pipeline_bytes_per_phase(self) -> int:
        # The model input is a memory payload, not a PP wire boundary.
        return (self.input_bytes if self.start else 0) + self.output_bytes


@dataclass(frozen=True)
class SegmentCost:
    forward_seconds: float
    backward_seconds: float
    h2d_bytes_per_microbatch: int
    pipeline_bytes_per_microbatch: int


class ProfileModel:
    """Validated profiles, shared-parameter affinity and cached pure summaries."""

    def __init__(
        self, parameters: Sequence[ParameterProfile], invocations: Sequence[InvocationProfile],
        residency: Mapping[str, str], *, input_bytes: int = 0,
    ) -> None:
        if any(not isinstance(item, ParameterProfile) for item in parameters):
            raise TypeError("parameters must contain ParameterProfile values")
        if any(not isinstance(item, InvocationProfile) for item in invocations):
            raise TypeError("invocations must contain InvocationProfile values")
        parameter_map = {parameter.id: parameter for parameter in parameters}
        if len(parameter_map) != len(parameters):
            raise ValueError("Parameter ids must be unique")
        self.invocations = tuple(invocations)
        if not self.invocations or len({call.id for call in self.invocations}) != len(self.invocations):
            raise ValueError("Invocation ids must be unique and nonempty")
        if set(residency) - parameter_map.keys():
            raise ValueError("Residency references unknown parameters")
        first, last = {}, {}
        for index, call in enumerate(self.invocations):
            for key in call.parameters:
                if key not in parameter_map:
                    raise ValueError(f"Invocation {call.id} references unknown parameter {key}")
                first.setdefault(key, index)
                last[key] = index
        if parameter_map.keys() != first.keys():
            raise ValueError("Every parameter profile must be used by an invocation")
        self.parameters = MappingProxyType(parameter_map)
        self.residency = MappingProxyType(dict(residency))
        self.input_bytes = input_bytes
        self.legal_cuts = tuple(cut for cut in range(len(self.invocations) + 1)
                                if not any(first[key] < cut <= last[key] for key in first))
        self._segments: dict[tuple[int, int], SegmentProfile] = {}

    def segment(self, start: int, stop: int) -> SegmentProfile:
        if not 0 <= start < stop <= len(self.invocations):
            raise ValueError("A segment must be a nonempty invocation interval")
        interval = start, stop
        if interval not in self._segments:
            self._segments[interval] = self._summarize(start, stop)
        return self._segments[interval]

    def _summarize(self, start: int, stop: int) -> SegmentProfile:
        calls = self.invocations[start:stop]
        keys = {key for call in calls for key in call.parameters}
        streamed = {key for key in keys if self.residency.get(key, "resident") == "streamed"}
        cached = {key for call in calls if call.activation_policy == "retain"
                  for key in call.parameters if key in streamed}
        uncached = streamed - cached
        working_sets = tuple(sum(self.parameters[key].weight_bytes for key in call.parameters
                                 if key in uncached) for call in calls)
        dtypes = sorted({self.parameters[key].weight_dtype for key in uncached})
        by_dtype = tuple((dtype, max(sum(self.parameters[key].weight_bytes for key in call.parameters
            if key in uncached and self.parameters[key].weight_dtype == dtype) for call in calls))
            for dtype in dtypes)
        return SegmentProfile(
            start=start, stop=stop, invocations=tuple(call.id for call in calls), parameters=tuple(sorted(keys)),
            resident_weight_bytes=sum(self.parameters[key].weight_bytes for key in keys - streamed),
            gradient_bytes=sum(self.parameters[key].gradient_bytes for key in keys),
            retained_weight_bytes=sum(self.parameters[key].weight_bytes for key in cached),
            streaming_bytes_by_dtype=by_dtype,
            activation_bytes=sum(call.activation_bytes for call in calls),
            compute_workspace_bytes=max(call.workspace_bytes for call in calls),
            # Complete parameters may share a bucket. A largest-parameter bound
            # is insufficient without an explicit bucket-layout profile.
            optimizer_workspace_bytes=sum(self.parameters[key].optimizer_workspace_bytes for key in keys),
            # The runtime keeps CPU compute-weight backing for resident weights too.
            cpu_weight_backing_bytes=sum(self.parameters[key].weight_bytes for key in keys),
            cpu_optimizer_bytes_unsharded=sum(self.parameters[key].optimizer_state_bytes for key in keys),
            input_bytes=self.invocations[start - 1].output_bytes if start else self.input_bytes,
            output_bytes=calls[-1].output_bytes if stop < len(self.invocations) else 0,
            forward_seconds=sum(call.forward_seconds for call in calls),
            backward_seconds=sum(call.backward_seconds for call in calls),
            h2d_bytes_per_phase=sum(working_sets),
        )


def segment_cost(
    segment: SegmentProfile, bandwidth: BandwidthProfile, microbatches: int, *,
    h2d_overlap_fraction: float, pipeline_overlap_fraction: float, physical_pipeline: bool = True,
) -> SegmentCost:
    """Charge F/B recurring traffic and amortize one retained-cache load."""
    h2d = segment.h2d_bytes_per_phase
    wire = segment.pipeline_bytes_per_phase if physical_pipeline else 0
    retained = segment.retained_weight_bytes
    h2d_time = cache_time = pipeline_time = 0.0
    if h2d or retained:
        if bandwidth.h2d_bytes_per_second is None:
            raise ValueError("Streamed parameters require a measured H2D bandwidth")
        h2d_time = h2d / bandwidth.h2d_bytes_per_second * (1 - h2d_overlap_fraction)
        cache_time = retained / microbatches / bandwidth.h2d_bytes_per_second * (1 - h2d_overlap_fraction)
    if wire:
        if bandwidth.pipeline_bytes_per_second is None:
            raise ValueError("PP boundaries require a measured pipeline bandwidth")
        pipeline_time = wire / bandwidth.pipeline_bytes_per_second * (1 - pipeline_overlap_fraction)
    transfer = h2d_time + pipeline_time
    return SegmentCost(segment.forward_seconds + transfer + cache_time,
                       segment.backward_seconds + transfer, 2 * h2d, 2 * wire)


def streaming_buffer_bytes(segments: Sequence[SegmentProfile], slots: int) -> int:
    """Shared slot families reserve the largest local working set per dtype."""
    maxima: dict[str, int] = {}
    for segment in segments:
        for dtype, size in segment.streaming_bytes_by_dtype:
            maxima[dtype] = max(maxima.get(dtype, 0), size)
    return slots * sum(maxima.values())


def workspace_bytes(segments: Sequence[SegmentProfile], optimizer_slots: int, fixed: int) -> int:
    """Conservative shared workspace; profiles include packed state padding."""
    return (fixed + max((segment.compute_workspace_bytes for segment in segments), default=0)
            + optimizer_slots * sum(segment.optimizer_workspace_bytes for segment in segments))

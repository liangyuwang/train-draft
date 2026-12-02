"""Measured operation profiles that can inform dependency scheduling.

This module does not time work, import torch, or invent measurements. Callers
submit observations from CUDA events, a CPU profiler, or an external profiler.
Host-observed submission/completion spans are stored separately because they
include queueing and waits and are not GPU operation service times.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, Mapping

from ..core.graph import TaskGraph


class MeasurementSource(str, Enum):
    CUDA_EVENT = "cuda_event"
    CPU_WALL = "cpu_wall"
    HOST_OBSERVED = "host_observed"
    EXTERNAL = "external"


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _seconds(value: Any, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return float(value)


def _object(value: Any, fields: set[str], name: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError(f"{name} must contain exactly {sorted(fields)}")
    return value


def _source(value: Any) -> MeasurementSource:
    try:
        return MeasurementSource(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Unknown measurement source: {value!r}") from error


@dataclass(frozen=True)
class TensorSignature:
    """Concrete shape and dtype; scalar and zero-sized tensors are representable."""

    shape: tuple[int, ...]
    dtype: str

    def __post_init__(self) -> None:
        if not isinstance(self.shape, (tuple, list)):
            raise ValueError("shape must be a sequence of concrete dimensions")
        shape = tuple(_integer(dimension, "shape dimension") for dimension in self.shape)
        _text(self.dtype, "dtype")
        object.__setattr__(self, "shape", shape)


@dataclass(frozen=True)
class ProfileKey:
    """Operation signature, including explicit context that affects cost.

    Use attributes for relevant device/precision/recompute/routing settings.
    No attempt is made to infer compatibility between different signatures.
    Attribute order is canonicalized; duplicate attribute names are rejected.
    """

    operation: str
    inputs: tuple[TensorSignature, ...] = ()
    attributes: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _text(self.operation, "operation")
        inputs = tuple(self.inputs)
        if any(not isinstance(signature, TensorSignature) for signature in inputs):
            raise ValueError("inputs must contain TensorSignature objects")
        attributes: list[tuple[str, str]] = []
        for item in self.attributes:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError("attributes must contain (name, value) pairs")
            attributes.append((_text(item[0], "attribute name"), _text(item[1], "attribute value")))
        if len({key for key, _ in attributes}) != len(attributes):
            raise ValueError("Attribute names must be unique")
        object.__setattr__(self, "inputs", inputs)
        object.__setattr__(self, "attributes", tuple(sorted(attributes)))


@dataclass(frozen=True)
class ProfileBinding:
    key: ProfileKey
    source: MeasurementSource

    def __post_init__(self) -> None:
        if not isinstance(self.key, ProfileKey):
            raise ValueError("Profile binding requires a ProfileKey")
        object.__setattr__(self, "source", _source(self.source))


@dataclass(frozen=True)
class ProfileStatistics:
    samples: int
    ewma_seconds: float
    mean_seconds: float
    min_seconds: float
    max_seconds: float
    peak_samples: int
    peak_bytes_max: int | None

    def __post_init__(self) -> None:
        _integer(self.samples, "samples", minimum=1)
        _integer(self.peak_samples, "peak_samples")
        if self.peak_samples > self.samples:
            raise ValueError("peak_samples cannot exceed samples")
        for name in ("ewma_seconds", "mean_seconds", "min_seconds", "max_seconds"):
            _seconds(getattr(self, name), name)
        if not (self.min_seconds <= self.ewma_seconds <= self.max_seconds and
                self.min_seconds <= self.mean_seconds <= self.max_seconds):
            raise ValueError("Mean and EWMA must lie within the observed duration range")
        if self.peak_samples == 0:
            if self.peak_bytes_max is not None:
                raise ValueError("Unobserved memory peak must be null")
        else:
            _integer(self.peak_bytes_max, "peak_bytes_max")


class ProfileDatabase:
    """EWMA duration estimates and conservative maximum observed memory peaks.

    Measurements of different sources never mix. ``peak_bytes`` may be omitted
    when a profiler has no memory observation; absence is preserved as ``None``
    rather than converted into a fictional zero-byte peak. Callers should encode
    the peak's scope (e.g. workspace vs whole operation) in ProfileKey attributes
    and use consistent semantics for all measurements of a signature.

    Updates are intended for the planner/controller thread; this object does not
    provide concurrent writer synchronization. A database is local evidence, not
    a portable guarantee of performance on another machine.
    """

    SCHEMA_VERSION = 1

    def __init__(self, *, ewma_alpha: float = 0.2) -> None:
        alpha = _seconds(ewma_alpha, "ewma_alpha")
        if not 0 < alpha <= 1:
            raise ValueError("ewma_alpha must be in (0, 1]")
        self._ewma_alpha = alpha
        self._records: dict[ProfileBinding, ProfileStatistics] = {}

    @property
    def ewma_alpha(self) -> float:
        return self._ewma_alpha

    def __len__(self) -> int:
        return len(self._records)

    def record(
        self, key: ProfileKey, *, seconds: float, source: MeasurementSource,
        peak_bytes: int | None = None,
    ) -> ProfileStatistics:
        binding = ProfileBinding(key, source)
        seconds = _seconds(seconds, "seconds")
        if peak_bytes is not None:
            _integer(peak_bytes, "peak_bytes")
        previous = self._records.get(binding)
        if previous is None:
            statistics = ProfileStatistics(1, seconds, seconds, seconds, seconds,
                                           int(peak_bytes is not None), peak_bytes)
        else:
            count = previous.samples + 1
            peak = previous.peak_bytes_max
            if peak_bytes is not None:
                peak = peak_bytes if peak is None else max(peak, peak_bytes)
            statistics = ProfileStatistics(
                count,
                previous.ewma_seconds + self.ewma_alpha * (seconds - previous.ewma_seconds),
                previous.mean_seconds + (seconds - previous.mean_seconds) / count,
                min(previous.min_seconds, seconds), max(previous.max_seconds, seconds),
                previous.peak_samples + int(peak_bytes is not None), peak,
            )
        self._records[binding] = statistics
        return statistics

    def estimate(self, key: ProfileKey, *, source: MeasurementSource) -> ProfileStatistics:
        """Return immutable statistics; missing observations raise KeyError."""
        return self._records[ProfileBinding(key, source)]

    def attach_estimates(
        self, graph: TaskGraph,
        profiles: Mapping[str, ProfileKey | ProfileBinding],
        *, source: MeasurementSource | None = None,
        allow_host_observed: bool = False,
    ) -> TaskGraph:
        """Return a new graph with selected estimated durations replaced.

        A task -> ProfileKey map requires an explicit shared ``source``. A map
        of ProfileBinding values can select different sources for different
        tasks. Unmapped tasks remain unchanged. No parameter state, dependency,
        priority, resource claim, or measured statistic is modified.

        Host spans include queueing and dependency waits. Their use as service
        costs requires deliberate opt-in; CUDA event durations also need a
        caller-controlled measurement stream that excludes unrelated work.
        """
        snapshot = graph.copy()
        snapshot.validate()
        for task_id in profiles:
            _text(task_id, "profile task id")
        unknown = set(profiles) - snapshot.tasks.keys()
        if unknown:
            raise ValueError(f"Profile map references unknown tasks: {sorted(unknown)}")
        estimates: dict[str, float] = {}
        for task_id, value in profiles.items():
            if isinstance(value, ProfileBinding):
                binding = value
            elif isinstance(value, ProfileKey):
                if source is None:
                    raise ValueError("A ProfileKey map requires an explicit measurement source")
                binding = ProfileBinding(value, source)
            else:
                raise ValueError("Profile map values must be ProfileKey or ProfileBinding objects")
            if binding.source is MeasurementSource.HOST_OBSERVED and not allow_host_observed:
                raise ValueError("Host-observed spans are not device service times; opt in explicitly")
            estimates[task_id] = self.estimate(binding.key, source=binding.source).ewma_seconds
        # Preserve physical admission metadata. New estimates intentionally
        # require recertification rather than retaining a stale execution stamp.
        result = TaskGraph(scheduling=snapshot.scheduling,
                           communication_concurrency=snapshot.communication_concurrency)
        for task_id, task in snapshot.tasks.items():
            result.add(replace(task, estimated_seconds=estimates[task_id])
                       if task_id in estimates else task)
        result.validate()
        return result

    def to_dict(self) -> dict[str, Any]:
        profiles: list[dict[str, Any]] = []
        ordered = sorted(self._records.items(), key=lambda item: (
            item[0].key.operation,
            tuple((signature.shape, signature.dtype) for signature in item[0].key.inputs),
            item[0].key.attributes, item[0].source.value,
        ))
        for binding, stats in ordered:
            profiles.append({
                "operation": binding.key.operation,
                "inputs": [{"shape": list(signature.shape), "dtype": signature.dtype}
                           for signature in binding.key.inputs],
                "attributes": dict(binding.key.attributes),
                "source": binding.source.value,
                "samples": stats.samples,
                "seconds": {"ewma": stats.ewma_seconds, "mean": stats.mean_seconds,
                            "min": stats.min_seconds, "max": stats.max_seconds},
                "peak_bytes": {"samples": stats.peak_samples, "max": stats.peak_bytes_max},
            })
        return {"schema_version": self.SCHEMA_VERSION, "ewma_alpha": self.ewma_alpha,
                "profiles": profiles}

    @classmethod
    def from_dict(cls, value: Any) -> ProfileDatabase:
        document = _object(value, {"schema_version", "ewma_alpha", "profiles"}, "profile database")
        if _integer(document["schema_version"], "schema_version", minimum=1) != cls.SCHEMA_VERSION:
            raise ValueError("Unsupported profile database schema version")
        result = cls(ewma_alpha=document["ewma_alpha"])
        if not isinstance(document["profiles"], list):
            raise ValueError("profiles must be a list")
        for index, raw in enumerate(document["profiles"]):
            entry = _object(raw, {"operation", "inputs", "attributes", "source", "samples",
                                  "seconds", "peak_bytes"}, f"profiles[{index}]")
            if not isinstance(entry["inputs"], list):
                raise ValueError("Profile inputs must be a list")
            signatures: list[TensorSignature] = []
            for raw_signature in entry["inputs"]:
                signature = _object(raw_signature, {"shape", "dtype"}, "tensor signature")
                if not isinstance(signature["shape"], list):
                    raise ValueError("Serialized shape must be a list")
                signatures.append(TensorSignature(tuple(signature["shape"]), signature["dtype"]))
            if not isinstance(entry["attributes"], dict):
                raise ValueError("Profile attributes must be an object")
            key = ProfileKey(entry["operation"], tuple(signatures), tuple(entry["attributes"].items()))
            binding = ProfileBinding(key, entry["source"])
            if binding in result._records:
                raise ValueError("Duplicate profile signature and measurement source")
            seconds = _object(entry["seconds"], {"ewma", "mean", "min", "max"}, "seconds")
            peak = _object(entry["peak_bytes"], {"samples", "max"}, "peak_bytes")
            result._records[binding] = ProfileStatistics(
                entry["samples"], seconds["ewma"], seconds["mean"], seconds["min"], seconds["max"],
                peak["samples"], peak["max"],
            )
        return result

    def save(self, path: str | Path) -> None:
        """Atomically replace a JSON database in an existing directory."""
        destination = Path(path)
        payload = json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n"
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                             prefix=f".{destination.name}.", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> ProfileDatabase:
        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON field: {key}")
                result[key] = value
            return result

        def invalid_constant(value: str) -> Any:
            raise ValueError(f"Invalid nonfinite JSON constant: {value}")

        with Path(path).open(encoding="utf-8") as stream:
            value = json.load(stream, object_pairs_hook=unique_object, parse_constant=invalid_constant)
        return cls.from_dict(value)

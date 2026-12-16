"""Execution conditions shared by live trials and saved reports."""
from __future__ import annotations

from collections.abc import Mapping
import json


DEVICE_FIELDS = ("device", "device_name", "platform", "torch_version", "cuda_version",
                 "torch_num_threads", "float32_matmul_precision")
# Owners put fixed options and capabilities in settings and environment.
# Cache usage, graph sizes and latency samples are observations and can vary.
CONDITION_FIELDS = (
    *DEVICE_FIELDS, "dependency_versions", "environment", "hardware", "software", "driver_version",
    "python_version", "compute_capability", "backend", "provider", "adapter", "contract", "contracts",
    "implementation", "precision", "completion", "semantics", "output_dtype", "dtype",
    "parallel_signature", "cache_dtype", "gradient_dtype", "settings", "recipe",
)


def same_json(left, right) -> bool:
    """Ignore object key order and distinguish booleans from numbers."""
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def changed_conditions(first: Mapping, current: Mapping) -> tuple[str, ...]:
    """List declared fields added, dropped or changed for one implementation."""
    return tuple(key for key in CONDITION_FIELDS
                 if (key in first) != (key in current)
                 or (key in first and not same_json(first[key], current[key])))


def changed_work(first, current) -> bool:
    """Compare fixed work declared in both passes. Timing may add its own metrics."""
    def amounts(metrics):
        return {(m.name, m.unit, m.definition): m.amount for m in metrics if m.amount is not None}

    left, right = amounts(first), amounts(current)
    return any(left[key] != right[key] for key in left.keys() & right.keys())

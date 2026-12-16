"""Compute metrics from completed samples and rank only like-for-like quantities."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from statistics import median

from ..core.comparison import Metric


_FIELDS = ("name", "unit", "definition", "direction", "kind")


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _summary(samples):
    ordered = sorted(samples)
    return {"value": median(ordered), "p95": ordered[math.ceil(len(ordered) * .95) - 1]}


def metric_values(metrics: Sequence[Metric], *, seconds: Sequence[float], metadata: Mapping) -> list[dict]:
    """Summarize observations and fixed-work rates. Untimed and missing samples have no value."""
    if not seconds:
        return []
    if not all(_valid(s) for s in seconds):
        raise ValueError("Expected finite nonnegative durations")
    duration = median(seconds)
    values = [dict(name="latency", unit="ms", direction="lower", kind="measured",
                   definition="Completed wall time per timed call", **_summary([s * 1000 for s in seconds]))]
    seen = set()
    for metric in metrics:
        if not isinstance(metric, Metric) or metric.name in seen:
            raise ValueError("Expected distinct metric declarations")
        seen.add(metric.name)
        attributes = {field: getattr(metric, field) for field in _FIELDS}
        if metric.source is not None:
            samples = metadata.get(metric.source)
            if samples is None:
                continue
            if not isinstance(samples, (tuple, list)) or not all(_valid(x) for x in samples):
                raise ValueError(f"Invalid metric samples for {metric.name!r}")
            if samples:
                values.append({**attributes, **_summary(samples)})
        elif min(seconds) > 0:
            rates = [metric.amount / s for s in seconds]
            if all(_valid(rate) for rate in rates):
                # Use the same median time as the reported latency and speedup, even for even sample counts.
                values.append({**attributes, "amount": metric.amount, **_summary(rates),
                               "value": metric.amount / duration})
    return values


def rank_metrics(results: Sequence[Mapping]) -> list[dict]:
    """Union columns in first-seen order. A failed or absent observation never becomes a rank."""
    columns = {}
    statuses = {}
    for row in results:
        candidate = row["candidate"]
        if candidate in statuses:
            raise ValueError("Expected unique candidate names for ranking")
        statuses[candidate] = row["status"]
        for metric in row.get("metrics", ()):
            key = tuple(metric[field] for field in _FIELDS)
            column = columns.setdefault(key, {**dict(zip(_FIELDS, key)), "values": {}, "ranks": {}})
            value = metric.get("value")
            if _valid(value):
                column["values"][candidate] = value
    eligible = {candidate for candidate, status in statuses.items() if status in ("reference", "passed", "measured")}
    for column in columns.values():
        values = column["values"]
        order = sorted((c for c in values if c in eligible), key=values.get, reverse=column["direction"] == "higher")
        previous = None
        for index, candidate in enumerate(order, 1):
            if previous != values[candidate]:
                rank, previous = index, values[candidate]
            column["ranks"][candidate] = rank
    return list(columns.values())

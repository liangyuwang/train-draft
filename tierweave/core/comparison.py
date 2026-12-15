"""One owner-prepared operation with explicit reset, observation and resource lifetime."""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
import math
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class Metric:
    """A rate from fixed work per call or samples recorded by the owner.

    The definition specifies counted work, boundaries and any assumptions.
    A source names an exact metadata key, never a Python expression.
    """

    name: str
    unit: str
    definition: str
    _: KW_ONLY
    amount: int | float | None = None
    source: str | None = None
    direction: str = "higher"
    kind: str = "derived"

    def __post_init__(self):
        for text in (self.name, self.unit, self.definition):
            if type(text) is not str or not text or text.strip() != text:
                raise ValueError("Expected a nonempty metric name, unit and definition")
        if self.name == "latency":
            raise ValueError("The runner owns the latency metric")
        if self.direction not in ("lower", "higher") or self.kind not in ("measured", "derived", "estimated"):
            raise ValueError("Unknown metric direction or kind")
        if self.source is None:
            if (type(self.amount) not in (int, float) or not math.isfinite(self.amount)
                    or self.amount <= 0 or self.kind == "measured"):
                raise ValueError("A rate needs positive finite work and a derived or estimated kind")
        elif (self.amount is not None or type(self.source) is not str
              or not self.source or self.source.strip() != self.source):
            raise ValueError("Expected one metadata key or a fixed work amount")


def token_rate(count, definition="Logical input tokens per completed call, counted once across ranks"):
    return Metric("tokens_per_second", "tokens/s", definition, amount=count)


def parameter_rate(count, definition="Logical parameter elements processed per completed call"):
    return Metric("parameters_per_second", "parameters/s", definition, amount=count)


def logical_bandwidth(nbytes, definition):
    return Metric("logical_bandwidth", "GB/s", definition, amount=nbytes / 1e9)


def _noop():
    pass


def _identity(sample):
    return sample


@dataclass(frozen=True)
class Trial:
    """Private buffers and a completed call. Only run is measured."""

    run: Callable
    reset: Callable = _noop
    observe: Callable = _identity
    start: Callable = _noop
    close: Callable = _noop
    metadata: Mapping[str, Any] = field(default_factory=dict)
    formula: Callable | None = None
    metrics: tuple[Metric, ...] = ()
    # Invoked only after validation in a separate resource round, with named CPU observations.
    resource_bytes: Callable[[Mapping[str, Any]], Mapping[str, Mapping[str, int]]] | None = None

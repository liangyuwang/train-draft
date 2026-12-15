"""Explicit timing policy and statistics. No tensor runtime is needed for wall timing."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import mean, median, stdev


@dataclass(frozen=True)
class Measurement:
    """A stable run alternates candidates across fresh, independently warmed rounds."""

    profile: str = "quick"
    rounds: int | None = None
    min_seconds: float | None = None
    cuda_events: bool = False
    resources: bool = False

    def __post_init__(self):
        if self.profile not in ("quick", "stable") or type(self.cuda_events) is not bool:
            raise ValueError("Expected quick or stable and a boolean cuda_events")
        if type(self.resources) is not bool:
            raise TypeError("resources must be a bool")
        stable = self.profile == "stable"
        if self.rounds is None:
            object.__setattr__(self, "rounds", 4 if stable else 1)
        if self.min_seconds is None:
            object.__setattr__(self, "min_seconds", .2 if stable else 0.)
        if type(self.rounds) is not int or not 1 <= self.rounds <= 100:
            raise ValueError("Expected 1 to 100 rounds")
        if (type(self.min_seconds) not in (int, float) or not math.isfinite(self.min_seconds)
                or self.min_seconds < 0):
            raise ValueError("Expected a finite nonnegative minimum duration")
        object.__setattr__(self, "min_seconds", float(self.min_seconds))
        if not stable and (self.rounds != 1 or self.min_seconds):
            raise ValueError("Multiple rounds and minimum duration require the stable profile")

    def validate(self, mode, device):
        if mode == "accuracy" and (self.profile != "quick" or self.cuda_events or self.resources):
            raise ValueError("Timing options require a performance pass")
        if self.cuda_events and str(device).split(":")[0] != "cuda":
            raise ValueError("CUDA event timing requires a CUDA target")

    def settings(self):
        if self.profile == "quick" and not self.cuda_events and not self.resources:
            return {}
        return {"rounds": self.rounds, "min_seconds": self.min_seconds, "cuda_events": self.cuda_events,
                "resources": self.resources}


def variability(samples):
    """Relative sample standard deviation and conservative median bounds for independent calls."""
    if not samples:
        return None
    ordered = sorted(samples)
    n = len(ordered)
    average = mean(ordered)
    # Hoeffding bounds both tails of the count below the population median.
    # Omit the interval when even the sample extrema cannot give 95% coverage.
    index = math.floor(n / 2 - math.sqrt(n * math.log(40) / 2))
    return {"samples": n, "cv": stdev(ordered) / average if n > 1 and average else None,
            "median_ci95_seconds": [ordered[index], ordered[-1 - index]] if index >= 0 else None}


def prepare_events(device):
    """Use the selected current stream only. Wall time still includes owner completion."""
    import torch

    stream = torch.cuda.current_stream(device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # Initialize both events outside timing.
    start.record(stream)
    end.record(stream)
    end.synchronize()
    return start, end, stream


def warm_up(prepared, minimum, clock, participants):
    """Stop after five recent samples fit a 10% band around their median, or at the cap."""
    recent = []
    for count in range(1, max(20, minimum) + 1):
        prepared.before_each()
        prepared.synchronize()
        start = clock()
        value = prepared.run()
        prepared.synchronize()
        duration = clock() - start
        del value
        if participants is not None:
            duration = participants.maximum(duration)
        recent = [*recent[-4:], duration]
        if count >= minimum and len(recent) == 5:
            center = median(recent)
            if center > 0 and max(abs(x - center) for x in recent) <= center * .1:
                return count, True
    return count, False

"""Deterministic, dependency-aware list scheduling. No numerical kernels run."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from ..core.graph import Lane, TaskGraph


@dataclass(frozen=True)
class SimulatedSpan:
    task_id: str
    lane: Lane
    start: float
    end: float
    communication_queue: str | None = None


@dataclass(frozen=True)
class Simulation:
    spans: tuple[SimulatedSpan, ...]
    makespan: float


def simulate(graph: TaskGraph, capacities: Mapping[str, int] | None = None) -> Simulation:
    """Single server per physical queue, shared capacities and critical paths.

    Durations must come from profiling or explicit estimates. This is a resource
    model, not a throughput prediction: bandwidth interference is represented by
    shared resource claims, and must be calibrated on the target machine.
    Ordinary CPU work retains the simulator's single-server approximation;
    explicit communication queues honor the graph's negotiated concurrency.
    """
    graph = graph.copy()
    plan = graph.execution_plan()
    if graph.scheduling is not None:
        if capacities is None:
            capacities = graph.scheduling.capacities
        elif dict(capacities) != dict(graph.scheduling.capacities):
            raise ValueError("Simulation capacities differ from the graph scheduling policy")
    capacities = dict(capacities or {})
    for name, value in capacities.items():
        if (not isinstance(name, str) or not name or isinstance(value, bool) or
                not isinstance(value, int) or value <= 0):
            raise ValueError("Resource capacities require nonempty names and positive integers")
    for task in graph.tasks.values():
        for key, amount in task.resources.items():
            if key not in capacities or amount > capacities[key]:
                raise ValueError(f"Insufficient capacity for {key} in {task.id}")
    scores = plan.critical_paths
    dependencies = plan.dependencies
    launch_dependencies = plan.launch_dependencies
    pending = set(graph.tasks)
    submitted: set[str] = set()
    finished: set[str] = set()
    running: dict[str, SimulatedSpan] = {}
    occupied: set[tuple[Lane, str | None]] = set()
    used = {key: 0 for key in capacities}
    comm = plan.communication_sequences
    next_comm = {domain: 0 for domain in comm}
    now = 0.0
    spans: list[SimulatedSpan] = []
    while pending or running:
        for key, span in list(running.items()):
            if span.end <= now:
                finished.add(key)
                occupied.remove((span.lane, span.communication_queue))
                for resource, amount in graph.tasks[key].resources.items():
                    used[resource] -= amount
                del running[key]
        launched = False
        for key in sorted(pending, key=lambda x: (-graph.tasks[x].priority, -scores[x], x)):
            task = graph.tasks[key]
            queue = task.communication_queue if graph.communication_concurrency else None
            if (graph.scheduling is not None and task.lane is not Lane.CPU_COMM
                    and sum(span.lane is not Lane.CPU_COMM for span in running.values())
                    >= graph.scheduling.max_in_flight):
                continue
            if not set(dependencies[key]) <= finished or (task.lane, queue) in occupied:
                continue
            if not set(launch_dependencies[key]) <= submitted:
                continue
            domain = task.communication_domain
            if task.communication_order is not None and comm[domain][next_comm[domain]] != key:
                continue
            if any(used[resource] + amount > capacities[resource]
                   for resource, amount in task.resources.items()):
                continue
            end = now + task.estimated_seconds
            if not math.isfinite(end):
                raise ValueError("Simulation time overflow")
            span = SimulatedSpan(key, task.lane, now, end, queue)
            spans.append(span)
            running[key] = span
            pending.remove(key)
            submitted.add(key)
            occupied.add((task.lane, queue))
            for resource, amount in task.resources.items():
                used[resource] += amount
            if task.communication_order is not None:
                next_comm[domain] += 1
            launched = True
        # Newly submitted predecessors may unlock an earlier-sorted task at
        # this same modeled time; do not advance to a completion prematurely.
        if launched:
            continue
        if running:
            now = min(span.end for span in running.values())
        elif pending and not launched:
            raise ValueError("Schedule is infeasible")
    return Simulation(tuple(spans), now)

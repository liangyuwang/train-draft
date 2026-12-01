"""Inert contracts for custom distributed operations and certified scheduling.

These declarations describe an adapter's obligations. They do not implement a
communication protocol, publish device memory, or establish backend support.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, Sequence


@dataclass(frozen=True)
class FusedOpContract:
    """One self-contained distributed operation on every rank of ``group``.

    ``protocol`` is a versioned adapter protocol identifier and ``signature``
    describes its agreed wire/algorithm contract. Group metadata supplies the
    participants. An adapter must launch all work needed for this operation to
    finish after every participant has launched it, including any required
    memory publication. Progress cannot depend on a later task being launched.

    Only whole-task completion is supported: all outputs, communication work
    and retained buffers stay live until the task's completion event. Separate
    launch ordering is allowed only within one explicitly declared domain;
    crossing a domain or a legacy communication task drains the prior cohort.
    """

    protocol: str
    group: str
    signature: str
    ordering: str = "completion"
    launch_domain: str | None = None
    completion: str = "task"
    progress: str = "self_contained"

    def __post_init__(self) -> None:
        for name in ("protocol", "group", "signature"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Fused operation {name} must be a nonempty string")
        if self.ordering not in ("completion", "launch"):
            raise ValueError("Fused operation ordering must be completion or launch")
        if self.completion != "task":
            raise ValueError("Fused operations support only whole-task completion")
        if self.progress != "self_contained":
            raise ValueError("Fused operations must declare self-contained progress")
        if self.ordering == "launch":
            if not isinstance(self.launch_domain, str) or not self.launch_domain.strip():
                raise ValueError("Launch ordering requires a nonempty launch_domain")
        elif self.launch_domain is not None:
            raise ValueError("Completion ordering cannot declare a launch_domain")


@dataclass(frozen=True)
class SchedulingPolicy:
    """Physical queue and admission bounds included in graph certification.

    Graph lowering serializes tasks sharing a CUDA or CPU_COMM lane and creates
    bounded admission waves. Independent ordinary CPU tasks may run concurrently
    in the backend's bounded worker pool. The executor must use these exact
    capacities and in-flight bound; changing either requires a new graph
    certificate. The bound covers ordinary tasks; CPU_COMM has one additional
    independent slot while honoring all declared resource capacities.
    """

    capacities: Mapping[str, int] = field(default_factory=dict)
    max_in_flight: int = 64

    def __post_init__(self) -> None:
        if not isinstance(self.capacities, Mapping):
            raise TypeError("Scheduling capacities must be a mapping")
        capacities = dict(self.capacities)
        for name, value in capacities.items():
            if (not isinstance(name, str) or not name or isinstance(value, bool)
                    or not isinstance(value, int) or value <= 0):
                raise ValueError("Scheduling capacities require nonempty names and positive integers")
        if (isinstance(self.max_in_flight, bool) or not isinstance(self.max_in_flight, int)
                or self.max_in_flight <= 0):
            raise ValueError("Scheduling max_in_flight must be a positive integer")
        object.__setattr__(self, "capacities", MappingProxyType(capacities))


def ordered_completion_predecessors(
    contracts: Sequence[FusedOpContract | None],
) -> tuple[tuple[int, ...], ...]:
    """Return completion barriers for an already ordered local call sequence.

    Adjacent launch-ordered contracts with the same domain form one cohort.
    Members have no implicit completion edges between them. Every member of
    the next cohort waits for every member of the preceding cohort. Legacy
    calls (``None``) and completion-ordered contracts are singleton cohorts.
    Indices refer to the supplied sequence, not global communication ordinals.
    """
    contracts = tuple(contracts)
    if any(contract is not None and not isinstance(contract, FusedOpContract)
           for contract in contracts):
        raise TypeError("Ordered contracts must be FusedOpContract values or None")
    cohorts: list[list[int]] = []
    for index, contract in enumerate(contracts):
        previous = contracts[index - 1] if index else None
        same_launch_domain = (
            contract is not None and contract.ordering == "launch"
            and previous is not None and previous.ordering == "launch"
            and previous.launch_domain == contract.launch_domain
        )
        if same_launch_domain:
            cohorts[-1].append(index)
        else:
            cohorts.append([index])
    result: list[tuple[int, ...]] = [()] * len(contracts)
    previous_cohort: tuple[int, ...] = ()
    for cohort in cohorts:
        for index in cohort:
            result[index] = previous_cohort
        previous_cohort = tuple(cohort)
    return tuple(result)

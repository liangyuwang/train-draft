"""Physical placement, CPU sharing domains and declared transfer paths.

Logical groups and pipeline paths live in ParallelTopology. These descriptors contain
no runtime handles, hardware probes, allocation or implicit task migration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence


def _integer(value: Any, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _sequence(value: Any, name: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} must be an ordered sequence")
    return tuple(value)


@dataclass(frozen=True)
class MemoryDomain:
    """Ranks able to attach to coherent, CPU-addressable shared allocations.

    Membership is a storage capability, not a physical-machine label or a
    logical DP group. The runtime backend must implement that capability.
    Capacity bounds persistent CPU tensor payload only, excluding arena headers,
    backend bookkeeping, private transfer windows, inputs and optimizer workspace.
    """

    id: str
    ranks: tuple[int, ...]
    backend: str = "posix"
    capacity_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in ("id", "backend"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"Memory domain {name} must be a nonempty string")
        ranks = _sequence(self.ranks, "Memory domain ranks")
        for rank in ranks:
            _integer(rank, "Memory domain rank")
        if not ranks or len(set(ranks)) != len(ranks):
            raise ValueError("Memory domain ranks must be nonempty and unique")
        if self.capacity_bytes is not None:
            _integer(self.capacity_bytes, "Memory domain capacity")
        object.__setattr__(self, "ranks", tuple(sorted(ranks)))


@dataclass(frozen=True)
class TopologyLink:
    """One declared directional transfer path between rank-owned endpoints.

    kind identifies the endpoint types: cpu/device use two CPU/device
    endpoints; h2d and d2h connect a source CPU/device to a target device/CPU.
    A path may use a fabric internally. Declaring it does not implement its
    transport or imply shared memory. Missing bandwidth means unknown cost.
    resources identifies a conservative contention envelope: one local admission
    unit per named resource for a whole operation, not a global bandwidth lease.
    """

    kind: str
    source: int
    target: int
    bandwidth_bytes_per_second: float | None = None
    latency_seconds: float = 0.0
    transport: str | None = None
    resources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in {"cpu", "device", "h2d", "d2h"}:
            raise ValueError("Topology link kind must be cpu, device, h2d or d2h")
        _integer(self.source, "Link source")
        _integer(self.target, "Link target")
        for name in ("bandwidth_bytes_per_second", "latency_seconds"):
            value = getattr(self, name)
            if name == "bandwidth_bytes_per_second" and value is None:
                continue
            if type(value) not in (int, float):
                raise TypeError(f"{name} must be a finite number")
            try:
                normalized = float(value)
            except OverflowError as error:
                raise ValueError(f"{name} must be finite") from error
            if not math.isfinite(normalized) or normalized < 0 or (
                name == "bandwidth_bytes_per_second" and normalized == 0
            ):
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, normalized)
        if self.transport is not None and (not isinstance(self.transport, str) or not self.transport.strip()):
            raise ValueError("Link transport must be a nonempty label or None")
        resources = _sequence(self.resources, "Link resources")
        if any(not isinstance(name, str) or not name.strip() for name in resources):
            raise ValueError("Link resources must be nonempty names")
        if len(set(resources)) != len(resources):
            raise ValueError("Link resources must be unique")
        object.__setattr__(self, "resources", tuple(sorted(resources)))

    def transfer_seconds(self, nbytes: int) -> float | None:
        """Caller-supplied latency/bandwidth estimate; never a hardware probe."""
        _integer(nbytes, "Transfer size")
        if self.bandwidth_bytes_per_second is None:
            return None
        return self.latency_seconds + nbytes / self.bandwidth_bytes_per_second


@dataclass(frozen=True)
class ResourceTopology:
    """CPU sharing and transfer capabilities independent of parallel groups.

    Each rank has one selected CPU memory domain for this allocation plan.
    A domain can span hosts, or a host can contain several domains. Physical
    metadata may be partial for custom backends; POSIX sharing requires enough
    metadata to verify physical locality. accumulation_groups selects smaller
    sharing/accumulation partitions inside those capabilities when desired.
    cpu_localities optionally requests strict backend-specific placement of a
    rank's CPU endpoint; an unsupported request must fail before allocation.
    This is not a remote CPU executor.
    """

    rank_hosts: Mapping[int, int]
    cpu_domains: tuple[MemoryDomain, ...]
    links: tuple[TopologyLink, ...] = ()
    accumulation_groups: tuple[tuple[int, ...], ...] = ()
    cpu_localities: Mapping[int, str] = field(default_factory=dict)
    _rank_domains: Mapping[int, MemoryDomain] = field(init=False, repr=False, compare=False)
    _links: Mapping[tuple[str, int, int], TopologyLink] = field(init=False, repr=False, compare=False)
    _accumulation_groups: Mapping[int, tuple[int, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.rank_hosts, Mapping):
            raise TypeError("rank_hosts must map ranks to physical host ids")
        hosts = dict(self.rank_hosts)
        for rank, host in hosts.items():
            _integer(rank, "Physical rank")
            _integer(host, "Physical host id")
        domains = _sequence(self.cpu_domains, "CPU memory domains")
        if not domains or any(not isinstance(domain, MemoryDomain) for domain in domains):
            raise ValueError("Provide nonempty MemoryDomain entries")
        if len({domain.id for domain in domains}) != len(domains):
            raise ValueError("CPU memory domain ids must be unique")
        by_rank: dict[int, MemoryDomain] = {}
        for domain in domains:
            for rank in domain.ranks:
                if rank in by_rank:
                    raise ValueError("Each rank must select exactly one CPU memory domain")
                by_rank[rank] = domain
        if set(hosts) - by_rank.keys():
            raise ValueError("Physical host metadata contains a rank outside the CPU domains")
        links = _sequence(self.links, "Topology links")
        if any(not isinstance(link, TopologyLink) for link in links):
            raise TypeError("links must contain TopologyLink entries")
        by_link = {(link.kind, link.source, link.target): link for link in links}
        if len(by_link) != len(links):
            raise ValueError("Topology link kind/source/target must be unique")
        if any(link.source not in by_rank or link.target not in by_rank for link in links):
            raise ValueError("Topology links must reference declared ranks")
        groups = _sequence(self.accumulation_groups, "Accumulation groups")
        if not groups:
            groups = tuple(domain.ranks for domain in domains)
        by_group: dict[int, tuple[int, ...]] = {}
        normalized_groups = []
        for group in groups:
            members = _sequence(group, "Accumulation group ranks")
            for rank in members:
                _integer(rank, "Accumulation rank")
            if not members or len(set(members)) != len(members):
                raise ValueError("Accumulation groups require nonempty unique ranks")
            if any(rank not in by_rank or rank in by_group for rank in members):
                raise ValueError("Accumulation groups must partition all declared ranks")
            if len({by_rank[rank].id for rank in members}) != 1:
                raise ValueError("An accumulation group cannot cross coherent memory domains")
            members = tuple(sorted(members))
            normalized_groups.append(members)
            by_group.update((rank, members) for rank in members)
        if by_group.keys() != by_rank.keys():
            raise ValueError("Accumulation groups must partition all declared ranks")
        if not isinstance(self.cpu_localities, Mapping):
            raise TypeError("cpu_localities must map ranks to backend placement labels")
        localities = dict(self.cpu_localities)
        for rank, locality in localities.items():
            _integer(rank, "CPU locality rank")
            if rank not in by_rank or not isinstance(locality, str) or not locality.strip():
                raise ValueError("CPU localities require declared ranks and nonempty placement labels")
        object.__setattr__(self, "rank_hosts", MappingProxyType(hosts))
        object.__setattr__(self, "cpu_domains", tuple(sorted(domains, key=lambda domain: domain.id)))
        object.__setattr__(self, "links", tuple(by_link[key] for key in sorted(by_link)))
        object.__setattr__(self, "_rank_domains", MappingProxyType(by_rank))
        object.__setattr__(self, "_links", MappingProxyType(by_link))
        object.__setattr__(self, "accumulation_groups", tuple(sorted(normalized_groups)))
        object.__setattr__(self, "_accumulation_groups", MappingProxyType(by_group))
        object.__setattr__(self, "cpu_localities", MappingProxyType(localities))

    @classmethod
    def from_hosts(cls, rank_hosts: Mapping[int, int]) -> ResourceTopology:
        """Compatibility adapter: one POSIX sharing domain per physical host."""
        if not isinstance(rank_hosts, Mapping) or not rank_hosts:
            raise ValueError("Provide a nonempty rank_hosts mapping")
        groups: dict[int, list[int]] = {}
        for rank, host in rank_hosts.items():
            _integer(rank, "Physical rank")
            _integer(host, "Physical host id")
            groups.setdefault(host, []).append(rank)
        return cls(rank_hosts, tuple(MemoryDomain(f"host/{host}", tuple(ranks))
                                     for host, ranks in sorted(groups.items())))

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted(self._rank_domains))

    def cpu_domain(self, rank: int) -> MemoryDomain:
        _integer(rank, "CPU domain rank")
        return self._rank_domains[rank]

    def accumulation_group(self, rank: int) -> tuple[int, ...]:
        """Selected sharing partition, which may refine a coherent domain."""
        _integer(rank, "Accumulation rank")
        return self._accumulation_groups[rank]

    def cpu_locality(self, rank: int) -> str | None:
        """Strict backend placement label; None requests rank-local first touch."""
        self.cpu_domain(rank)
        return self.cpu_localities.get(rank)

    def link(self, kind: str, source: int, target: int) -> TopologyLink | None:
        """Return a declared path; absence means undeclared, not zero cost.

        Paths are not inferred from machine ids or logical group membership.
        Runtime transport selection remains explicit in the backend.
        """
        if kind not in {"cpu", "device", "h2d", "d2h"}:
            raise ValueError("Unknown topology link kind")
        for rank in (source, target):
            _integer(rank, "Link rank")
            if rank not in self._rank_domains:
                raise ValueError("Link rank is outside the topology")
        return self._links.get((kind, source, target))

    @property
    def signature(self) -> tuple[Any, ...]:
        return (
            tuple(sorted(self.rank_hosts.items())),
            tuple((domain.id, domain.ranks, domain.backend, domain.capacity_bytes) for domain in self.cpu_domains),
            tuple((link.kind, link.source, link.target, link.bandwidth_bytes_per_second, link.latency_seconds,
                   link.transport, link.resources)
                  for link in self.links),
            self.accumulation_groups, tuple(sorted(self.cpu_localities.items())),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_hosts": {str(rank): self.rank_hosts[rank] for rank in sorted(self.rank_hosts)},
            "cpu_domains": [{"id": domain.id, "ranks": list(domain.ranks), "backend": domain.backend,
                             "capacity_bytes": domain.capacity_bytes} for domain in self.cpu_domains],
            "links": [{"kind": link.kind, "source": link.source, "target": link.target,
                       "bandwidth_bytes_per_second": link.bandwidth_bytes_per_second,
                       "latency_seconds": link.latency_seconds, "transport": link.transport,
                       "resources": list(link.resources)} for link in self.links],
            "accumulation_groups": [list(group) for group in self.accumulation_groups],
            "cpu_localities": {str(rank): self.cpu_localities[rank] for rank in sorted(self.cpu_localities)},
        }

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        # Immutable mapping proxies must not break control-group object exchange.
        return ResourceTopology, (dict(self.rank_hosts), self.cpu_domains, self.links,
                                  self.accumulation_groups, dict(self.cpu_localities))

    def __hash__(self) -> int:
        return hash(self.signature)


__all__ = ["MemoryDomain", "ResourceTopology", "TopologyLink"]

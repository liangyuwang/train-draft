# Logical parallelism and resource topology

Parallel groups, physical hosts and CPU sharing domains are separate metadata.
A physical machine is neither the universal unit of CPU sharing nor a required
pipeline/expert-parallel boundary. Logical groups specify who participates in
an operation. Resource topology describes placement and access capabilities;
the runtime backend implements those capabilities.

## Declaring domains and logical ranks

```python
from tierweave.core import MemoryDomain, ParallelMesh, ResourceTopology, TopologyLink

topology = ResourceTopology(
    rank_hosts={0: 0, 1: 0, 2: 1, 3: 1},
    cpu_domains=(
        MemoryDomain("shared_cpu", (0, 1, 2, 3), backend="coherent_fabric"),
    ),
    links=(
        TopologyLink("device", 0, 2),  # declared path; no measured cost supplied
        TopologyLink("device", 2, 0),
    ),
)
mesh = ParallelMesh.from_logical_shape(
    expert_dp_degree=1, pp_degree=2, ep_degree=2,
    rank_order=(0, 2, 1, 3), topology=topology,
)
```

This is an unexecuted metadata example. Its custom `coherent_fabric` backend is
not bundled: actual allocation requires an implementation of the shared-memory
contract below. Fast communication alone does not establish coherent sharing.

`rank_order` lists global ranks in expert-replica/pipeline-stage/expert-lane
order. In this example stage 0 contains ranks 0 and 2, while its physical hosts
remain 0 and 1. Pipeline peers follow logical coordinates rather than subgroup
rank positions. Process groups still use ascending global-rank order so roots,
split vectors and communication manifests remain consistent.
All ranks must supply the same mesh before process-group creation, as in the
existing setup contract; later graph certification cannot repair inconsistent
subgroup creation.

`ParallelMesh(nodes, gpus_per_node, pp_degree)` remains a compatibility entry
point for the original layout. It supplies both the old logical geometry and
one POSIX CPU domain per host. Explicit logical construction without a topology
does not infer physical hosts or sharing from EP/PP axes. `mesh.ep_degree` is the
logical expert-lane width; it is independent of a host's GPU count.

## Sharing domains and bucket ownership

`MemoryDomain` describes a coherent CPU allocation domain, its participating
ranks, backend identifier and optional persistent-memory capacity. Each rank
selects one CPU memory domain for a given resource topology. Domains may split
one host or span several hosts. Physical `rank_hosts` metadata remains separate
and can be partial for custom backends that do not need it.

Pass `topology=topology` to `plan_bucket_layout`. The older `rank_hosts=` input
is adapted to POSIX per-host domains. A bucket's local contributors are now:

```
logical parameter replica group ∩ selected CPU sharing domain
```

Each nonempty intersection has one shared FP32 partial and one representative.
Representatives reduce to the existing bucket owner and publish through the
same hierarchy. The owner stays a member of its parameter replica group and
represents its own domain; sharing a domain does not merge DP/EDP groups, cross
PP parameter boundaries or replicate optimizer authority.

The layout's topology is authoritative for its allocations. A mesh topology is
a convenient source of physical metadata and default domains; a layout may
choose a different domain partition. Physical host identities present in both
must agree. Pass the same topology to mesh and layout when no override is
intended. Both descriptions participate in plan inspection/certification.

Domain accounting counts a shared gradient/backing once per bucket intersection,
private CPU backing per rank, and master/state on their actual owner. Optional
domain capacity constrains persistent tensor payload and owner admission;
it excludes arena headers, backend bookkeeping, pinned windows, inputs and
optimizer workspace.
Use `shared_cpu_bytes_by_domain` for shared allocations and `cpu_bytes_by_domain`
for all persistent CPU allocations. A domain spanning hosts has no inferred
per-host byte split; the legacy host report cannot invent one.

## Shared-memory backend boundary

`ParameterStore.from_plan(..., shared_memory_backends={...})` accepts explicit
backend implementations by the identifiers used in `MemoryDomain.backend`.
The built-in `posix` backend uses `HostArena` mmap/file locks. It requires enough
physical metadata to prove that a multi-rank domain is on one host, and refuses
cross-host domains. `posix` is reserved; custom implementations use their own
identifier.

A shared-memory backend supplies:

- `validate(domain, rank_hosts)`: check its support before any arena allocation.
- `create(numel, dtype, *, domain, rank, owner, group)`: collectively attach one
  allocation for the bucket's replica/domain intersection.

The returned arena exposes a locally CPU-addressable `tensor`, a shared `lock()`,
`ensure_version()`, `reset_version()` and `close()`. Writes and version epochs
must be coherent across all members; lifetime and checkpoint rules are unchanged.
Collective allocation failures must be coordinated within that group. Provider
availability errors join the existing world setup exchange before allocation.

This interface allows a suitable backend to implement a larger CPU sharing
domain. It does not turn remote memory into a local tensor by declaration alone,
and does not migrate Python/optimizer tasks to remote CPU workers. Tasks still
execute on their assigned rank; bucket ownership distributes optimizer work.

## Transfer paths

`TopologyLink` declares one directional path between rank-owned CPU/device
endpoints: `cpu`, `device`, `h2d` or `d2h`. Optional bandwidth and latency are
caller-supplied estimates. `topology.link(kind, source, target)` returns an
explicit path or `None`; absence means undeclared, never zero transfer cost or
an inferred local link. `link.transfer_seconds(nbytes)` is unknown without
bandwidth. Reversing direction requires another declaration.

Link metadata is included in topology signatures and plan inspection. It is an
interface for explicit cost queries, not an automatic routing/placement engine
or proof that a runtime transport supports a path. Existing NCCL/Gloo and fused
backend contracts still determine executable communication. CPU sharing is
declared separately from link speed and connectivity.

## Validation status

The added definitions cover physical/logical separation, arbitrary rank
permutations, domain intersection/accounting, backend admission and control-plane
serialization. Only source inspection, AST compilation and repository structure
checks were performed. No dependencies, tensor workloads, distributed runs or
tests were installed or executed in this environment.

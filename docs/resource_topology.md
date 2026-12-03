# Logical parallelism and resource topology

Parallel groups, physical hosts and CPU sharing domains are separate metadata.
A physical machine is neither the universal unit of CPU sharing nor a required
pipeline/expert-parallel boundary. Logical groups specify who participates in
an operation. Resource topology describes placement and access capabilities;
the runtime backend implements those capabilities.

## Declaring domains and logical ranks

```python
from tierweave.core import (
    GroupRegistry, GroupSpec, MemoryDomain, ParallelTopology, PipelinePath,
    ResourceTopology, TopologyLink,
)

topology = ResourceTopology(
    rank_hosts={0: 0, 1: 0, 2: 1, 3: 1},
    cpu_domains=(
        MemoryDomain("shared_cpu", (0, 1, 2, 3), backend="coherent_fabric"),
    ),
    links=(
        TopologyLink("device", 0, 2),
        TopologyLink("device", 2, 0),
    ),
)
parallel = ParallelTopology(GroupRegistry(4, (
    GroupSpec("pipeline/first", "pipeline", (0, 1)),
    GroupSpec("pipeline/second", "pipeline", (2, 3)),
    GroupSpec("module/stage0", "module", (0, 2)),
    GroupSpec("module/stage1", "module", (1, 3)),
)), pipeline_paths=(
    PipelinePath((0, 1), "pipeline/first"),
    PipelinePath((2, 3), "pipeline/second"),
), topology=topology)
```

This is an unexecuted metadata example. Its custom `coherent_fabric` backend is
not bundled: actual allocation requires an implementation of the shared-memory
contract below. Fast communication alone does not establish coherent sharing.

Paths list ranks in pipeline stage order. In this example stage 0 contains ranks
0 and 2, while its physical hosts remain 0 and 1. Module participation and
parameter replicas are separate declarations; a module group need not be a
parameter replica group. Pipeline peers follow explicit paths rather than
subgroup rank positions. Process groups use ascending global-rank order so
roots, split vectors and communication manifests remain consistent.
All ranks must supply the same registry and ordered paths before process-group
creation; later certification cannot repair inconsistent subgroup creation.

`ParallelMesh(nodes, gpus_per_node, pp_degree)` and
`ParallelMesh.from_logical_shape(...)` remain compatibility constructors for the
former expert-replica/stage/expert-lane layout. `mesh.to_topology()` preserves its
groups and PP paths in the neutral representation. Legacy physical defaults are
retained, while explicit `ParallelTopology` never infers hosts or CPU sharing
from a group name or pipeline path. See [parallel contracts](parallel_contracts.md).

## Sharing domains and bucket ownership

`MemoryDomain` describes a coherent CPU allocation domain, its participating
ranks, backend identifier and optional persistent-memory capacity. Each rank
selects one CPU memory domain for a given resource topology. Domains may split
one host or span several hosts. Physical `rank_hosts` metadata remains separate
and can be partial for custom backends that do not need it.

Pass `topology=topology` to `plan_bucket_layout`. The older `rank_hosts=` input
is adapted to POSIX per-host domains. `accumulation_groups` optionally partitions
each coherent domain into smaller sharing groups. It must cover all declared
ranks exactly once and cannot cross a domain. By default it uses whole domains.
A bucket's local contributors are:

```
logical parameter replica group ∩ selected accumulation group
```

Each nonempty intersection has one shared FP32 partial and one representative.
Representatives reduce to the existing bucket owner and publish through the
same hierarchy. The owner stays a member of its parameter replica group and
represents its own accumulation group; sharing a domain does not merge DP/EDP groups, cross
PP parameter boundaries or replicate optimizer authority.

For example, a coherent domain `(0, 1, 2, 3)` can use
`accumulation_groups=((0, 1), (2, 3))`. Each pair accumulates separately before
representative reduction. This preserves the shared capability and total domain
capacity without requiring all four contributors to write one remote partial.
Partition selection is explicit; the planner does not discover an optimal
hierarchy. Changing the partition can change floating-point summation order.

The layout's topology is authoritative for its allocations. A mesh topology is
a convenient source of physical metadata and default domains; a layout may
choose a different domain partition. Physical host identities present in both
must agree. Pass the same topology to mesh and layout when no override is
intended. Both descriptions participate in plan inspection/certification.

Domain accounting counts a shared gradient/backing once per bucket/accumulation-group intersection,
private CPU backing per rank, and master/state on their actual owner. Optional
domain capacity constrains persistent tensor payload and owner admission;
it excludes arena headers, backend bookkeeping, pinned windows, inputs and
optimizer workspace.
Use `shared_cpu_bytes_by_domain` for shared allocations and `cpu_bytes_by_domain`
for all persistent CPU allocations. A domain spanning hosts has no inferred
per-host byte split; the legacy host report cannot invent one.

## Placement and cost-aware choices

`PersistentBufferSpec.cpu_locations` records a target CPU endpoint for each
consumer rank, exposed by `cpu_location(rank)`. A shared group's consumers name
one target; private backing, master and state name their owning rank. The
allocation target is separate from the bucket's optimizer owner and reduction
representative. Compatible buckets still occupy one contiguous arena, with one
common target per sharing group for that arena.

When all required directional costs are declared, the planner uses them to
choose a shared allocation target and to break ties between equally balanced
owners/representatives. State/compute balance and capacity constraints retain
precedence. If any candidate needs an unknown path or bandwidth, that candidate
set falls back to deterministic load/rank ordering; missing paths never win by
being treated as free. These are placement heuristics, not measured collective
duration estimates or a model of every kernel's memory traffic. Same-rank
access incurs no endpoint-transfer cost in this heuristic; CPU arithmetic and
memory bandwidth are not free.

`cpu_localities={rank: "backend-specific-location"}` optionally requests strict
placement at a rank's CPU endpoint. Labels are interpreted and validated by its
backend. An unsupported label is an initialization error, not a silently ignored
NUMA preference. This also covers private master/state allocations. Capacity
remains the declared domain budget; the descriptor does not discover per-NUMA
capacity, bind worker threads, or migrate CPU tasks.

## Shared-memory backend boundary

`ParameterStore.from_plan(..., shared_memory_backends={...})` accepts explicit
backend implementations by the identifiers used in `MemoryDomain.backend`.
The built-in `posix` backend uses `HostArena` mmap/file locks. It requires enough
physical metadata to prove that a multi-rank domain is on one host, and refuses
cross-host domains. `posix` is reserved; custom implementations use their own
identifier.

A shared-memory backend supplies:

- `validate(domain, rank_hosts)`: check its support before any arena allocation.
- `validate_allocation(domain, rank_hosts, *, ranks, allocation_rank, locality)`:
  validate an allocation target and optional strict locality before allocation.
- `create(numel, dtype, *, domain, rank, owner, group, allocation_rank, locality)`:
  collectively attach one allocation for the selected sharing intersection.

`owner` identifies setup responsibility; `allocation_rank` identifies the
planned first-touch endpoint. POSIX initializes payload pages on that rank
before completing collective setup. This is rank-process first touch, subject
to the OS policy, not a guarantee of NUMA binding. POSIX rejects strict locality
labels. A private allocation with an explicit label uses the provider with a
singleton group; ordinary private allocations keep their existing tensor path.
Legacy custom providers without `validate_allocation` remain usable only when
the target equals their original setup owner and no strict label was requested.

The returned arena exposes a locally CPU-addressable `tensor`, a shared `lock()`,
`read_version()`, `write_version(version)` and `close()`. Both version operations
require the calling thread to hold the shared lock. Versions use signed 64-bit
storage, with `-1` as the initial unset value and nonnegative values thereafter;
explicit rewinds are allowed. Writing a version changes only the header, never
the payload. Payload writes and version publication must be coherent across
all members. POSIX allocation still zero-initializes and first-touches pages.

Training owns shared-gradient initialization: under one lock it reads the epoch,
rejects stale contributions, clears the entire arena once for a new step,
publishes that epoch, then accumulates. A first `None` contribution still clears
the arena, which may contain several parameters. Checkpoint restore drains
producers, clears each unique gradient arena and writes `-1` under its lock;
all participating ranks complete their reset before new contributions begin.
These policies live in `training.state`, not in the shared-memory backend.
Collective allocation failures must be coordinated within that group. Provider
availability errors join the existing world setup exchange before allocation.
When CPU setup is active, all world ranks also exchange allocation errors in
the same global buffer order, then initialization/refresh errors. The
initialization exchange makes shared backing visible before resident refresh;
failed setup releases allocated arenas. These are setup-only coordination
points, not extra per-step communication.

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

`transport` is an optional descriptive label such as `nvlink` or `ib`. It does
not force a backend route. Existing NCCL/Gloo and fused backend contracts still
determine executable communication, independently of physical host labels.
CPU sharing is declared separately from link speed and connectivity. Placement
and resource metadata participate in signatures and plan inspection.

## Contention admission

`TopologyLink.resources=("pcie/0", "nic/0")` declares a conservative resource
envelope. Each whole task claims one local admission unit per distinct name;
matching `SchedulingPolicy.capacities` must be supplied. Shared names can couple
CPU DP, GPU PP, transfers and declared fused operations through the existing
graph/executor resource mechanism. They are not bandwidth units, global locks,
or distributed leases across rank processes.

Lowering attaches exact endpoint declarations for P2P, and conservative path
envelopes for collectives. Automatic resource accounting requires complete
path coverage for the relevant operation when resource declarations activate
it; it does not invent a collective tree from partial links. Adapter-declared
resources are preserved and merged without counting a name twice. The resulting
graph undergoes the existing dependency/capacity and global liveness checks.

Binding first scans declared links for resource claims. With none applicable to
the selected backend, it returns without traversing tasks, buffers or groups.
Inactive path kinds also skip group analysis. Each binding indexes applicable
paths once and caches resource envelopes by actual participant sets, including
resource-free results; CPU representative sets remain distinct. Active groups
validate completeness by counting declared adjacency, without constructing a
Cartesian endpoint table. This preserves missing-path rejection and manual
adapter demands. Caches are discarded after binding; training templates retain
the already-bound task metadata. Dense link declarations still take space and
processing proportional to their declared edges, and participant-key lookups
still inspect membership; this does not promise constant-time compilation.

H2D/D2H use rank-local pinned staging endpoints. CPU allocation accesses have a
conservative rank-local envelope over the planned persistent buffers, applied
to CPU tasks; this can also restrict lightweight CPU work. With a CPU-only
backend it covers all task lanes, and communication follows CPU paths even when
the task belongs to the generic device execution domain. Undeclared custom
kernel traffic is outside that envelope. Strict locality applies to persistent
allocations, not transient pinned windows or kernel workspace. Backend routes
must fit the supplied envelope; the framework neither probes nor verifies
NVLink/IB routing or system-wide bandwidth contention.

## Validation status

The added definitions cover physical/logical separation, arbitrary rank
permutations, accumulation partitions/accounting, cost-aware placement, backend
admission, resource envelopes and control-plane serialization. Only source inspection,
AST compilation and repository structure
checks were performed. No dependencies, tensor workloads, distributed runs or
tests were installed or executed in this environment.

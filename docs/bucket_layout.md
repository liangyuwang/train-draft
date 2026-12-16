# Bucketized ZeRO-1 and storage layout

The planned path builds metadata before allocating tensors. A block is an
execution unit, a bucket is a gradient/publication unit, and an optimizer shard
is the persistent state owned by one rank for one stage and replica group.
Buckets may span blocks, and an invocation may consume several buckets.

```text
unique parameter metadata + explicit replica groups
                  ↓
compatible whole-parameter buckets → bucket owner assignment
                  ↓                         ↓
replica backing/gradient arenas     owner master/state shard arenas
                  ↓                         ↓
parameter views + bucket views + bounded reusable transfer slots
```

## Inspect field coordinates

`TrainingFieldMap` reads a validated `BucketLayoutPlan` without allocating
tensors or changing a view. The input mapping associates storage keys with
`ParameterShard` records. Their keys are canonical model names. Direct keys
default to complete tensors. For managed units, the optimizer plan supplies
the logical key and coordinates. All offsets below count elements in the
corresponding field. The right endpoint is exclusive.

```python
from tierweave.core import GroupSpec
from tierweave.training import ParameterLayoutSpec, TrainingFieldMap
from tierweave.training.planning import plan_bucket_layout

parameters = [
    ParameterLayoutSpec("a", (5,), 0, "dp", ready_order=0),
    ParameterLayoutSpec("b", (7,), 0, "dp", ready_order=1),
]
layout = plan_bucket_layout(parameters, (GroupSpec("dp", "dp", (0, 1)),),
                            rank_stages={0: 0, 1: 0}, bucket_target_bytes=1024)
fields = TrainingFieldMap(layout)
bucket, = layout.buckets
left = fields.bucket_interval(bucket.id, 0, 6)
assert [(part.key, part.start, part.stop) for part in left] == [("a", 0, 5), ("b", 0, 1)]
arena, start, stop = fields.arena_offsets("b", "gradient", left[1].pieces)
assert fields.arena_interval(arena, start, stop) == left[1:]
```

This query cuts a transfer at six elements. The layout still assigns the
whole bucket to its original owner. For a partitioned model, pass
`TrainingFieldMap(layout, logical_shards=by_storage_key)`. Direct shards
must cover each logical tensor exactly once and agree on the compute dtype
and set of optimizer state names. Owners, lengths and storage locations can
differ. The map keeps ordered
rectangle offsets in both the global and local shapes, including disjoint
[QKV rows](training_sharding.md#coordinates-and-value-semantics). Bucket
and arena queries locate the first region by binary search and visit only
touched regions. Reading reserved padding fails. An empty interval returns
no pieces. Inversion needs a nonempty cover of one contiguous local range.

Follow `storage_keys[logical_name]` to find the storage keys in transfer order.
`to_dict()` links each key to its wire offset, persistent arena offsets and
managed task IDs. Check `arenas` for rank visibility, CPU allocation endpoints
and padding. Check `transfers` for norm owners, optimizer copies and device
publication. Managed state follows `optimizer_tasks` with its own host, math
shape and state shapes. It need not share the master's offset or dimensions.
For the actual joint communication order, request the
[training preview](public_interfaces.md#what-a-preview-contains).

## Planning and initialization

```python
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout
from tierweave.training import ParameterStore

layout = plan_bucket_layout(
    parameter_metadata,       # Sequence[ParameterLayoutSpec], one per unique key
    mesh.groups(),
    rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
    rank_hosts=mesh.rank_hosts,  # Compatibility form: one shared domain per host.
    # topology=resource_topology,  # Explicit sharing domains and transfer paths.
)
store = ParameterStore.from_plan(
    layout, parameter_specs, initial_cpu_tensors, device=device, rank=rank,
)
```

The default `bucket_target_bytes` is **256 MiB** (268,435,456 bytes) of
gradient storage (FP32 by default). A single indivisible parameter can exceed
this target. Parameters are grouped by stage, actual replica group,
compute dtype, weight/gradient/master/state residency and gradient storage dtype,
ordered by declared `ready_order`, then placed in
buckets. No parameter or Muon matrix is cut into element shards. Conflicting
explicit owners force a bucket boundary. `ready_order` is an ordering hint, not
permission to skip any runtime dependency.

Optimizer planning uses a separate `optimizer_group_bytes` target of 256 MiB
of complete FP32 gradients. It sizes TP transport microgroups and owner-local
AdamW/Muon work buckets for CPU gradients, master and state. Changing this target
leaves forward and backward bucket geometry intact. See [optimizer placement](optimizers.md#placement-and-offload).

Owners are selected after buckets exist. Fixed owners and narrower replica
groups are handled first. Dense and expert domains remain separate, while
sharing per-physical-rank load counters so dense work can balance ranks already
carrying expert state. This uses group membership, not naming conventions.
The default balances FP32 master plus optimizer-state bytes; measured optimizer
time is an optional objective. Every owner must belong to its bucket's replica
group, whose ranks must all have the parameter's pipeline stage. DP groups are
therefore stage-local; PP groups connect stages and are separate communicators.

State limits and declared CPU-domain capacities are checked during this greedy
assignment. Domain admission counts persistent tensor payload: shared
backing/gradients, private backing and CPU-resident owner master/state. Owner
state limits count both CPU and device components; CPU-domain capacities count
only components located in that domain. Admission excludes arena
headers/backend bookkeeping, staging and workspace.
A bucket that cannot
fit is rejected with a suggestion to reduce the target or change placement;
automatic repartitioning is not implemented. A rejected greedy assignment does
not prove no feasible assignment exists.

`ParameterLayoutSpec.state_names` describes persistent optimizer fields.
Obtain these from `get_optimizer(config).plan(shape, config).state_names` when
using a registered algorithm; state field names do not determine its execution
path. The current arena contract supports same-shape FP32 state fields.
`ParameterStore.from_plan` checks these against the selected optimizer and uses
the plan's owner as authoritative. FP32 master initialization uses original CPU
values, before compute-dtype rounding. Only local tensors are allocated, even
when the supplied plan describes every rank. Existing incremental `register`
calls remain supported as singleton buckets; use `from_plan` for shared arenas.

## Persistent memory and transfer slots

Each compatible replica domain has a flat CPU compute-weight backing arena,
a gradient arena, and, for resident weights, a device compute-weight
arena. `ParameterLayoutSpec.gradient_residency` independently selects `device`
(the default) or `cpu`; `residency` continues to select `resident` or `streamed`
compute weights. CPU gradients always use FP32 storage. Device gradient storage
uses `grad_storage_dtype="float32"` or `"bfloat16"`; BF16 additions use FP32
kernel arithmetic and round back to BF16 after each contribution.
`master_weight_residency` and `optimizer_state_residency` independently select
owner-only CPU or device FP32 storage. Device master weights require resident
compute weights. Multiple buckets occupy consecutive regions in final bucket order.
Parameters and buckets are views into those arenas. By default, reduction uses the
accumulator's bucket view directly. Setting `gradient_reduction_device="cpu"`
with device accumulation allocates a private transfer slot and persistent
`reduced_gradient` regions on the optimizer owners. Both use the accumulator
dtype. Offset units are **elements of the containing buffer's
dtype**, with explicit byte sizes available in plan metadata.

For CPU-gradient buckets, the runtime uses one shared backing and accumulator
per replica-group/accumulation-group intersection. `PersistentBufferSpec.ranks` lists logical
view users, not independent physical allocations. `location` explicitly records
the buffer's CPU/device placement. Do not multiply a shared buffer by its rank
count to estimate memory. `shared_cpu_bytes_by_domain` counts each CPU-gradient
bucket's FP32 accumulator and compute backing once per selected sharing intersection,
aggregated into its coherent domain; it excludes owner
master/state arenas, private device-path backings, pinned transfer windows and
optimizer temporaries. Owner master/state accounting remains in
`state_bytes_by_rank` across both locations. `device_bytes_by_rank` includes all
persistent device buffers, including device master/state. `cpu_bytes_by_domain` includes all persistent CPU tensor
payload, including owner state and each rank's private device-path backing.
It is unavailable without topology. `MemoryDomain.capacity_bytes` bounds that
persistent tensor total, not allocator metadata or the complete process peak.
`cpu_bytes_by_location` additionally reports payload at each planned CPU endpoint;
it does not measure OS page placement. `PersistentBufferSpec.cpu_locations`
records that endpoint per consumer rank. Shared consumers select one common
target inside their accumulation intersection; private buffers select self.
Backing and gradient arenas share the location vector, and merged buckets keep
one consistent vector to preserve contiguous regions.

The legacy `shared_cpu_bytes_by_host` report is available only when every used
domain has unambiguous physical-host attribution. For cross-host domains or
missing physical metadata the property raises; serialized plans expose `null`
for that legacy report and retain complete domain accounting. Physical host
labels do not redefine which allocations are shared.

## Shared-memory hierarchy

`plan_bucket_layout(..., topology=...)` partitions each CPU-gradient bucket's
actual replica group by its selected accumulation groups inside coherent CPU
memory domains. A domain can span
physical hosts or occupy only part of one host. Logical dense/expert/TP/CP/SP
membership never follows from a hardware label. Replicated CPU gradients
require explicit topology or the compatible `rank_hosts` form; singleton
groups may omit it. `ResourceTopology.from_hosts(...)` creates the existing
one-POSIX-domain-per-host arrangement. When both forms are supplied, physical
metadata must agree. Plans include topology in their certified signature.
`ResourceTopology.accumulation_groups` can refine a domain into smaller groups
without changing that domain's coherent capability or total capacity. Omitting
it retains one group per domain. Selection is explicit, and all ranks must be
covered exactly once.

Each `BucketHierarchy` records a sharing group and accumulation representative
for every participating accumulation intersection. The API name `local_groups`
is retained for compatibility; it no longer means physical-machine locality. The group
containing the optimizer owner uses that owner as its representative; other
groups assign representatives by accumulated gradient bytes, using complete
declared path costs to break balanced ties. Owner selection also preserves its
existing state/compute balance and capacity constraints before considering
transfer costs. Shared arena targets minimize complete declared access costs;
missing paths/bandwidth disable cost comparison for the candidate set. These
are endpoint-transfer heuristics, not actual collective-tree or throughput
predictions. Sharing groups and representative
groups are reused by membership and created in deterministic order.

Local contributors write through bounded D2H staging windows into one FP32
accumulator. Shared storage is explicit; separate ranks do not automatically
share CPU tensors. D2H sources retire after the transfer, staging windows after
CPU accumulation, and communicated accumulators after actual collective
completion. Each bucket waits for all local microbatch and shared-parameter
contributions before its group partial sum is reduced to the global owner.
All reductions use SUM; group count does not change loss normalization, although
changing the accumulation partition can change floating-point association.

An expert with one local replica skips redundant local gradient reduction; its
other-group EDP replicas still participate. A replica group contained in one
accumulation group skips representative-to-representative reduction. A declared domain requires a matching runtime
shared-memory backend; a fast transfer link alone does not supply coherent
shared storage. PP and module-internal communication retain their own
semantics. CPU DP uses a separate communication domain from GPU PP; domains
share only declared data dependencies, not an implicit common FIFO. Host-memory,
PCIe and network bandwidth can still limit real overlap.

All buckets with the same stage, group and owner form an optimizer shard. Its
owner alone allocates FP32 master and compact state arenas at their declared
CPU/device locations. Each state field
contains only parameters that use it; for example AdamW and Muon may share a
bucket without allocating AdamW moments for Muon parameters. Optimizer kernels
still receive each parameter's original shape and configuration.

Engine initialization reserves typed host and device slots from declared
prefetch/optimizer windows. A streamed weight slot holds an invocation's entire
working set, possibly spanning several buckets; fetching an entire bucket is
not required to execute a block. Publication and optimizer slots are bucket
sized. Slot generations distinguish reuse from numerical parameter versions.
Reuse follows CPU retirement tasks after actual transfer/consumer completion.
Resident weight addresses remain stable through publication and restore.

Reservation is conservative: each slot contains the per-dtype maximum, and
legacy mixed-optimizer packets reserve the union of state fields for the whole
bucket. Component update packets reserve only actual per-parameter state fields
and transfers required by their placements, including a compute-dtype CPU mirror
for device master publication.
Publication capacities are reserved even when a local singleton shortcut will
skip their use. The same pure sizing helper serves runtime admission and plan
previews. Persistent tensors, activations, input/target staging, statistics and
kernel temporaries are outside this transfer-slot budget.

With per-block `retain`, streamed keys used by saved graphs have a separate
deduplicated cache slot loaded once per step. Their long-lived readers do not
occupy the transient prefetch window. See [activation policies](activation_policy.md)
for saved-state admission, cache accounting and shared-arena publication fences.

## Step and publication semantics

Every bucket waits for all member parameters' final gradient contributions,
including repeated uses. Its gradient range is SUM-reduced to the owner using
its storage dtype. BF16 device storage therefore also selects BF16 communication;
the local FP32 addition contract does not change the collective's precision.
With device reduction and CPU master/state placement, ordinary eager AdamW downloads the owner's
reduced gradients and updates its FP32 master and moments on CPU. Muon stages
optimizer state, computes complete-parameter directions on device, and applies
them to its CPU master. Device master/state components stay authoritative on the owner
device and use the component update path. All authoritative mutations and
publication wait for old-version readers and global finite acceptance when enabled.

With device accumulation and explicit CPU reduction, each rank stages its whole
local bucket after the last contribution. Owner synchronization and clipping use
the CPU results. AdamW and ordinary Muon consume them through the CPU optimizer
paths. Managed TP units use the same device gather and scatter schedule as before.

CPU-gradient buckets reduce their shared host partial sums directly between CPU
representatives. With CPU master/state, AdamW can complete its update on the owner CPU. Muon prepares
momentum and the normalized orthogonalization input on the CPU; only the input
needed for Newton–Schulz is staged to the GPU. These paths retain the same
owner/version and finite-gradient acceptance rules as the device-gradient path.
If either component is device-resident, only CPU inputs are staged for device
optimizer computation; results are committed to the declared destinations.

Publication follows each bucket's resolved component placement. Device masters
with resident weights and device gradients copy/cast directly into the fixed
resident arena and broadcast that flat bucket when its optimizer subgroup has
multiple ranks. Local/DDP publication needs no broadcast. Neither route refreshes
CPU backing each step. The completed device/communication work is followed by a
CPU version commit; reader retirement and finite acceptance still precede writes.
This applies to both component updates and managed optimizer task shards.

CPU-master publication refreshes planned compute backing first. Resident weights
then load into the fixed resident arena; streamed publication uses a reusable
device slot. Nonowners copy received buckets back to CPU backing, while owners
skip this additional D2H because their backing is already current.
A singleton streamed bucket commits backing directly, with no publication
staging, H2D, broadcast or D2H. A singleton resident bucket keeps the H2D needed
to refresh resident weights when the master is on CPU. Direct device publication
reserves no host weight-publication or device-master mirror slots. CPU optimizer
state transfers remain budgeted independently. Persistent CPU backing allocation
remains in the plan and is refreshed explicitly for snapshots when stale.
Global finite/norm and PP version fences remain.

For CPU-gradient buckets, publication transfers compute-precision weights between
CPU representatives, exposes the completed shared backing to local replicas,
and refreshes resident GPU weights or leaves streamed weights for later prefetch.
An owner-to-local-GPU transfer alone is not a publication to all replicas.

Optimizer ownership remains ZeRO-1 with whole-bucket reduce/broadcast. Device
gradients remain replicated; CPU gradients additionally share one local partial
sum per accumulation intersection. Master/optimizer state remains globally owner-sharded. This is not
a standard element-wise reduce-scatter/all-gather or parameter-splitting scheme.

The layout removes communication-time parameter concatenation and allocation
of new transfer buffers in the planned path. It does not promise zero total
copies: pageable-to-pinned staging, CPU/device movement, dtype conversion,
autograd gradient accumulation and optimizer numerical temporaries remain.
The reference functional adapter also copies an output/input-gradient only if
it aliases injected weights, so recycling a weight slot cannot corrupt it.

## Extension and recovery boundaries

`ParallelTopology(GroupRegistry(world_size, groups), pipeline_paths=...)`
registers arbitrary named groups independently of explicit PP paths.
`ParallelMesh(extra_groups=...)` remains a compatibility entry point. Existing
communication declarations and fused-operation contracts refer to those names. Module code supplies semantics,
shapes, dependencies and completion; the framework does not infer TP, CP, SP,
MoE routing or activation layout from a group label. Parameter replica groups
and module-internal operation groups can be different. This change implements
no module-internal parallel algorithm or general activation allocator.
Group members must be listed in ascending global-rank order, matching the
supported `new_group` creation path and split-vector indexing. PyTorch's
[process-group documentation](https://docs.pytorch.org/docs/stable/distributed.html#torch.distributed.new_group)
describes its default rank sorting; this implementation does not depend on the
newer optional rank-order override.

Distributed preflight certifies layout signatures, replica metadata and actual
rank-graph dependencies. Bucket order is global and deterministic, never chosen
independently from observed rank-local readiness. Checkpoints retain logical
parameter keys rather than physical offsets. Restore copies into existing
arenas and requires compatible owners and bucket versions/optimizer steps;
changing ownership needs an explicit checkpoint reshard adapter.

See [CPU offload](cpu_offload.md) for per-block weight/gradient policies and
shared host storage setup.

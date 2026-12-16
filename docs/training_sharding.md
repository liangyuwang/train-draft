# Data parallelism, optimizer placement and sharded training

**Supported paths and migration plan.** The current contracts are
[whole-parameter buckets](bucket_layout.md), [ZeRO-1 ownership](optimizer_sharding.md)
and [optimizer tasks](optimizers.md#tp-task-execution). The
[name resolver](optimizers.md#select-optimizers-by-logical-name) is available
on today's store. [Field inspection](bucket_layout.md#inspect-field-coordinates)
and [per-route shard collectives](communication_operations.md#equal-size-shard-collectives)
are available independently. AdamW can combine transfers across
[whole owners](#whole-owner-transfer) or [field slices](#sliced-adamw).
[Sliced Muon](#sliced-muon) separates momentum ownership from the device
that temporarily processes a complete matrix.
[Single-stage FSDP](#single-stage-fsdp) gathers weights for individual
uses. [Hybrid groups](#hybrid-shard-groups) separate shard degree from
replication. [Weight windows](#unequal-blocks-and-scheduling-costs) compare
candidate gather schedules. Default optimizer assignments and checkpoint
formats remain unchanged. The [migration plan](#migration-plan) records
the acceptance cases for each path.

**Proposed direction.** Keep one training compiler and one execution graph
per rank. Authors compose Blocks. The planner can split storage inside a
Block and combine transfers across compatible owners. Resolve the optimizer
recipe before placement. Materialize a model or optimizer view only while
its consumers need it.

**Rollout.** Establish a fully device-resident path with offload
disabled. Preserve whole-bucket ZeRO-1 with pipeline parallelism (PP) and
virtual pipelines (VPP). Keep sliced ZeRO-1 cuts local to a logical stage.
Keep full and hybrid weight sharding on one logical stage.
Start [scalability checks](#scalability-of-planning-and-certification) with
the baseline, before introducing new collectives.

- [Current behavior and constraints](#current-behavior-and-constraints)
- [Planning responsibilities](#planning-responsibilities)
  - [Block interface](#keep-the-block-interface-simple) and [optional offload](#make-offload-optional)
- [Layouts and communication](#layouts-and-communication)
  - [Partition boundaries](#choose-the-cuts-once-per-field) and [strategy comparison](#strategy-choices)
  - [Design note on distributed values and gradients](distributed_tensor_semantics.md)
- [Shard groups, replicas and capacity](#shard-groups-replicas-and-capacity)
- [Unequal blocks and scheduling costs](#unequal-blocks-and-scheduling-costs)
- [Optimizer selection and execution](#optimizer-selection-and-execution)
- [Step scheduling and parallel composition](#step-scheduling-and-parallel-composition)
  - [Composition checks](#composition-checks) and [PP/VPP admission](#preserve-the-pipeline-scheduler)
- [Checkpoint recovery and inference](#checkpoint-recovery-and-inference)
- [Scalability of planning and certification](#scalability-of-planning-and-certification)
- [Migration plan](#migration-plan)
- [Development sequence and acceptance cases](#development-sequence-and-acceptance-cases)
  - [Scalability work and test matrix](#scalability-work-and-test-matrix)
  - [Change impact cases](#change-impact-cases)
- [Inspection and performance evidence](#inspection-and-performance-evidence)
- [Design references](#design-references)

## Current behavior and constraints

A *registered parameter* is the tensor under one local store key. Tensor
parallelism (TP) may already have selected part of a global parameter. An
*optimizer unit* is the logical input to an update, such as one projection or
one independently optimized head. A *replica group* contains copies of the
same logical region. It can differ between dense weights and individual
experts on the same pipeline stage. Data parallelism (DP) works over those
declared replicas.

| Whole-bucket baseline | What it enables | Constraint on this path |
| --- | --- | --- |
| [Bucket planning](../tierweave/training/planning/buckets.py) | Deterministic order, whole-parameter views, load and capacity checks | One owner per bucket per optimizer subgroup. Master/state residency and managed optimizer unit identity can separate otherwise compatible gradient transfers. |
| [Persistent layout](../tierweave/training/state/layout.py) | Contiguous views with matched weight and gradient offsets | A registered region has the full local shape. A field cannot span multiple persistent regions for that key. |
| [Optimizer task planning](../tierweave/training/planning/optimizer_tasks.py) | Masters stay with their DP owners. Aligned independent units compute locally. A different rank can assemble a full matrix. | One misaligned shard can trigger assembly of the whole parameter. The compute host also holds that task's complete optimizer state. |
| [Step compilation](../tierweave/training/compilation/README.md) | One graph covers block execution, offload, gradient reduction, updates and publication. | Managed optimizer groups initially wait for all local reductions. Device broadcasts have an explicit completion chain even across queues. |

Today the default ZeRO-1 path reduces each bucket to its owner, updates
the owned masters and publishes within the group. Each explicit optimizer
subgroup selects an owner. The owners sum gradients across subgroups before
updating. Singleton subgroups give replicated optimizer state and local
publication. Some existing code calls replicated optimizer copies HSDP.
Here **HSDP** means hybrid sharded data parallelism with *model weights*
sharded within groups and replicated across groups as well.
The [example's `optimizer_shard_size`](../examples/training/distribution.py)
controls optimizer ownership only. Its default uses the full replica group.

Two cases motivate keeping more than one layout.

- **One large AdamW embedding.** A registered `[65536, 4096]` matrix occupies
  1 GiB per FP32 field. Its master and two moments take 3 GiB on one owner
  regardless of the bucket target. Eight equal slices would take 384 MiB per
  rank for those three fields. This calculation excludes weights, gradients,
  padding and scratch.
- **Eight equal Muon matrices on eight DP ranks, TP degree one.** Assigning
  one complete matrix per rank already balances momentum storage. A single
  communication bucket could supply eight such owners without any extra
  optimizer exchange. Cutting every matrix into eight row slices gives the
  same persistent bytes but requires additional work to recover whole-matrix
  semantics. DP gradient synchronization is required in both cases.

## Planning responsibilities

Use the existing [package boundaries](development/README.md#ownership).
Share data structures where the invariants coincide. Each row names a decision
that existing owners can make.

| Decision | Owner | Result consumed downstream |
| --- | --- | --- |
| What does the model use? | Model declarations and training adapters | Canonical name, aliases, global shape, logical regions, invocation uses, stage and contribution groups |
| Which update is intended? | Caller and `training/policy`, using `training/optimizers` | Resolved recipe, scalar bindings, unit boundaries, field shapes and legal phase layouts |
| Where can fields live? | `training/planning` with `training/state` contracts | Per-field regions, owners and replicas, device or host locations, arenas, alignment and budgets |
| What moves together and when? | `training/planning` and `training/compilation` | Independent weight materialization, gradient reduction, optimizer exchange and publication groups lowered to one graph |
| Who makes state visible? | `training/state` and `runtime.WeightStore`, coordinated by the engine | Accepted master/state changes, compute-weight versions, readers and retirement obligations |

`communication` owns operation selection and binding. `runtime` owns storage,
streams, submission and actual completion. The generic compiler certifies
declared graphs. Inspection reuses training compilation. Keep optimizer math
out of all three shared mechanisms. Preserve the [training dependency rules](package_structure.md#training-feature-boundaries)
when passing resolved records into planning.

### Keep the Block interface simple

Use an [invocation](../tierweave/training/compilation/blocks.py) as the
default point to acquire and release a Block's local compute weights. One
invocation can already reference keys in multiple buckets. Preserve that
interface. The following decisions may have different boundaries.

| Unit | What it determines |
| --- | --- |
| Block or component | The mathematical operation, parameters and supported layouts |
| Invocation | When a particular use runs, including its microbatch, stage and replay |
| Weight materialization group | Which views of one committed version must coexist and when their last reader releases them |
| Communication bucket | Which payloads share a collective, its participants and its completion |
| Storage region | Which logical elements of one field a rank stores, where and at what offset |
| Optimizer unit | Which elements must be processed together to preserve the chosen update |

Represent these decisions in existing records and planning functions where
possible. A physical arena may span Blocks while each Block gathers its own
weights separately. Tied uses share a logical identity and update. They can
have different acquisition times. Avoid per-element graph nodes and per-Block
process groups when the same participants and protocol can reuse a binding.

### Make offload optional

The [training example](../examples/training/config.py) currently inherits
[CPU placement for masters and optimizer state](../tierweave/training/policy/options.py)
when `offload` is omitted. `resident` describes compute weights alone.
Use `training.offload = []` with no Block overrides and device reduction
as the explicit reference configuration. Preserve existing configurations
and resume behavior. A change to implicit defaults needs a separate migration.

Decide which logical regions live on each rank independently of their
device or host placement. Check the combination against actual backend and
[placement constraints](cpu_offload.md). With offload disabled, acquire a
resident view directly or gather from device shards. Do not add host staging
buffers, transfer tasks, per-step mirror refreshes or fences solely for
offload. Version checks, communication completion and reader retirement apply
in either case. Enabling offload adds the required transfers and budgets to
the same graph.

Account for two host costs separately. The [store](../tierweave/training/state/store.py)
allocates CPU backing for replicated resident weights. The
[example](../examples/training/README.md) initializes a CPU model per
worker. [Sharded storage](#single-stage-fsdp) omits the full backing and
can accept owned intervals directly. Include initialization, checkpoint
staging and steady-state peaks separately in the memory report.

## Layouts and communication

### Coordinates and value semantics

Map each field from its logical identity and global coordinates through the
model's TP or expert parallel (EP) selection, then through the DP partition,
to a physical slot and offset. Keep ordered pieces for disjoint selections.
A transfer can span several keys. Split it at key and coordinate boundaries
before projecting it back to logical fields. Exclude padding from updates,
statistics, checkpoints and exported weights. Validate exact coverage and
allow overlapping copies only with explicit replica or alias semantics.

For example, the first TP rank of a fused `[12, 4]` QKV weight might own rows
`[0,2)`, `[4,6)` and `[8,10)`. Its six local rows use 24 elements. A DP
interval `[8,16)` in this local view maps to global rows `[4,6)`. Flattening
that interval against the original global tensor would select the wrong rows.
Reuse [ParameterShard](../tierweave/core/parameter_sharding.py) and
[rectangular pieces](../tierweave/resharding/README.md) for this projection.
Preserve direct arena views whenever the maps already agree.

### Choose the cuts once per field

Start with the TP-local or expert-local coordinates. Partition a sharded
field **once** across its DP shard group. A Block determines the initial
set of uses. Assigning the whole Block to one owner first would artificially
limit the number of useful owners. Use the same region machinery for
different cuts and record the chosen boundaries in the plan.

| Cut | First use | Trade-off |
| --- | --- | --- |
| Whole parameters or declared optimizer units | Existing owners, complete Muon matrices or explicitly independent heads | Can avoid optimizer exchange. A large indivisible unit sets a lower bound on the busiest owner's load. |
| Contiguous element intervals | Direct AdamW and the first sharded weight path | Balance valid elements within a compatible group. A cut may cross a key or a matrix row. Project each piece back to that key's logical coordinates. |
| Per-parameter axis intervals | Later alternative for layout-sensitive kernels or restore | Simpler rectangular views when axes agree. Check alignment, empty ranks, padding and packing cost. |

For example, with two ranks and fields A and B of five and seven elements,
a contiguous cut of their concatenation gives rank 0 all of A and the first
element of B. Rank 1 receives the remaining six elements of B. A boundary
aligned to the two parameters gives five and seven elements. Both plans can
use a single collective with appropriate packing. Neither changes the keys,
learning rates or step counters. A flat wire buffer alone says nothing about
ownership. Prefer cuts within one materialization group initially. Evaluate
cross-Block cuts only if the savings justify extra packing and lifetime edges.

### Preserve per-axis value semantics

Track whether a value on each participating group is an equal replica
(`Replicate`), a disjoint region (`Shard`) or a pending reduction
(`Partial` with a specified operation). Consider a projection split by
columns across TP ranks, then by rows across DP ranks. In this fully sharded
data parallel (FSDP) example only the DP layout changes during model execution.

| Value | DP axis | TP axis | Next operation |
| --- | --- | --- | --- |
| Stored weight | Row shard | Column shard | Gather rows across DP |
| Model view | Replica | Column shard | Run the existing TP projection |
| Local gradient | Pending sum | Column shard | Reduce and scatter rows across DP |
| Reduced gradient | Row shard | Column shard | Update the local AdamW slice or prepare the declared Muon unit |

A pending sum cannot serve as one of several interchangeable copy sources.
For a replicated output bias, sequence parallelism (SP) can give distinct
token contributions, while replicated execution can give duplicates. Trace
each contribution through the [component](module_parallelism.md), adapter
and store to identify who sums or deduplicates it. Equal forward values
alone cannot decide the backward rule.

The [design note on distributed values and gradients](distributed_tensor_semantics.md)
explores `spmd_types` as a model for pairing forward and backward contracts.
Keep validation separate from scheduling. A mismatch should identify the
axis and the missing or repeated contribution. Any required redistribution
must remain explicit in the selected protocol.

Adopt these layout semantics incrementally. The existing [PyTorch TP adapter](../tierweave/modeling/gpt/components/parallel_linear.py)
can keep its temporary DTensor views. Their rank-major QKV ordering stays private
to that call. A backend may fuse redistribution and compute behind a declared
[operation contract](fused_operations.md). Its participants, ordering, resource
use and completion must remain visible to the graph.

### Strategy choices

The table describes the DP axes after model partitioning. AG means all-gather,
RS reduce-scatter and AR all-reduce. The gradient column describes accumulation
and retention, even if a collective produces a smaller temporary result.
The labels describe data flow. Configuration names remain open.

| Strategy | Compute weight between uses | Gradient | Master and optimizer state | Typical device communication |
| --- | --- | --- | --- | --- |
| Replicated DP | Full replica | Full | Replicated | AR, then local update |
| Current whole-parameter ZeRO-1 | Full replica | Full | Whole buckets per subgroup owner, with explicit task hosts where needed | Reduce, optional AR among owners, subgroup broadcast |
| [Sliced ZeRO-1](#sliced-adamw) | Full replica | Full accumulation | Regions per owner | RS to update regions, AG updated weights |
| Optional ZeRO-2 layout | Full replica | Retained shards | Sharded | RS as gradients become ready, AG updated weights |
| [FSDP](#single-stage-fsdp) | Persistent shard | Retained shards | Sharded | AG before use, optionally again for backward, RS gradients |
| [HSDP](#hybrid-shard-groups) | Shard replicated across groups | Shards synchronized across copies | Corresponding copies of shards | AG and RS inside each shard group, AR across matching replicas |

A whole bucket can remain the preferred assignment. Separate the transfer
group from the region-to-owner map so a large field may split and many
small fields may share a collective. Group by compatible participants,
operation, precision, device, readiness and capacity. Estimate packing,
padding, temporary bytes and delay to the last producer. Do not assume RS
plus AG is faster than reduce plus broadcast on every topology.

For equal-size collectives, map each rank to an ordered segment, record
padding and account for scratch. A rank with no useful elements must still
follow the agreed protocol. For uneven partitions choose a supported transfer
or reject the candidate before allocation. [AG and RS admission](communication_operations.md#equal-size-shard-collectives)
checks the selected route, rank order, tensor declarations and scratch budget.
Groups without a shard operation keep the ordinary runtime bindings. By
default the training update builder emits per-bucket reduce and publication.

### Whole-owner transfer

Stage 3a changes communication for one replica group. Each rank owns one
complete update bucket. Buckets can contain different numbers and shapes of
parameters with independent settings. Their total element counts must match.
The [transfer plan](../tierweave/training/compilation/owner_transfer.py) orders
the buckets by the group's global ranks and preserves the key order within
each bucket. The store keeps its original views, owners and checkpoint layout.

The internal `_whole_owner_group` argument to `TrainingEngine` and
`compile_training_preview` defaults to `None`. A group name selects the
protocol explicitly. It requires an explicit bucket layout, one physical and
logical stage, a replica group covering all ranks, and a direct AdamW update
with resident FP32 weights, gradients, masters and moments on the compute
device. It excludes optimizer subgroups, managed units, offload, padding and
no-update steps. Changing the group or static settings requires rebuilding
the engine. Use step controls for scheduled scalars. There is no public
configuration option for this protocol.

1. The [joint plan](../tierweave/training/compilation/joint.py) reserves
   one RS ordinal after all members' final contributions. Each rank packs
   the complete local gradients. RS sums them directly into that rank's
   existing owner gradient view. Other local views still hold contributions.
2. [Update lowering](../tierweave/training/compilation/updates.py) uses the
   existing owner statistics, optional acceptance and clipping, and per-key
   optimizer computations. Each rank needs one local optimizer slot. Waiting
   for a peer bucket's publication to free this slot would create a cycle.
3. After the old readers retire and resident views are prepared, AG gathers
   updated owner weights. The communication task joins the gather and copies
   remote segments into the prepared views. Each bucket commits the original
   view after completion. The existing joint fence closes the step.

Bind both [shard collectives](communication_operations.md#equal-size-shard-collectives)
on the selected device lane. For a transfer of `B` FP32 payload bytes per
replica, the RS task reserves `B` for packing plus any implementation scratch.
The blocking Gloo reference needs another `B` for its clone. AG reserves `B`
for the receive buffer through the last copy. The tasks execute in sequence.
Set `communication_temporary_bytes` in the executor and in any explicit
scheduling policy, including metadata previews. For two six-element buckets
the Gloo limit is 96 bytes. This excludes persistent fields, optimizer
workspace, allocator overhead and library-internal storage.

`metadata.whole_owner_transfer` shows the chosen preview implementations,
rank and bucket order, key offsets in elements, ordinals and task budgets.
CPU previews model the explicit Gloo references. CUDA previews describe the
native selections without probing hardware. In the optional field map,
`wire_offset` stays relative to its original bucket. Per-bucket update order
lookups point to the shared calls. The [validation record](validation.md#stage-3a-whole-owner-transfer)
separates execution checks from metadata coverage.

### Sliced AdamW

Stage 3b keeps each compute weight and accumulated gradient replicated.
The [slice planner](../tierweave/training/state/sliced.py) walks buckets and
keys in layout order. For `N` elements on `D` ranks the wire carries
`ceil(N / D)` elements per rank. Intersect each rank's segment with each
key it touches. The master and two FP32 moments use those same intersections.
Each intersection retains the key's optimizer settings and update count.
The original bucket owner no longer identifies the optimizer state holder.

For a 15-element tensor on two ranks the valid intervals are `[0, 8)` and
`[8, 15)`. For keys of length five and seven the first rank owns the first
key and one element of the second. If a rank owns no valid elements, it
still contributes its gradients, participates in RS and AG and receives
the new weight version. It allocates no master or moments for that key.

Set `optimizer_partition="sliced"` on `ParameterStore.from_plan` and use
the same choice for `compile_training_preview`. The default `"bucket"`
keeps whole owners. Both functions reject unknown values. The engine
takes the cuts from the store. Rebuild storage to change the partition.
Use a replica group of at least two ranks per transfer, resident FP32
compute weights, FP32 device accumulation and reduction, direct AdamW and
explicitly selected sum RS and AG. Choose the [master and moment locations](#sliced-optimizer-placement)
independently.
Bind all groups consistently on every rank. The whole-owner
switch cannot be combined with sliced storage. Explicit state memory
limits in bytes must admit both the base layout and the resulting local
fields. Use [resharded restore](checkpointing.md#sliced-optimizer-recovery)
to redistribute a saved run.

RS writes valid sums back into the corresponding gradient intervals.
Statistics, clipping and optimizer math read only these intervals. AG
publishes the updated segments after all old readers retire. Padding is
temporary and never enters an optimizer field. For a padded FP32 transfer
of `B` bytes the communication tasks each reserve `B + B / D` bytes.
The Gloo RS reference needs another `B` for the input clone. Inspect
`metadata.sliced_transfer` for wire order and padding, the optional
`field_map` for logical coordinates, and per-rank resources for the
full gradient, valid fields and staging.

#### Sliced optimizer placement

Set `master_weight_residency` and `optimizer_state_residency` on both the
parameter description and the bucket layout. Each field must have one
location across the keys hosted by a rank. Physical pipeline stages on
different ranks can choose different locations. Both moments move together.
Use the following budgets for a rank owning `n` valid FP32 elements in total.

| Master | Moments | Download to host | Upload to device | Pinned bytes |
| --- | --- | --- | --- | ---: |
| device | device | none | none | 0 |
| device | CPU | updated moments | previous moments | 8n |
| CPU | device | direction | updated master | 4n |
| CPU | CPU | reduced gradient | updated master | 4n |

A single pinned slot serves both directions in order. An empty owner skips
the slot and joins the collectives. When both fields live on CPU, use eager
CPU AdamW. The [transfer tasks](../tierweave/training/compilation/owner_transfer.py)
wait for acceptance and reader retirement. Device AG publishes the new
compute weights even for CPU masters. Inspect per-rank
`sliced_optimizer_h2d_bytes` and `sliced_optimizer_d2h_bytes` for payload
in each direction. These exclude inputs, statistics and checkpoint staging.

Host optimizer slices are private to their owners. Validate their actual
sizes against the configured CPU memory domains, including formerly empty
owners. [Shared CPU gradient accumulation](cpu_offload.md) remains a
whole-bucket option. A shared partial sum needs a single contributor per
domain before any future sliced RS.

#### Sliced pipeline execution

With PP or VPP, pass the existing `PipelineConfig`. The planner makes
one transfer per logical stage and replica group. Two chunks hosted on
the same physical rank can use the same communicator and different cuts.
Each transfer has a local wire offset starting at zero. Its valid payload
occupies a separate interval in the rank's packed master and moments.
Inspect `metadata.sliced_transfers` for multi-transfer plans. A single
transfer keeps the original `metadata.sliced_transfer` report.

Each RS waits for the final contribution of its own keys. A physical rank
updates all its valid intervals together, after local reductions, any global
acceptance decision and reader retirement. This uses one candidate window
for the sum of local valid elements. AG publishes only the relevant segment.
The final fence waits for all local commits and pipeline work. Each group
certifies its own optimizer settings in the existing world exchange. A
disagreement in one group rejects execution on all stages.

### Sliced Muon

Use `optimizer_partition="sliced"` with a direct Muon configuration and
`state_names=("momentum",)` on each selected two-dimensional parameter.
Keep masters, optimizer state and gradients on device in FP32. The
orthogonalization phase uses the recipe's configured precision. The
initial path uses eager math and supports direct AdamW on other keys.
Use the existing [managed optimizer path](optimizers.md#tp-task-execution)
when a matrix itself spans TP ranks.

By default the entire matrix is a unit. Pass the same optional
`sliced_unit_layouts` mapping to `ParameterStore.from_plan` and
`compile_training_preview`. For example, mapping storage key `q` to
`OptimizerUnitLayout(axis=0, block_size=2)` declares independent row pairs.
For a 6-by-4 matrix on two ranks the owner boundary is at row three.
Only the middle pair crosses it. Column units use strided intersections.
The head declaration changes the optimizer equation and must remain fixed
on [recovery](checkpointing.md#sliced-optimizer-recovery).

The [unit planner](../tierweave/training/state/sliced_optimizer.py) runs
once per sliced layout. It assigns local units first, then balances the
estimated matrix work across owners of split units. Valid state intervals
retain FP32 momentum. After gradient acceptance each owner constructs the
momentum candidate and optional Nesterov input. A split unit exchanges
that input before normalization. The compute rank uses the original unit
shape for normalization, Newton–Schulz and shape scaling. The return exchange
delivers direction intervals. The [update](../tierweave/training/state/sliced_updates.py)
joins all local returns and AdamW candidates before changing persistent
fields. Replicated compute weights still use the shared publication AG.

Limit FP32 input bytes per group with `optimizer_group_bytes` in the bucket
planner. A single larger unit is rejected. `optimizer_window` limits the
groups in flight. Inspect `metadata.sliced_optimizer_plan` for units, hosts,
estimated work, inter-rank bytes in both directions and the largest
per-rank group payload. Device slots report the window budget. These figures
exclude matrix kernel workspace and transport-library allocations. Explicit
heads use batched math, whose rounding can differ from individual 2D calls,
especially with BF16 orthogonalization.

### Single-stage FSDP

Set both `optimizer_partition="sliced"` and `weight_partition="sharded"`
on the planned store and metadata preview. The default weight partition is
`"replicated"`. Use direct eager AdamW or Muon, resident device FP32 fields,
a replica group per physical key and the explicit shard collectives used by sliced
ZeRO-1. A supplied pipeline layout and the engine's implicit layout follow
the same rule. Exactly one logical stage is required. PP and VPP remain
available to replicated compute weights. Physical parameter packs, host
offload and managed optimizer tasks are outside this path.

Each key is cut independently, including when a bucket has multiple keys.
The original bucket layout supplies parameter shapes, placement constraints,
groups and order. Its full buffer templates do not describe the resulting
allocation. The [store](../tierweave/training/state/sharded.py) retains
only a flat reduced gradient, optimizer fields and a master that also serves as
the committed weight shard. For 15 elements split 8/7 the AdamW FP32
persistent payload is 128 and 112 bytes. An empty owner still participates.
Inspect `metadata.fsdp`, the field map and the per-rank persistent buffers
to distinguish allocated values from padding.

The [compiler](../tierweave/training/compilation/sharded.py) gathers each
declared key before forward, releases the temporary lease after use and
gathers the same version again for recomputed backward. A sum RS returns
each backward contribution to its valid accumulator. Gradient acceptance
and clipping use those accumulated intervals. The final commit advances
the version after old readers and the optimizer finish. No publication
AG is needed. For a single use per microbatch, two microbatches therefore
issue four AGs and two RSs per key under recomputation. A retained call
uses one AG and holds its own padded weight slot through backward. Count
each outstanding use of a tied weight in `sharded_retained_weights`.
Only its backward retirement may release that lease. A failed execution
must drain before reclaiming those slots. Both schedules omit prefetch.

Set `EngineConfig(max_sharded_weight_bytes=...)` to bound the sum of
the largest transient weight slot and all retained leases on that rank,
including padding. Preview reports `required_sharded_weight_bytes` in the
per-rank resources when the limit is supplied. Phase registration checks
its selected slots and rolls back on failure. Distributed step admission
exchanges failures before any rank starts the payload. The default
`None` leaves this check off. A supplied limit requires sharded weights.
See [activation admission](activation_policy.md) for the separate limit
on retained weights and saved forward state.

Independent slots bound the full weights and gradients of one invocation.
Include any padding, the communication lane's temporary buffers, transport
fallbacks, optimizer work, activations and backend workspace when budgeting
device memory. For [sliced Muon](#sliced-muon), budget the complete
mathematical unit even when its persistent momentum is cut across ranks.

`ParameterStore.from_plan` accepts full CPU inputs by default. To bound
host input storage, supply `initial_value_layout="owned"` and one flat
floating CPU tensor per local key in the interval order reported by the
preview. Supply a zero-length tensor for an empty interval. For recovery
allocate those same local shapes with zeroes and restore [format 5](checkpointing.md#sliced-optimizer-recovery)
before constructing the engine. At a drained boundary, [live weight handoff](../tierweave/orchestration/README.md)
exports the committed shards directly into another inference layout.

### Sharded model-parallel modules

Use single-stage FSDP with direct device AdamW for model-parallel calls.
Pass a global `block_plans` mapping to the engine, with
`tuple(call.sharded_plan for call in invocations)` for each rank. Supply
the normal block scheduling policy for communicating modules. Preview
derives the registry from the per-rank invocation declarations. The
single-group path without module communication can omit the registry.

Every rank follows the same invocation IDs and activation policies. The
ordered physical keys can vary across TP lanes. Each replica group must
agree on its projection of those keys at each use. [Joint planning](../tierweave/training/compilation/joint.py)
orders the weight gathers, existing block communication and gradient RS
for each invocation. Reversing equal-shaped keys within a replica group,
omitting a participant or introducing a cycle rejects the plan.

For DP=2 and TP=2, each TP-local QKV key has two replicas. Form the local
matrix from its declared Q, K and V ranges before cutting it into DP shards.
Replicated parameters can have four physical participants. With duplicate
tokens, the example sends the replicated projection bias gradient from
one TP lane per sample. With sequence parallelism, each lane contributes
distinct tokens. The module owns that decision. The storage layer sums
the contributions it receives. See the [NanoGPT comparison](../tests/test_fsdp_model_parallel.py).

In the example, [context parallelism](../examples/training/distribution.py)
assigns different context intervals to CP lanes. The FSDP group for an
unpartitioned weight includes all DP, CP and TP lanes. A TP-local matrix
has only the DP and CP lanes at its TP coordinate. With TP=2 and CP=2,
two duplicate TP lanes see each half of the sequence. When SP is enabled,
each of the four lanes sees a distinct quarter. Include each independent
contribution exactly once. The same block contracts still own the
attention exchanges. Before binding modules, the example checks the
actual groups against token ownership and compares batch shapes within
each context, tensor and pipeline group. It reuses the optimizer setup
exchange for these checks.

For [native expert parallelism](../tierweave/modeling/gpt/components/ffn/moe.py),
the router receives local token contributions on the full replica group.
A dispatched expert sees all tokens sent to its EP lane. Sum its gradients
only across copies of that global expert. With four ranks and EP=2, the
expert groups are (0, 2) and (1, 3). With EP=4, each expert has one owner.
A unique local key borrows a separate compute view and accumulates its
gradient locally. It has no AG or RS. This mixed layout requires the
ordered block registry and at least one multi-rank weight group on every
rank. An empty route still participates in the forward and backward
protocols. Its zero gradient goes through normal optimizer handling,
including any momentum or weight decay. Physical expert packs remain
outside this path.

Keep TP ranges unchanged when changing DP size. The checkpoint provider
agrees on the logical coordinates of each physical key across its replicas.
One rank substituting another lane's equally shaped ranges fails the save.
The store setup also checks partition choices before ranks can enter
different initialization collectives. This adds one metadata exchange to
distributed device-only replicated store setup with a communicator.

### Hybrid shard groups

For direct device AdamW on one stage with one parent replica group, pass
the same `hybrid_groups` declaration to `ParameterStore.from_plan` and
`compile_training_preview` alongside the two FSDP partition options.

```python
from tierweave.core import GroupSpec
from tierweave.training import HybridShardGroups

rows = (GroupSpec("s0", "replica", (0, 1)), GroupSpec("s1", "replica", (2, 3)))
columns = (GroupSpec("r0", "replica", (0, 2)), GroupSpec("r1", "replica", (1, 3)))
hybrid_groups = {"copies": HybridShardGroups(rows, columns)}
```

Keep the parent `copies` in the bucket layout. Register the parent, rows
and columns in the communication mesh. Select the two shard collectives
on every nonsingleton row. The compiler adds a column sum after the row
RS at each use. A singleton row needs only the column sum. A singleton
column needs only the row collectives. Neither case sends a singleton call.

Only the first row contributes to the global squared norm. Every copy
participates in the finite check. Inspect `metadata.fsdp.keys` for the
degree, copy count, ordered groups, valid lengths and per-row padding.
[Field inspection](bucket_layout.md#inspect-field-coordinates) separates
physical owners from norm owners. Setup compares initial interval
fingerprints before allocation. Run `store.check_replicas()` at a drained
boundary to check masters and optimizer state after updates. Format 5
records the group rectangle. A changed-layout restore audits the copies
of each source interval before selecting a reader.

## Shard groups, replicas and capacity

For each logical region let `D` be the size of its actual replica group
after model partitioning. Dense weights, a TP slice and a local expert can
have different `D` on the same job. For the first HSDP implementation,
require `D = S × R` with `R` equal groups of `S` ranks using identical cuts.
Gather weights and reduce-scatter gradients within each group. All-reduce
the corresponding gradient shards across groups before the update. Match
logical coordinates, dtype, reduction and version in addition to group rank.
Validate group membership and order before allocation. Reject an invalid
explicit degree with the affected key and legal choices.

For `D = 1024` and 32 Blocks each contributing 1 GiB of a sharded field,
the ideal payload below excludes padding, temporary views and other fields.

| Shard degree S | Copies R | Persistent payload per rank | Interpretation for a fully sharded recipe |
| --- | --- | --- | --- |
| 1 | 1024 | 32 GiB | Replicated DP when all fields are replicated |
| 8 | 128 | 4 GiB | HSDP with eight-way sharding |
| 32 | 32 | 1 GiB | HSDP with one complete copy per 32 ranks |
| 128 | 8 | 256 MiB | HSDP with 128-way sharding |
| 1024 | 1 | 32 MiB | FSDP across all replicas |

At fixed `S`, increasing `D` increases the number of copies without further
reducing per-rank storage. Under whole-Block assignment, even `S = 1024`
would leave at most 32 owners and at least 1 GiB on the busiest rank. With
cuts inside each Block, every rank can hold 1 MiB from each Block. Report
maximum and mean load, idle owners, padding and actual replication. Never
silently replace a requested split with replication.

For compute weights, the 32 MiB case can still need a 1 GiB TP-local view
for the current invocation and another for prefetch. Budget the peak union
of live allocations per physical rank and memory tier. Include gradients,
activations, optimizer scratch, packing and in-flight transfers. Count shared
storage once and show unknown workspace separately. If one use exceeds the
budget, splitting its transfer into smaller calls alone cannot solve it.
Choose a supported component boundary, TP layout or tiled operation, or
reject the plan with the required bytes.

## Unequal blocks and scheduling costs

Separate three questions when comparing candidates. Equal-sized shards
answer only the first one.

| Decision | Inputs to retain | What to compare |
| --- | --- | --- |
| Storage placement | Valid bytes per field, copies, alignment, aliasing and overlapping lifetimes | Per-rank persistent and peak live bytes against each capacity |
| Compute assignment | Forward/backward duration per use, replay, active tokens per expert, optimizer unit shape and host | Slowest stage or rank and the optimizer work remaining after backward |
| Communication schedule | Earliest producer, first consumer, last reader, participants, startup costs and shared bandwidth | Exposed waits on the critical path, bytes moved and peak temporary storage |

Consider Blocks A, B and C with 128, 1,024 and 256 MiB of compute weights.
At `S=64`, equal cuts of each Block give every rank `2 + 16 + 4 = 22 MiB`
of persistent shards. If A and B need separate full views during prefetch,
those views alone occupy 1,152 MiB. Check that overlap against the budget
before choosing a prefetch distance.

Suppose gathering B takes 4 ms and can start when A begins computing.
If A takes 1 ms, B waits at least 3 ms. If A takes 8 ms, that gather could
be hidden. These are illustrative bounds assuming no contention.
The same layouts can need different schedules. In pure DP every replica
still executes its local model. Unequal Blocks alone do not imply uneven
rank work. PP stage boundaries, uneven token routing and optimizer assignment
can make execution asymmetric.

The [weight planner](../tierweave/training/planning/sharded_windows.py)
builds the same per-key cuts as the store once for a `BucketLayoutPlan`.
Pass the same `hybrid_groups` at construction for HSDP. Reuse it across
ranks and candidate orders. For the [three-key example](../tests/test_sharded_windows.py)
above, let `layout` hold the FP32 keys `w0`, `w1` and `w2` in one group.

```python
from tierweave.training.planning import InvocationProfile, ShardedWeightPlanner

planner = ShardedWeightPlanner(layout)
calls = (
    InvocationProfile("A", ("w0",), .001, 0),
    InvocationProfile("B", ("w1",), .008, 0),
    InvocationProfile("C", ("w2",), .001, 0),
)
times = {"A": .002, "B": .004, "C": .002}
control = planner.plan(calls, rank=0, gather_seconds=times)
candidate = planner.plan(calls, rank=0, gather_seconds=times, prefetch=True,
                         max_sharded_weight_bytes=1152 << 20)
```

The control sums the forward gathers and needs 1,024 MiB of views.
The candidate can start B while A computes. C must wait until B releases
its view because their combined size is 1,280 MiB. In this example
`wait_seconds` falls from 8 to 7 ms. The result assumes independent
compute and communication. Supply a complete forward order for each rank.
Missing gather durations leave the affected and total waits unknown.
A local key issues no gather. For tied keys, `shard_bytes` counts each
valid master interval once. `persistent_bytes` also includes the gradient
and optimizer fields. The view estimate reserves all retained leases
throughout the sweep, matching the engine's conservative slot bound.

An optional `max_gather_bytes` limits the padded output of one estimated
collective round. A round needs at least one FP32 element per participant.
`windows` reports each use's total rounds and largest local input in
`max_gather_input_bytes`. Supply gather times for those round sizes.
Splitting B into 16 rounds of 64 MiB still requires a full 1,024 MiB
consumer view. An infeasible overlap falls back to serial acquisition.
An infeasible serial use raises `InfeasiblePlacementError`.

These are forward estimates only. The engine still issues one gather
per remote key per acquisition, without prefetch. Compare backward replay,
queue contention and coalescing separately before changing that schedule.

The [current profiles](../tierweave/training/planning/profiles.py) distinguish
invocations from unique parameters. [PP estimates](../tierweave/training/planning/placement.py)
exclude optimizer and DP synchronization. The [virtual planner](../tierweave/training/planning/virtual_pipeline.py)
also assumes CPU masters and optimizer state. The [example partitioner](../examples/model/nanogpt/model.py)
divides layers by count. Extend the cost inputs before ranking sharded plans.
Unknown timings stay unknown. Start with explicit layouts and capacity checks,
then use measured costs for the target topology to compare feasible plans.

## Optimizer selection and execution

### Resolve names once, before placement

The [name resolver](../tierweave/training/policy/optimizer.py) supplies
[ParameterSpec](../tierweave/training/state/records.py) with separate choices
for same-shaped tensors. In Muon mode the [nanoGPT default](../examples/training/optimizer.py)
selects two-dimensional parameters under `blocks.`, including the MoE router.
An explicit rule can place that router on AdamW.

1. Build the logical parameter inventory with stable model paths, aliases,
   global shapes and any declared roles. Match before appending rank suffixes
   or flattening packs. Preserve global layer and expert indices. A stage
   may legitimately see no parameters for a rule.
2. Resolve exact names first, then ordered patterns with the first match,
   then an explicit default. Report the winning rule, shadowed matches and
   globally unmatched patterns. Reject conflicting explicit assignments to
   tied aliases and missing coverage. Validate shape and unit compatibility
   against the logical tensor. Require all participants to agree on the result.
3. Emit the existing `OptimizerConfig` or `RuntimeOptimizerConfig` plus any
   `OptimizerUnitLayout`. Derive local specifications, state fields and task
   bindings from that one result. Reserve the planner's `optimizer_configs`
   argument for explicitly [managed units](../tierweave/training/planning/optimizer_tasks.py).
   Keep model-specific defaults in the recipe.
4. Bind group-specific schedules through [step controls](step_behavior.md).
   Algorithm, field geometry and unit boundaries determine structure. Current
   learning rates are execution inputs. Keep parameter names out of mathematical
   kernels and batch by [compatible computations](optimizers.md#muon-matrix-batching).

In this illustrative mixed recipe, each `*` stands for one path component.
See the [JSON configuration](../examples/training/configs/README.md#optimizer-rules-and-learning-rate-groups)
and [framework API](optimizers.md#select-optimizers-by-logical-name).

| Logical selection | Update | Unit or control |
| --- | --- | --- |
| `embedding.token.weight` and a tied `head.projection.weight` | AdamW | One state and update for the shared identity |
| `blocks.*.mlp.router.weight` | AdamW | Separate learning-rate binding |
| `blocks.*.attention.qkv.weight` | Muon | Independent row blocks, axis 0, using the declared head width |
| `blocks.*.attention.projection.weight` | Muon | Independent column blocks, axis 1 |
| `blocks.*.mlp.experts.*.down.weight` | Muon | Complete matrix for each global expert |
| Remaining parameters | Explicit default | Resolve bias and normalization decay in the recipe |

### Separate persistent state from temporary compute

Extend the [optimizer contracts](../tierweave/training/optimizers/contracts.py)
with the minimum information needed by each phase. Declare which fields follow
parameter coordinates, which belong to independent units and which need their
own geometry. Specify required inputs, reduction scope, reference shape, output
layout, dtype and scratch. Keep the complete-unit path for algorithms without a
proven partition rule. Reject unsupported repartitioning before allocation.
Preserve explicitly eligible CPU, fused, compiled and batched implementations.

The storage owner holds a persistent field and commits its accepted region.
A compute rank borrows just the operands for its assigned phase. Co-locate
them when that avoids exchange and fits the budget. Balance persistent bytes,
work per compute rank and transfer costs independently. For instance, FP32
matrices `[4096, 4096]` and `[1024, 16384]` each use 64 MiB. With equal phase
counts, the [task planner's work estimate](../tierweave/training/planning/optimizer_tasks.py)
for whole-matrix Muon scales as element count times the shorter dimension.
It assigns four times as much work to the square matrix. This ratio is a
planning estimate. Report actual duration separately. The existing
[bucket planner](../tierweave/training/planning/buckets.py) requires complete
optimizer timings to select `compute_seconds` balancing.

**AdamW.** After gradient acceptance and any clipping, the master and two
moments can update at matching element offsets. A flat transfer may cross
parameter boundaries. Preserve each member's effective settings and update
count. Fused execution must respect these boundaries and state ownership.

**Muon.** Preserve the [current equations](../tierweave/training/optimizers/muon.py)
and the recipe's complete matrix or independent block boundaries.

| Phase | Proposed location and data flow |
| --- | --- |
| Momentum and optional Nesterov input | Form candidates on the state shard from the FP32 optimizer input. Keep momentum there. |
| Normalization | For a split unit, route the intermediate to its assigned compute rank. Preserve the full-unit maximum, norm, epsilon and conversion order. A distributed equivalent needs numerical validation. |
| Newton–Schulz | Operate on complete declared matrices. Batch compatible units and bound the number of exchanges in flight. |
| Shape scaling and application | Use the original unit dimensions. Return direction regions to the master owners and commit accepted state once. |

An `[8192, 4096]` unit has scale `sqrt(2)`. Recomputing on two local
`[4096, 4096]` slices would give 1. An elementwise phase can still require
global shape metadata. Likewise, choosing per-head instead of whole-matrix
Muon changes the algorithm. Unequal Q/K/V units would require explicit
boundaries beyond today's uniform block size.

Prefer the existing local path for aligned units. Preserve the current
[whole-state host](optimizers.md#tp-task-execution) option when it fits.
For a split unit, pack the intermediate values by participant group. Reuse
the [bounded all-to-all schedule](../tierweave/training/compilation/optimizer_tasks.py)
to send them to the compute rank and return direction slices. Keep aligned
units local even when another unit in the same parameter crosses a boundary.
Overlap adjacent exchanges and math within the optimizer window. Balance
estimated compute, transferred bytes and peak scratch as well as persistent
state. Sharding momentum still requires enough temporary space for the
selected orthogonalization method.

## Step scheduling and parallel composition

### One version through forward, backward and update

1. **Acquire.** Start from committed version `v`. Use the invocation's declared
   keys to prefetch or gather the model's *local* compute view. Reuse it for
   compatible readers of that version. Reserve only the slots on the selected
   transfer route. Keep resident direct views when possible.
2. **Use and release.** [Recompute](activation_policy.md#weight-lifetime-and-prefetch-safety)
   may release after forward and reacquire `v` with the same physical view and
   replay semantics. The [retain adapter](../tierweave/training/adapters/functional.py)
   requires the original forward lease and graph. Keep that lease through
   backward or reject an incompatible release policy. Free storage only
   after all readers and asynchronous users have finished.
3. **Reduce.** Track the last contribution per region, including aliases.
   Allow full-gradient accumulation followed by one reduction, or RS per
   microbatch followed by shard accumulation. Account for the different
   traffic, retained bytes and rounding order. In HSDP, synchronize matching
   copies before consuming the final gradient. Preserve caller-defined global
   loss normalization regardless of subgroup size.
4. **Accept and apply.** Preserve [finite checks and clipping](integrated_training.md#normalization-finite-checks-and-clipping).
   Check participating copies for nonfinite values and count each logical
   gradient element once in the norm. Apply the coefficient in FP32 before
   optimizer math. Independent packing or tentative work may start earlier
   only when its inputs permit. Authoritative changes wait for configured
   acceptance, old readers and commit dependencies.
5. **Publish.** Replicated weights require updated regions at each replica.
   FSDP can publish committed shards at `v+1` and materialize complete views
   on demand. Invalidate old views and preserve the joint plan's commit
   dependencies. A successful [no-update step](step_behavior.md#optimizer-updates-and-successful-steps)
   still advances the published version while masters, moments and optimizer
   counts stay unchanged. A zero learning rate has different semantics.

A rejected gradient cannot advance optimizer state. A failure after native
submission may leave work outstanding or state partially written. Preserve
the first error, stop the affected engine, drain confirmed work and retain
resources whose completion is uncertain. Require coordinated recovery before
further communication. There is no general rollback guarantee.

### Composition checks

**Admit combinations explicitly.** Reuse the model's parameter projections,
communication adapters and stage assignments. Keep module participants,
parameter replicas, shard groups and optimizer compute groups distinct.
For each new group, [trace its topology and binding](component_backends.md#trace-a-components-communication-groups)
and check its ordered calls in both preview and execution preparation.

| Combination | Reuse | Additional proof required |
| --- | --- | --- |
| TP and SP | Model projections, disjoint QKV ranges, token partitioning | Reconstruct the TP-local model view. Validate contributions independently of any cross-TP optimizer assembly. |
| EP | Expert routing, global expert keys and physical packs | Reduce only matching experts. Account separately for dense/router parameters. Ranks with zero routed tokens must follow the agreed protocol. |
| Context parallelism (CP) | Component attention and context groups | Distinguish independent token contributions from already reduced values. Declare whether CP participates in weight sharding. |
| Whole-bucket ZeRO-1 with PP/VPP | Existing scheduling, activation slots and reader tracking | Preserve the existing subgroup, publication and commit behavior as a regression baseline. |
| Sliced ZeRO-1 with PP/VPP | Full compute weights throughout a step | Keep each [transfer](#sliced-pipeline-execution) within one logical stage and replica group. |
| FSDP or HSDP with PP/VPP | Keep stage identities and physical-rank budgets in the layout | Initially reject multiple logical stages. Multi-stage support is deferred until a workload justifies it. |
| Single-stage HSDP | Subgroup ownership, canonical statistics and replica checks | Bind each replica reduction to the same logical shard. Require identical cuts and compatible computation and precision across copies. |
| CPU offload | Per-component placement, CPU domains and bounded slots | Intersect accumulation domains, replica groups, shard subgroups and logical regions. Distinguish memory location, communication representative and update owner. |

### Preserve the pipeline scheduler

For sliced ZeRO-1 with full accumulation, RS can follow a chunk's last
contribution. Publishing updated replicas via AG must still wait for the
old readers and shared arena dependencies of all affected local chunks.
Keep the final commit fence, shared physical-rank windows and current
restrictions on cross-stage and cross-chunk ties. A rank hosting two chunks
does not make their buckets interchangeable.

Share the rules that describe participants, payloads, owner synchronization
and local-only publication. Keep [joint ordering](../tierweave/training/compilation/joint.py)
responsible for issue order alongside P2P and module calls. Keep the
[local builder](../tierweave/training/compilation/updates.py) responsible for
actual gradient readiness, readers and completion. Compare the manifest of
the [lowered step](../tierweave/training/compilation/step.py) with the global
plan independently. Preserve the existing PP/VPP algorithms.

FSDP may need to gather a view before each use and reduce each microbatch.
For the first release, require one [logical stage](../tierweave/core/pipeline_layout.py)
(physical stages times virtual chunks) for FSDP and HSDP. Enforce this at
strategy admission. A single-stage [engine](../tierweave/training/engine/engine.py)
can construct a `PipelineConfig` for communicating components, so its presence
alone cannot determine eligibility. Keep the representation stage-aware.
Any future extension needs a joint order for gathers, per-use gradients
and P2P, with bounded live views under the actual interleaved schedule.

### Enable overlap only where the graph permits it

Review [joint order](../tierweave/training/compilation/joint.py) and
[local update dependencies](../tierweave/training/compilation/updates.py)
together. Let a task wait only for the regions it reads when global checks and
collective order permit.
Separate collective launch order from completion dependencies across queues.
Any relaxation must preserve participant progress, slot reuse, old readers
and publication order. Treat native coalescing as a separate decision with
its own completion boundary. Bind declared [shared resources](resource_topology.md#contention-admission)
for communication and offload even when they use different streams.

## Checkpoint recovery and inference

Use logical coordinates in three different lifetimes.

| Operation | Authority and lifetime |
| --- | --- |
| Training materialization and resharding | A compute view borrows version `v`. Releasing it can leave only the persistent model shards. |
| Optimizer redistribution | Temporary phase operands and directions retire after exchange and application. An execution rank need not own persistent state. |
| Checkpoint restore or live handoff | Read committed logical regions into a separately validated target layout. Checkpoints also carry training state. Inference consumes compute weights only. |

Preserve strict same-layout loading and the explicit [resharded restore](checkpointing.md#resharded-restore)
mode. Direct AdamW and declared optimizer units already support defined
partition changes. Extend the mapping per field, including master, moments,
unit coordinates, version and update count. Match the resolved recipe, control
bindings, dtype and logical unit definitions. A changed rank, host or pack may
be legal. Changing whole-matrix to headwise Muon requires an explicit algorithm
conversion. Validate coverage and replica consistency before writes. Version
new descriptors and state exactly which previous formats they can read.

The current [checkpoint region](../tierweave/training/checkpointing/resharding/contracts.py)
uses ordered intervals on a single axis. A flat cut after element eight of
a row-major `[5, 3]` tensor gives the first rank two rows and two elements
of the third row. Project it into two rectangles with shapes `[2, 3]` and
`[1, 2]`. Map both through any earlier TP ranges and store valid field
coordinates independently of the full replica used by the model. Exercise
the inverse mapping on restore and export before admitting this cut.

For [weight handoff](../tierweave/orchestration/README.md), extend the
[training source](../tierweave/training/engine/weight_source.py) to project
DP fragments through TP coordinates. Export only authoritative committed
weights under a read lease. A resident weight's CPU mirror may be stale.
Use bounded rectangular transfers to the target store, allowing a different
inference topology without first assembling the whole model on a source rank.
Keep request and KV state in inference. The training FSDP schedule ends at
this boundary.

## Scalability of planning and certification

Track the cost of deciding and verifying a plan separately from moving
model data. A small shard group can run inside a large training world.
Reducing `S` limits the scope of some data collectives. It does not shrink
the current world-wide control group.

### Current costs visible in source

| When | What the code does | What to count |
| --- | --- | --- |
| Setup | [Process group setup](../tierweave/runtime/distributed.py) agrees on the group registry. [Training preview](../tierweave/training/inspection/preview.py) can compile descriptions across ranks without model tensors. | Group count, membership entries, rank templates, graph nodes and edges, plan bytes and setup memory |
| First certification or changed generation | [`_certify_pipeline`](../tierweave/training/engine/communication.py) gathers every rank's certificate, communication manifest and graph description with Gloo. Each rank [validates the combined graph](../tierweave/compiler/validation.py). | Serialized bytes by field and rank, duplicate descriptions, validation work and time to first step |
| Repeated steps | [`_select_distributed_plan`](../tierweave/training/engine/communication.py) still exchanges version, phase, microbatch count, controls, capabilities, errors and cache generation. The standard [communicator](../tierweave/runtime/distributed.py) caches a 32-byte digest for the implementation selection field. | Total control packet bytes, agreement latency and reason for any new certification. Account for [optional coalescing negotiation](../tierweave/training/engine/coalescing.py) separately. |

For `P` training ranks and serialized certification packets of size `m_i`,
each rank receives the logical contents of `sum(m_i)` bytes. Across all
recipients this is `P × sum(m_i)`, or `P² × M` for mean packet size `M`.
Measure how `M` changes with topology and model size. This counts logical
copies. Network traffic, peak host memory and elapsed time require separate
observations. A warm cache hit skips the full graph exchange when the
certification generation agrees.

The [manifest validator](../tierweave/core/communication.py) indexes calls
during signature validation. Each group has one collective sequence per
member, including idle members. Point-to-point (P2P) calls append to a
directed peer list. Visit only declared pairs in group order, including a
pair declared by just one side. This preserves peer-local call order and
the first mismatch diagnostic. All-to-all split checks still compare every
declared source and destination.

For `g` members with `C` calls each, the original P2P loop examined
`g × (g − 1) × C` records. At 1,024 ranks with 100 all-reduces each, the
index receives 102,400 calls and the peer loop visits zero pairs. The
[joint graph validator](../tierweave/compiler/validation.py) reuses group
membership sets and collects every launch feeding a shared completion
before freezing its predecessors. These local changes leave the exchanged
metadata and certification protocol intact. See the
[scale comparison](validation.md#local-validation-at-scale).

### Preserve correctness as the world grows

Retain the full validator as a reference. A plan may share structure across
ranks while differing in shard coordinates, owner tasks, expert routes,
queues or reader dependencies. Preserve rank-local launch and completion
edges. Merge collective completions only for matching groups and ordinals.
Check global cycles, missing peers, collective order, resource lifetimes
and the final commit. Never infer equivalence from DP membership alone.

Include resolved optimizer units, field maps, placement, participant order
and communication selections in the relevant plan identities. A change
must invalidate affected cached plans, slots and bindings. Preserve per-step
agreement on dynamic controls and error propagation. A cache hit on one
rank cannot authorize a step on its own. Keep a diagnostic path that names
the differing ranks, keys, operations and generations.

## Migration plan

Keep existing strategies selectable while they serve distinct workloads.
Preserve defaults during migration. Separate behavior-preserving changes from
new algorithms. Upgrade callers, previews, checkpoint descriptors, examples
and tests with the affected owner. Retire superseded representations together
with their callers. Unsupported combinations should fail during preparation
with the parameter, region, group and reason.

| Stage | Deliverable | Acceptance before expanding support |
| --- | --- | --- |
| 0. Capture invariants | Record current DP and whole-bucket ZeRO-1 behavior, including PP/VPP. Add an explicit all-device control and start the scalability work below. | Cover tied uses, mixed placement, direct and managed updates, nonfinite rejection, no-update steps and current plan sizes. |
| 1. Resolve optimizer policy | Move name matching ahead of planning. Keep today's example behavior as an explicit recipe. | Same-shaped keys can select different algorithms and schedules. Changing TP or PP preserves assignments. Reject conflicting aliases. Round-trip resolved settings and controls. |
| 2. Prepare regions and collectives | Project existing layouts through explicit field maps. Admit AG and RS per route. | Retain direct views, numerical units, CPU sharing and publication semantics. Check disjoint QKV ranges, gaps, overlaps, padding and incompatible collective declarations. |
| 3. Enable sliced ZeRO-1 | Start with direct AdamW on device. After recovery, extend to PP then VPP. Validate mixed placement independently. | Verify large, uneven and empty segments, exact-once norm accounting, publication, changed-DP restore, joint ordering and shared stage budgets. |
| 4. Separate Muon state and compute | Retain local and whole-host paths. Add bounded redistribution of split units and return directions to local masters. | Compare whole and headwise recipes separately with their matching unsharded references. Check mixed AdamW/Muon, aligned units without optimizer traffic, split heads, shape scaling, candidate retirement and momentum restore. |
| 5. Bound weight lifetimes | Introduce FSDP first on one stage with recompute. Add shard accumulation and compare retaining versus reacquiring a view. | Validate several microbatches, repeated uses, reader lifetimes, a complete save/resume and delivery to an independently laid out inference store. Reject premature release under retain. |
| 6. Compose and optimize | Add single-stage HSDP and validate TP, SP, CP and EP combinations individually. Evaluate scheduling choices on unequal Blocks. | Check replica agreement, empty expert routes, bounded views, failure retirement and resumed updates. Keep multi-stage FSDP/HSDP outside the release scope. |
| Scalability, starting at 0 | Measure plan size and validation work. Eliminate redundant local scans before evaluating distributed protocol changes. | Preserve validation results on small and asymmetric plans. Track cold and warm costs separately as the rank count grows. |

Stages 1 and 2 can proceed independently against the stage 0 cases.
Sliced ZeRO-1 with PP/VPP, mixed placement, sharded Muon and single-stage
FSDP can proceed independently after 3c. Combining sharded Muon with FSDP
requires both 4 and 5. ZeRO-2 is a possible consequence of the gradient
lifetime choices, with its own validation before exposure.

## Development sequence and acceptance cases

**Stages 0–6 have CPU or metadata coverage.** See the [reference and scale record](validation.md#stage-0-training-baseline),
[name selection](validation.md#stage-1-optimizer-selection),
[field and collective checks](validation.md#stage-2-field-maps-and-shard-collectives),
[shared transfers](validation.md#stage-3a-whole-owner-transfer),
[sliced AdamW](validation.md#stage-3b-sliced-adamw),
[checkpoint recovery](validation.md#stage-3c-sliced-recovery),
[pipeline execution](validation.md#stage-3d-sliced-pipelines),
[optional placement](validation.md#stage-3e-sliced-placement),
[sharded momentum](validation.md#stage-4-sliced-muon),
[the FSDP lifecycle](validation.md#stage-5a-single-stage-fsdp) and
[recovery and reuse](validation.md#stage-5b-sharded-recovery).
[Stage 6 HSDP](validation.md#stage-6-hybrid-sharding) covers direct AdamW.
[FSDP with TP and SP](validation.md#stage-6-tensor-and-sequence-parallelism)
uses the model's existing communication and contribution contracts.
[Context parallelism](validation.md#stage-6-context-parallelism) also has
CPU coverage. [Expert parallelism](validation.md#stage-6-expert-parallelism)
covers separate replica groups and single-owner experts.
[Unequal Block cases](validation.md#stage-6-unequal-blocks) compare
forward windows and enforce the executable full-view budget. The
[scalability track](#scalability-work-and-test-matrix) covers local
validation independently of the storage policy.

```mermaid
flowchart TD
    B["0. Regression cases"] --> N["1a–1c. Name rules and schedules"]
    B --> Q["Scale checks and validator changes"]
    B --> L["2a. Field coordinates"]
    B --> C["2b. Collective admission"]
    L --> T["3a. Whole owners share a transfer"]
    C --> T
    T --> S["3b–3c. Sliced AdamW and restore"]
    S --> P["3d. Sliced ZeRO-1 with PP then VPP"]
    S --> O["3e. Optional mixed placement"]
    S --> M["4. Sharded Muon state"]
    S --> F["5a–5b. FSDP with AdamW"]
    F --> H["6. Single-stage HSDP and model parallelism"]
    F --> J["FSDP with sharded Muon"]
    M --> J
```

Keep each new strategy opt-in. Preserve an unchanged whole-bucket configuration
and a compatible checkpoint for comparison and recovery. Switching layouts
requires a validated restore. Never retry a failed collective in place with
a different strategy.

### 0. Establish a reference that can detect the wrong policy or layout

The [parallel training checks](../tests/test_parallel_training_benchmark.py)
keep the [two-rank workloads](../examples/benchmarking/parallel_training.json)
`training_dp` and `training_optimizer_replication` unchanged as controls.
The tests check explicit assignments for dense and expert keys, including
the router and managed Muon units. The
[dense comparison](../examples/benchmarking/workloads/parallel_training.py)
also calls `optimizer_configs`, so a policy error can affect both sides.

The tied case in the [four-rank reference](../tests/test_optimizer_sharding_training.py)
runs two accepted updates from a fixed initial state with two distinct
microbatches per update. A dense autograd reference and independent AdamW
equations check logical gradients, clipping, published weights, masters
and moments. The test also checks update counts and versions.
Two same-shaped matrices have different decay settings
and one appears twice. Separate tests cover
[nonfinite rejection](../tests/test_engine.py) and a
[successful no-update step](../tests/test_step_behavior_distributed.py).
The former cannot commit optimizer writes. The latter advances the published
version while retaining both moments and the update count. This change leaves
production paths and defaults untouched.

The [ZeRO-1 subgroup checks](../tests/test_optimizer_shard_integration.py)
verify that owner synchronization launches before the next reduction in
ordinary and virtual stages. The operations may overlap. Separate
[publication checks](../tests/test_gradient_communication_order.py) require
readers to release storage before overwrite and publication to finish before
version commit. The two-rank test compares the inherited placement with
`offload=[]`, including allocated arenas, leased staging and published values.
Separate tests cover
[device publication](../tests/test_device_publication.py) and
[transfer slot sizes](../tests/test_component_buffers.py).
CPU/Gloo can exercise the logical device path without establishing GPU costs.

### 1. Deliver name selection on today's storage

| Change | Implementation boundary | Evidence to merge |
| --- | --- | --- |
| 1a. Preserve the existing recipe | During [model construction](../examples/training/distribution.py), the [recipe](../examples/training/optimizer.py) collects names and aliases before partitioning and derives optimizer settings and matrix units together. | [Dense references](../tests/test_nanogpt_training.py) cover default updates and a tied embedding and head. The two-dimensional router still selects Muon in Muon mode. Old default checkpoints resume. |
| 1b. Add explicit overrides | [Policy](../tierweave/training/policy/README.md) resolves [name rules](#resolve-names-once-before-placement). [Inspection](../tierweave/training/inspection/README.md) reports the winner. Only managed units enter task planning. | [Parallel tests](../tests/test_nanogpt_training_parallel.py) cover a single Muon override on an AdamW default, a same-shaped router and expert, TP, PP, EP, a rank without a local match and rank disagreement. [Resolver tests](../tests/test_optimizer_policy.py) reject tied conflicts. |
| 1c. Bind group schedules | [Training](../examples/training/train.py), [GRPO](../examples/grpo/policy.py) and [OPD](../examples/opd/policy.py) use the same controls. With no overrides, `optimizer.lr` and the [resume signature](../examples/training/config.py) stay unchanged. | Tests vary a group's rate on a warm plan, compare the [next update after restore](../tests/test_nanogpt_checkpoint.py) and check [controls on a compute rank without local weights](../tests/test_optimizer_runtime_distributed.py). |

### 2. Prepare two independent changes for distributed execution

**2a. Describe existing fields before splitting them.** The
[read-only field map](bucket_layout.md#inspect-field-coordinates) follows a logical
key through its TP ranges, local offsets, owners and transfer order. It keeps
the direct views and placement checks of the current bucket layout.
[Coordinate tests](../tests/test_field_coordinates.py) invert the
[disjoint QKV example](#coordinates-and-value-semantics).
[Field tests](../tests/test_training_field_map.py) distinguish the
[five- and seven-element cut](#choose-the-cuts-once-per-field) from equal
splits inside each parameter and reject holes, overlaps and padding.
[Preview tests](../tests/test_training_preview.py) cover one Block consuming
two buckets and two Blocks sharing an arena with independent load and release tasks.

**2b. Admit AG and RS per group.** The [runtime](../tierweave/runtime/distributed.py)
binds only explicitly selected shard operations. [Manifests](../tierweave/core/communication.py)
carry input and output shapes, rank order, reduction and temporary bytes.
[Joint certification](../tierweave/compiler/validation.py) checks queues,
completion dependencies and scratch reservations. The [Gloo reference](communication_operations.md#equal-size-shard-collectives)
reserves the RS input clone. [Route tests](../tests/test_shard_collective_runtime.py)
cover independently selected groups and uncertain async completion.
[Two-rank tests](../tests/test_shard_collectives_gloo.py) exercise both
communication lanes and collective rejection before submission.

### 3. Prove ownership and storage separately

Join 2a and 2b on two CPU/Gloo ranks. Use FP32 compute weights, gradients,
masters and both AdamW moments on the compute device, one stage, full gradient
accumulation and one transfer group. Disable offload explicitly.
The counts below describe logical collectives for that group per accepted
update, excluding statistics, control traffic and diagnostic reads.

| Change | Smallest useful case | Expected result |
| --- | --- | --- |
| 3a. [Share communication across whole owners](#whole-owner-transfer) | Two `[2, 3]` weights in separate update buckets, one owned by each rank. | [Two-rank CPU test](../tests/test_whole_owner_transfer_gloo.py) checks one RS after the last contribution, independent owner updates and one AG to publish. Persistent ownership and checkpoint geometry stay unchanged. |
| 3b. Split fields | One `[5, 3]` weight. Send eight elements per rank. The two ranks own eight and seven valid elements respectively. Also cut a transfer across two keys with distinct settings. | Shard masters and both moments in the [store](../tierweave/training/state/store.py). Exclude padding from statistics, updates and logical persistence. Reconstruct 15 compute elements per replica. Repeat with an empty owner and check its participation. |
| 3c. Recover a sliced run | Extend [checkpoint descriptors](../tierweave/training/checkpointing/store.py) and [resharded restore](../tierweave/training/checkpointing/resharding/README.md). Save after update two, load on the same layout and separately into a one-rank target. | Both third updates match uninterrupted execution. Strict restore rejects changed geometry. Explicit redistribution rejects missing regions, inconsistent counters and mismatched replicas before writing. |

For 3b, also compile the [large embedding case](#current-behavior-and-constraints)
without allocating tensors. Expect 384 MiB of FP32 master and moment payload
per rank at DP eight. Report padding, staging and the full gradient separately.
The [benchmark observer](../examples/benchmarking/workloads/parallel_training.py)
compares sliced ZeRO-1 fields at their own coordinates.
[Independent coverage checks](../tests/test_parallel_training_observer.py)
prevent a missing slice from disappearing from both the result and its
reference. Stage 3c exposes the explicit partition choice alongside
whole-bucket ZeRO-1.

**3d. Sliced ZeRO-1 with PP, then VPP.** Start with two stages and two DP
ranks per stage. Compare the next update with a single-stage reference.
Add two virtual chunks per physical rank. Let one chunk reduce while another
still has readers. Check [per-chunk readiness and publication](../tests/test_virtual_joint_schedule.py),
P2P order, bounded optimizer windows and the final commit. Inject a missing
call or wrong group in the local graph and require certification to fail.

**3e. Optional mixed placement.** Move one eligible field at a time. Verify
[CPU sharing](../tests/test_cpu_bucket_layout.py), copy completion and staging
budgets. Reject stale transfer work after changing a region or route. Re-run
the all-device control to detect accidental host traffic. Extend to weight
shards only after the single-stage FSDP lifecycle is verified.

### 4 and 5. Branch after sliced AdamW

- **4. Muon.** First separate aligned and split units in the
  [task planner](../tierweave/training/planning/optimizer_tasks.py). Then add
  the bounded intermediate exchange and return path. The existing
  [Muon CPU boundary](../tierweave/training/optimizers/muon.py) follows
  normalization. Sharded momentum needs a distinct exchange point before
  normalization. Test a mixture of aligned and split heads, a tall whole
  matrix, rejected candidates and restored momentum against their respective
  [unit references](../tests/test_headwise_optimizer_training.py).
- **5a. FSDP with direct AdamW.** Reuse the 3b case with only committed
  weight shards between uses. With one use per microbatch, immediate release
  after forward, recomputation and no prefetch, expect four AGs and two RSs
  for two microbatches. Gather version `v` for forward and backward, accumulate
  reduced shards, then commit `v+1` without a publication AG. Inspect the
  [step manifest](../tierweave/training/compilation/step.py) and bound both
  the full weight view and temporary full gradient. No hidden full persistent
  backing may survive the step.
  Verify preview and preparation for an implicit, explicit or engine-created
  single-stage configuration. Reject both two physical stages and one physical
  stage with two virtual chunks. Apply this admission check to HSDP as well.
- **5b. Recovery and reuse.** Check [reader retirement](../tests/test_training_resident_acquire.py)
  under repeated uses and delayed completion. Reject release of a retained
  forward lease. Repeat the 3c resume test and project committed shards through
  the [weight source](../tierweave/training/engine/weight_source.py) into a
  differently partitioned inference store. Check bounded training initialization
  from owned regions and report the peak host bytes during restore and handoff.
  Admit sharded Muon with FSDP only
  after testing the combined path from 4 and 5.

### 6. Expand one parallel combination at a time

Start after 5b. Each row is a separate integration target.

| Target | First proof |
| --- | --- |
| HSDP | Four ranks. AG and RS within `(0,1)` and `(2,3)`. Sum matching gradients across `(0,2)` and `(1,3)`. Check identical committed copies, one contribution per element to the norm and divergence detection. Reject a matching ordinal with mismatched coordinates. Compare `S=1` and `S=D` with their reference updates. |
| TP/SP, CP, EP | Reuse the [module tests](../tests/test_nanogpt_training_parallel.py). Add one combination at a time. Check disjoint TP ranges, duplicate versus distinct token contributions, and an idle expert with a separate replica group. |
| Unequal Blocks | Reproduce the [22 MiB shard case](#unequal-blocks-and-scheduling-costs). Vary the order and compute windows. Compare waits and peak live bytes. Disable an infeasible prefetch. Reject a use if the full tensor alone still exceeds the budget after transfer splitting. |

Keep the conservative schedule as a control. Evaluate prefetch, retaining
views, queue overlap and coalescing independently after correctness. CPU/Gloo
can establish numerical and ordering evidence. Native asynchronous completion,
device peak memory and throughput require separate target-device runs using
the [measurement criteria](#inspection-and-performance-evidence).

### Scalability work and test matrix

Stage 0 uses [metadata-only preview](../tierweave/training/inspection/preview.py),
the bucket planner and the production validator. Run the
[scale experiment](benchmarking.md#measure-training-plan-scale) under an explicit
host budget. Keep [structural controls](../tests/test_training_scale.py) and
[measured results](validation.md#stage-0-training-baseline) separate. Record
uncompiled cases and their limiting resource. [Indexed validation and
two-rank control measurements](validation.md#local-validation-at-scale)
cover the local changes. A smaller exchange still needs evidence on the
intended topology before changing the protocol.

| Change | Evidence and acceptance |
| --- | --- |
| Establish the baseline | Vary DP across 1, 8, 64, 256 and 1,024 ranks. Use 32, 80 and 128 Blocks in selected cases. Include equal layers, unequal Blocks, sparse P2P, HSDP and asymmetric expert or optimizer owners. Check the [32-Block arithmetic](#shard-groups-replicas-and-capacity) without allocating tensors. |
| Reduce local validation work | Index actual P2P peers in call order. Pure DP must enumerate zero P2P pairs. Reuse group membership sets and accumulate [collective completion dependencies](../tierweave/compiler/validation.py) before freezing them. Compare results with the original validator. Retain full all-to-all split checks. |
| Exercise failures and cache reuse | Cover a missing peer, reversed calls, wrong split, rank-local queue change, cross-rank dependency cycle, stale binding, different certification generations and one rank changing a control. Verify [joint rejection](../tests/test_joint_schedule.py), [queue checks](../tests/test_communication_queues.py) and [cache behavior](../tests/test_training_plan_cache.py). |
| Evaluate smaller exchanges | With Gloo, compare first certification, a warm hit and forced revalidation. Measure serialized bytes by field, slowest rank time, peak host memory and coordinated error propagation. Preserve local checks and the full diagnostic path. |
| Scale the protocol if justified | Compare deduplicated rank templates plus explicit differences, a shared validation result or hierarchical exchange against the reference. Check complete cross-group dependencies and failure propagation. Require an improvement on the intended topology without regressing small groups before changing defaults. |

For metadata-only comparisons, record actual call-list visits, unique peer
pairs, task and edge counts, plan size, planning time and peak host memory.
Pair those with per-rank field bytes, optimizer work and estimated exposed
waits. Include the equal-byte [Muon example](#separate-persistent-state-from-temporary-compute)
and an unknown-time case. Use structural checks for regression tests.
Keep measured latency and throughput in benchmark reports.

### Change impact cases

Use the stages above to exercise the [framework-wide change analysis](development/change_impact.md).
Start with paired regression inputs and explicit expected differences. Add
each comparison to the relevant stage as its metadata becomes available.
The [training lifecycle plan](integrated_training.md#proposed-changes-across-the-training-lifecycle)
also covers components, replay, placement and recovery outside this refactor.

| Stage and proposed change | Expected finding | Counterexample to catch |
| --- | --- | --- |
| 0–1. Change a named group's learning rate | The next accepted step uses the new control with the same update units and moments. | Two equal-shaped parameters both pick up a rule meant for one. |
| 1–2. Replace AdamW with Muon for one projection | Report an algorithm change and its state requirements. Require an explicit initialization or conversion decision before continuing. | An unchanged storage extent silently authorizes reuse of incompatible moments. |
| 3. Change DP degree during restore | Match the logical fields and counters, recompute owners and transfer order, and certify the new participants. Compare the next update on the same global batch. | A matching local offset identifies a different logical slice after redistribution. |
| 5. Change sliced ZeRO-1 to FSDP on one stage | Derive which field cuts can survive. Trace new gather windows, last readers, publication and memory peaks. Check the actual checkpoint descriptors for compatibility. | An old full view is reused after its slot was reassigned, or a gather overwrites a view still needed for backward. |
| 6. Change the HSDP shard subgroup at fixed world size | Compare shard and replica memberships, norm accounting and replica reductions independently. | Matching group sizes hide a different rank order or mismatched copy of a logical region. |

Keep these checks off the step path. Repeat the changed-layout cases from a
clean restore with an independent reference. A change in algorithm needs a
new reference for the requested update. Record its throughput separately
from optimizations that preserve the original rule.

## Inspection and performance evidence

Apply the [six design principles](development/design.md#design-philosophy)
at each stage. Update source maps and capability evidence with the affected
implementation. Extend the [existing preview](public_interfaces.md#what-a-preview-contains)
so a person or agent can trace one logical key to its rule, regions, reduction
participants, update owners, temporary compute hosts and publication dependencies.
Show known persistent and peak live bytes by tier, padding, transfer volumes,
last readers, required staging and unknown workspace separately.
Report [layout and gradient diagnostics](distributed_tensor_semantics.md#feedback-for-contributors-and-agents)
separately from graph certification and numerical test results.

Keep optimization outside step execution. Compare candidates for the same
work, hardware budget, precision and update semantics. A plan identifier
describes declared structure. Record the actual backend choices, executable
revision, workload, environment and observed completion trace alongside it.
Reject infeasible plans before ranking. Missing costs must remain visible
when interpreting structural estimates. Preserve the baseline configuration
and label every unmeasured outcome.

| Evidence | Question it can answer |
| --- | --- |
| Metadata compilation and joint validation | Do regions cover the target, do participants agree on order, and do declared resources fit? |
| Proposed component boundary checks | Do declared inputs and outputs agree on each axis, and does each distinct gradient contribution reach the update exactly once according to the declarations? |
| Reference and distributed correctness runs | Do logical weights, gradients, states, per-parameter steps, versions and subsequent resumed updates agree within stated precision bounds? |
| Native execution and failure tests | Do asynchronous transfers and fused kernels complete before reuse, including partial submission or delayed completion? |
| Completed-step measurements | How do maximum rank time, measured peak memory per tier, packing cost, exposed waits and throughput change on the target topology? |

Reuse [communication comparisons](benchmarking.md#compare-communication-primitives)
and [local optimizer comparisons](benchmarking.md#compare-local-optimizer-calculations)
to isolate costs. Gate ranking on numerical checks and compare [completed
training steps](benchmarking.md#compare-completed-training-steps) with equivalent
starting state. Include synchronization, publication and retirement. Report
changes in reduction order and precision. A faster primitive alone cannot
establish a step-level speedup.

## Design references

These sources inform individual choices. Each implementation still needs
TierWeave's own layout, resource, numerical and completion checks.

- [Megatron's distributed optimizer](https://docs.nvidia.com/megatron/dist-optimizer)
  motivates owner intervals within contiguous buffers. Its
  [FSDP reuse analysis](https://github.com/NVIDIA/Megatron-LM/blob/ce8e70d5f0bf0807cdee81bbf15e87a283d4aee0/megatron/core/distributed/fsdp/src/docs/optimizer.md#L65-L78)
  supports keeping full-replica assumptions local to their policy.
- [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)
  informs prefetch, reuse and live-parameter budgets. Express those decisions
  through the existing placement and lease owners.
- [DTensor](https://docs.pytorch.org/docs/2.15/distributed.tensor.html)
  and [FSDP2](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html)
  illustrate per-axis value semantics and grouped materialization. Keep
  training communications visible even when a component uses a library view.
- [TorchTitan optimizer selection](https://github.com/pytorch/torchtitan/blob/b7708a622bcc503276ef98fa04a9ddfa412f4688/torchtitan/components/optim/optimizer.py#L362-L421)
  and [FlexShard](https://github.com/pytorch/torchtitan/blob/b7708a622bcc503276ef98fa04a9ddfa412f4688/torchtitan/distributed/flex_shard/README.md#L12-L69)
  illustrate name selection and temporary optimizer layouts. Keep logical
  parameter identity separate from both grouping and compiled kernel keys.
- [veScale-FSDP, Algorithm 2](https://arxiv.org/html/2602.22437v3#S6.SS3)
  illustrates sharded momentum and temporary matrix ownership. Keep local
  execution for already complete units and validate any precision change.

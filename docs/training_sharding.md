# Data parallelism, optimizer placement and sharded training

**Design proposal and migration plan.** The current contracts are
[whole-parameter buckets](bucket_layout.md), [ZeRO-1 ownership](optimizer_sharding.md)
and [optimizer tasks](optimizers.md#tp-task-execution). This proposal changes
no defaults, checkpoint formats or public APIs. The [migration plan](#migration-plan)
defines what to demonstrate before enabling each new path.

**Proposed direction.** Keep one training compiler and one execution graph
per rank. Let a communication bucket contain several update owners. Store each field
where its lifetime and capacity requirements permit. Materialize a model or
optimizer view only for the operations that need it. The selected optimizer
recipe fixes the mathematics before any distribution decisions.

- [Current behavior and constraints](#current-behavior-and-constraints)
- [Planning responsibilities](#planning-responsibilities)
- [Layouts and communication](#layouts-and-communication)
- [Optimizer selection and execution](#optimizer-selection-and-execution)
- [Step scheduling and parallel composition](#step-scheduling-and-parallel-composition)
- [Checkpoint recovery and inference](#checkpoint-recovery-and-inference)
- [Migration plan](#migration-plan)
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

| Existing mechanism | What it enables | Constraint to remove |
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
token contributions, while replicated execution can give duplicates. Use the
[component declaration](module_parallelism.md) to sum the former and count the
latter once.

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
| Proposed sliced ZeRO-1 | Full replica | Full accumulation | Regions per owner | RS to update regions, AG updated weights |
| Optional ZeRO-2 layout | Full replica | Retained shards | Sharded | RS as gradients become ready, AG updated weights |
| Proposed FSDP | Persistent shard | Retained shards | Sharded | AG before use, optionally again for backward, RS gradients |
| Proposed HSDP | Shard replicated across groups | Shards synchronized across copies | Corresponding copies of shards | AG and RS inside each shard group, AR across matching replicas |

A whole bucket can remain the preferred assignment. Separate the transfer
group from the region-to-owner map so a large field may split and many
small fields may share a collective. Group by compatible participants,
operation, precision, device, readiness and capacity. Estimate packing,
padding, temporary bytes and delay to the last producer. Do not assume RS
plus AG is faster than reduce plus broadcast on every topology.

For equal-size collectives, map each rank to an ordered segment, record
padding and account for scratch. A rank with no useful elements must still
follow the agreed protocol. For uneven partitions choose a supported transfer
or reject the candidate before allocation. [AG and RS bindings](communication_operations.md#catalogue-and-conditions)
already exist. The [ordinary runtime](../tierweave/runtime/distributed.py)
and [communication contracts](../tierweave/core/communication.py) still need
training-level integration for manifests, queue ordering, resource checks,
backend admission and retirement. Bind only operations required by a group's
plan. Distinguish native RS from an explicitly
selected blocking AR-and-slice implementation with an extra input-sized copy.

## Optimizer selection and execution

### Resolve names once, before placement

[ParameterSpec](../tierweave/training/state/records.py) already supports
different optimizers for same-shaped tensors. In Muon mode the
[training example](../examples/training/session.py) selects two-dimensional
parameters under `blocks.` and uses name suffixes for head layouts. This
also selects a two-dimensional MoE router. A general name policy would
make that choice explicit.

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
   Keep model-specific defaults in the recipe. A shared resolver can live in
   `training/policy` and return plain records to its caller.
4. Bind group-specific schedules through [step controls](step_behavior.md).
   Algorithm, field geometry and unit boundaries determine structure. Current
   learning rates are execution inputs. Keep parameter names out of mathematical
   kernels and batch by [compatible computations](optimizers.md#muon-matrix-batching).

In this illustrative mixed recipe, each `*` stands for one path component.
The configuration syntax remains open.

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
   compatible readers of that version. Reserve host and device slots before
   issuing transfers. Keep resident direct views when possible.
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

| Combination | Reuse | Additional proof required |
| --- | --- | --- |
| TP and SP | Model projections, disjoint QKV ranges, token partitioning | Reconstruct the TP-local model view. Validate contributions independently of any cross-TP optimizer assembly. |
| EP | Expert routing, global expert keys and physical packs | Reduce only matching experts. Account separately for dense/router parameters. Ranks with zero routed tokens must follow the agreed protocol. |
| Context parallelism (CP) | Component attention and context groups | Distinguish independent token contributions from already reduced values. Declare whether CP participates in weight sharding. |
| Pipeline parallelism (PP) and virtual chunks | Existing stage schedule, activation slots and reader tracking | Insert AG/RS into the joint order with point-to-point transfers. Budget reuse per stage and microbatch. Keep current cross-stage and cross-chunk sharing restrictions until an explicit protocol exists. |
| HSDP | Subgroup ownership, canonical statistics and replica checks | Bind each replica reduction to the same logical shard. Agree on computation and precision for replicated state, including nonuniform layouts. |
| CPU offload | Per-component placement, CPU domains and bounded slots | Intersect accumulation domains, replica groups, shard subgroups and logical regions. Distinguish memory location, communication representative and update owner. |

For example, retaining a gathered block across pipeline uses can avoid
repeated AG but increases live bytes. Compare the next use with the
[actual stage schedule](../tierweave/training/engine/phases.py), active
readers and budget. Make this choice per stage and materialization group.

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

For repeated steps, evaluate a compact agreement on an already certified
plan and changing control values. Preserve version, phase, capability,
error and cache-generation checks across ranks. Keep a diagnostic path for
mismatches. Measure control-plane cost separately before changing the
[per-step exchange](../tierweave/training/engine/communication.py).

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

For [weight handoff](../tierweave/orchestration/README.md), extend the
[training source](../tierweave/training/engine/weight_source.py) to project
DP fragments through TP coordinates. Export only authoritative committed
weights under a read lease. A resident weight's CPU mirror may be stale.
Use bounded rectangular transfers to the target store, allowing a different
inference topology without first assembling the whole model on a source rank.
Keep request and KV state in inference. The training FSDP schedule ends at
this boundary.

## Migration plan

Keep existing strategies selectable while they serve distinct workloads.
Preserve defaults during migration. Separate behavior-preserving changes from
new algorithms. Upgrade callers, previews, checkpoint descriptors, examples
and tests with the affected owner. Retire superseded representations together
with their callers. Unsupported combinations should fail during preparation
with the parameter, region, group and reason.

| Stage | Deliverable | Acceptance before expanding support |
| --- | --- | --- |
| 0. Capture invariants | Describe current DP, whole-bucket ZeRO-1 and replicated optimizer cases with the existing compiler. Record representative logical reference updates. | Cover tied uses, mixed residency, direct and managed updates, nonfinite rejection and a successful no-update step. Separate declared behavior from executed evidence. |
| 1. Resolve optimizer policy | Move name matching ahead of planning. Keep today's example behavior as an explicit recipe. | Same-shaped keys can select different algorithms and schedules. Changing TP or PP preserves assignments. Reject conflicting aliases. Round-trip resolved settings and controls. |
| 2. Describe field regions | Project current layouts through explicit region maps first. Add multiple owner segments per transfer, independent field geometry and canonical export mappings. | Existing cases retain direct views, numerical units, CPU sharing and publication semantics. Reject gaps, illegal overlaps, stale copies and padding in a logical field. Verify disjoint QKV mapping. |
| 3. Enable sliced ZeRO-1 | Integrate AG/RS only for groups and backends that support the selected operations. Start with resident, direct AdamW. Extend to declared mixed placements. | Verify the large embedding case, uneven and empty segments, exact-once norm accounting, reference updates, publication and restore under a changed DP degree. Charge every staging slot. |
| 4. Separate Muon state and compute | Retain local and whole-host paths. Add bounded redistribution of split units and return directions to local masters. | Compare whole and headwise recipes separately with their matching unsharded references. Check mixed AdamW/Muon, aligned units without optimizer traffic, split heads, shape scaling, candidate retirement and momentum restore. |
| 5. Bound weight lifetimes | Introduce FSDP first on one stage with recompute. Add shard accumulation and compare retaining versus reacquiring a view. | Validate several microbatches, repeated uses, reader lifetimes, a complete save/resume and delivery to an independently laid out inference store. Reject premature release under retain. |
| 6. Compose and optimize | Add HSDP replica synchronization, PP and virtual chunks incrementally. Exercise TP, SP, CP and EP intersections before enabling each combination. | Certify joint ordering, stage-specific memory bounds and replica agreement. Check empty expert routes, failure retirement, resumed updates and held-out workloads before adopting scheduling changes. |

Stages 1 and 2 can proceed independently against the stage 0 cases.
Direct AdamW can exercise stage 5 after stage 3. A claim of sharded Muon
support also requires stage 4. ZeRO-2 is a possible consequence of the
gradient lifetime choices, with its own validation before exposure.

## Inspection and performance evidence

Apply the [six design principles](development/design.md#design-philosophy)
at each stage. Update source maps and capability evidence with the affected
implementation. Extend the [existing preview](public_interfaces.md#what-a-preview-contains)
so a person or agent can trace one logical key to its rule, regions, reduction
participants, update owners, temporary compute hosts and publication dependencies.
Show known persistent and peak live bytes by tier, padding, transfer volumes,
last readers, required staging and unknown workspace separately.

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

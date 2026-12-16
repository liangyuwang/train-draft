# Runtime architecture

The packages separate shared contracts (`core`), execution and weight storage
(`runtime`), generic graph certification (`compiler`), and training contracts,
state and scheduling (`training`). The functional training adapter lives in
`training.adapters`; `modeling` contains model construction and computation.
Training placement lives in `training.planning`. The shared comparison runner,
measurement database and graph simulator live in `tierweave.benchmarking`.
Callers supply their own workload registry and experiment settings. The
[benchmark examples](../examples/benchmarking/README.md) use this public
interface and the existing component and configuration registries.
The top-level package exports only basic graph types. Shared package imports
do not load training or PyTorch. See
[package structure](package_structure.md) for dependency rules and API ownership.
Repeated execution follows the [development guide](development/README.md#repeated-execution):
prepare structural metadata at its owning layer, use bounded guards during
execution, and invalidate on relevant changes. These rules apply to new
components and backends too.

Within training, functional packages separate persistent state, layout planning,
pipeline policy, graph compilation, engine lifecycle and inspection. The
[training source map](../tierweave/training/README.md) provides a short reading
route for each responsibility. `training.planning` chooses placements and
ownership; `training.compilation` lowers selected plans to tasks;
`training.engine` selects, certifies and executes them. `training.inspection`
uses that same compilation path with metadata-only inputs.
The [training sharding proposal](training_sharding.md) describes how a
bucket could span several update owners and how to schedule sharded weights.

The [change impact proposal](development/change_impact.md) follows a change
through the same owners. It connects [training and recovery](integrated_training.md#proposed-changes-across-the-training-lifecycle),
[serving and rollout](inference_design.md#proposed-inference-development-stages)
and [independent evaluation](benchmarking.md#benchmark-native-development-plan).
An application can compare two alternatives offline while each engine retains
control of admission, execution and state publication.

## Inference boundary

Inference reuses `modeling`. Attention/Model own cache representation,
read/write semantics and cross-layer sharing; inference engines own request
lifecycles and logical cache bindings; runtime supplies storage, transfers and
completion-based retirement. Cache handles and invocation metadata are passed
explicitly, with no requirement for one cache per layer. The first implementation
provides paged KV state, chunked prefill, token decode and in-process batching.
Serving separates generation jobs from retained sessions so tool waits and later
appends reuse history without keeping a batch slot occupied. Session release and
service close retire cache only after submitted computation completes.
Its engine consumes an explicit inference adapter, using the same `WeightStore`,
`PinnedPool` and `Executor` mechanisms as training. Adapters bind model schemas,
precision and compute calls; shared prepared Torch injection preserves parameter
aliases and hooks. Concrete paged views and cache-specific native planning live
in inference backends. Reusable Linear/MoE kernels, quantization and operand
layouts live in modeling backends; inference adapters own their prepared
instances and completion-safe resource lifetime. Modeling consumes a small
shared computation-state protocol, without depending on an engine or its storage
representation. Shared-prefix state and additional distributed layouts remain
extensions. See
[inference and KV cache ownership](inference_design.md).

## Identity, execution and placement

- `ParameterSpec.key` identifies a registered local parameter. Aliases and
  repeated uses share that key. Explicit [optimizer units](optimizers.md#tp-task-execution)
  can span several TP storage keys or divide a logical parameter into
  independent matrices.
- `Invocation.id` identifies an execution site. Multiple sites can reference
  the same parameters. The graph compiler adds microbatch identity.
- `ParameterProfile` describes unique storage; `InvocationProfile` describes
  each call's work, temporary memory and retained activations.
- `PlacementPlan` chooses stage boundaries and reports modeled memory/cost.
  `BucketLayoutPlan` groups compatible parameters, assigns bucket owners and
  specifies arena regions before allocation. `ParameterSpec` selects numerical
  optimizer settings; its owner is derived from the layout for planned stores.
  Communication groups identify actual parameter replicas.
- `TaskGraph` states dependencies, resource claims and a fixed communication
  order. Backends implement the asynchronous completion contracts.

The low-level graph is independent of the reference block engine, and explicit
placement can be supplied without invoking the automatic planner.

`core.storage.StorageArena` describes typed memory, regions, rank visibility and
allocation endpoints without requiring any training state. The training-owned
`BucketLayoutPlan` validates the relationships between backing, gradients,
masters and optimizer state, then exposes their shared storage descriptions.
Its CPU hierarchy projects to `core.collectives.CpuCommunicationPlan`, containing
only payloads, groups, representatives and roots. The runtime executes these
routes without interpreting the producing training layout.

## Unified compilation

`TrainingEngine` uses `FunctionalStageLowerer` for both a local block sequence
and a distributed pipeline. `PipelineGraphBuilder` supplies stage-local 1F1B
dependencies, boundary sends/receives and activation slots; the lowerer expands
each stage operation into weight staging, H2D, block math and CPU retirement.
`UpdateGraphBuilder` adds the same reduction, optimizer and publication path in
both cases. One executor sees the complete local DAG.

`PipelineConfig` contains global boundary specifications and a unique parameter
registry. Registry entries identify the stage, actual replica group, complete
shape, compute dtype and owner. Each rank validates its local store against the
registry. Residency and window sizes may differ across stages; repeated uses
within a stage share one key and one optimizer update.

`plan_joint_communication` expands the logical pipeline across all replica lanes,
then inserts reductions, owner-norm statistics, publications and a final world
commit fence. Reductions can overlap the earlier stages' backward drain. Ready
pipeline transfers take precedence; publications follow the global bucket
order, also used by bounded optimizer slots. Legacy registrations have singleton
buckets. Graph ordering is deterministic,
not a function of which rank happens to become ready first.

## Parameter states

`runtime.WeightStore` owns CPU compute-weight backing, optional resident device
weights, transient weight leases and versioned publication. It allocates no
training gradients, FP32 masters or optimizer moments. `runtime.PinnedPool`
provides bounded host staging. `training.ParameterStore` composes these runtime
mechanisms with explicit gradient storage, owner-only master/optimizer state,
updates and training checkpoint metadata; it remains the store passed to
`TrainingEngine`.

The public store remains one object with one authoritative entry mapping and
one coordinated lock. Its private implementation groups separate gradient,
optimizer-update, publication and snapshot methods inside `training.state`;
they do not create additional stores or independent lifecycle state. Likewise,
the engine's phase, plan-cache and communication helpers operate on the same
engine instance. Drained tensor snapshot export/validation/restore lives in
`training.state.snapshots`. The [checkpointing layer](checkpointing.md) uses
PyTorch Distributed Checkpoint for tensor persistence and coordinates
synchronous or asynchronous publication and restoration for named state owners,
with separate logical and physical layout descriptions. Applications register
their RNG, progress and scheduler/data state. Async persistence begins only after
the independent CPU snapshot is complete, uses an isolated communication group,
and retires before the next snapshot allocation. Explicit resharded restoration
maps global parameter and optimizer identities into new ownership, storage and
supported tensor partitions. It uses the same [rectangle planner](../tierweave/resharding/README.md)
as inference weight loading and [live weight handoff](../tierweave/orchestration/README.md).
Handoff uses the published training compute tensors, bounded peer-to-peer transfers
and a fresh destination store. Training checks the [optimizer compatibility rules](checkpointing.md#resharded-restore)
before binding the plan to checkpoint reads.

Weight staging reserves source readers and destination slot/accounting before
copying. The synchronous CPU copy runs outside the store and pool metadata
locks; failure retires both reservations. Only actual copied backing tensors
receive source readers, so ordinary prefetch does not block a retained-cache
load. These short readers retire when copying finishes, and H2D validates the
entire staging version before allocating device storage. Pool budgets and
generation checks still cover copies in progress. Independent CPU tasks may
run concurrently within the worker and admission limits; shared-gradient writes
retain their existing locks and explicit accumulation dependencies. See
[runtime profiling](runtime_profiling.md) for the opt-in timing boundaries.

`training.adapters.FunctionalBlock` depends on the shared `core.WeightView` and
the training-owned `GradientSink` protocol. Backward asks `parameter_version(key)` and calls
`accumulate(key, gradient)`, without reaching into a training store's entries.

Every local replica allocates a CPU compute-precision backing value and a
gradient accumulator. Device-gradient placement keeps that accumulator on GPU,
with FP32 storage by default or explicitly selected BF16 storage;
CPU-gradient placement shares backing and accumulator within each replica-group
and selected accumulation-group intersection inside a coherent memory domain.
Resident parameters additionally keep GPU
compute weights. Streamed parameters acquire transient leases. Only the owner
holds FP32 master and momentum/Adam state, each independently placed on CPU or
device. Both default to CPU; device master weights require resident compute
weights. See [component placement](cpu_offload.md).

Module participation, parameter replicas, pipeline paths, physical hosts and CPU
memory domains are separate contracts. `ResourceTopology` supplies sharing
capabilities and optional path metadata; `ParallelTopology` supplies a group
registry and explicit PP paths. `ParallelMesh` remains a compatibility builder.
The bucket plan uses domains for capacity, accumulation groups for sharing, and declared
access costs for placement and balanced owner/representative preferences. The
runtime's shared-memory backend must implement the declared domain, so physical
host identity alone is no longer the universal sharing boundary. See
[resource topology](resource_topology.md).

With a device gradient, CPU master and CPU state, ordinary eager Muon follows
this update sequence.

```text
committed version t
  -> stage CPU backing -> H2D -> lease t -> compute/recompute
  -> completed last reader -> release lease
  -> completed all gradient contributions -> SUM to owner
  -> local backward phase complete
  -> stage optimizer state -> H2D -> GPU direction/new state
  -> D2H complete -> accepted step -> CPU master update
  -> owner H2D -> replica broadcast -> replica backing D2H
  -> publication commit -> committed version t+1
```

Ordinary eager AdamW uses the same reduction and publication boundaries. Each
owner downloads its reduced gradient and updates its master and both moments
together on CPU after acceptance. Both weight-residency policies support these
routes. For Muon the new momentum returns to CPU for commit with the master.
CPU-gradient placement uses
bounded D2H accumulation, domain-representative CPU reduction and CPU optimizer
preparation, retaining GPU orthogonalization for Muon; see [CPU offload](cpu_offload.md).
When either authoritative component lives on device, a component update stages
only CPU inputs, computes device candidates, commits device components after
acceptance, then transfers CPU-destined results. Device masters with resident
weights and device gradients publish directly into fixed device compute-weight
storage. Replica groups receive those weights through their existing broadcast;
local publication needs no communication. CPU optimizer-state placement keeps
its own transfers without forcing a weight mirror. Shared CPU-gradient publication
continues using its host protocol and old-reader barrier.

The runtime tracks the published version and the versions of device and CPU
copies separately. Resident reads require the published device version; streamed
reads require current CPU backing. A stale resident CPU mirror is materialized
explicitly at a drained host-read boundary, including training snapshots.
Pending publications still block readers and snapshots. CPU initialization,
fixed storage identity and completion-before-publication rules are unchanged.
Ownership distributes complete matrices or registered matrix groups, rather
than independently orthogonalizing flat slices. Only the owner executes each
parameter's Muon update; other replicas reduce gradients and receive the new
compute weights. Bucket packing never turns several parameters into one Muon
matrix or duplicates its Newton--Schulz work across replicas.

When a parameter's replica group has one rank (or no communicator is used),
publication does not broadcast or copy the owner's backing back through D2H.
Streamed weights commit the CPU backing prepared by the master update directly.
Resident weights with CPU masters stage that backing and perform one H2D
transfer. Eligible device-master buckets use the direct path above. Version
checks, old-reader retirement, finite acceptance and optimizer-window release
still apply. Slot admission excludes transfers removed by direct publication;
other publication routes retain their conservative bounds.

`PinnedPool` bounds transfer bytes and fails explicitly when the budget is
insufficient. Engine initialization preallocates typed host and weight-transfer
slots, but only registers capacities for device optimizer scratch groups.
Those groups allocate the requested typed storage when leased and drop their
tensor references after actual device consumers and transfers complete. The
offloaded-state update paths cannot acquire them until the local backward phase
has completed, including shared uses and CPU gradient accumulation. They do not
reserve idle GPU optimizer packets throughout forward/backward. Device-resident
authoritative master/state tensors retain their configured persistent placement.
Generation counters are separate from numerical versions. CPU authoritative
state is pageable. Planned stores allocate persistent shared arenas once and
bind parameter/bucket views.
The block engine limits prefetch and optimizer windows and checks the same
conservative slot budget exposed in previews. See [bucket layout](bucket_layout.md).
Input pinning and small scalar/statistics buffers are separate from that pool.
Activations, gradients and kernel workspaces also require a GPU memory budget.

Inside the optimizer phase, different owner buckets can overlap state H2D,
Muon computation and result D2H. A bucket's next state and update direction both
return when their authoritative location is CPU. The update/publication window
still bounds the whole bucket lifecycle; two slots permit pairwise overlap,
while three different buckets simultaneously occupying H2D/compute/D2H require
at least three slots under this rule. Extra slots increase admitted temporary
capacity rather than preallocating all of that capacity on device.

Preview `reserved_device_transfer_slot_bytes` is the admission capacity, not a
measurement of allocated CUDA storage. It is split into
`preallocated_device_transfer_slot_bytes` and
`temporary_device_transfer_slot_capacity_bytes`; each slot reports its
allocation policy. Releasing a temporary slot returns its storage to the tensor
allocator for reuse. CUDA allocator caches may still report reserved memory;
the runtime does not call `empty_cache()` or force a device-wide synchronization.

## True streaming and recomputation

Deleting a module's weight reference does not release tensors saved by autograd.
The default `FunctionalBlock` policy runs forward without grad, retains input/output plus RNG state,
and recomputes under the same weight version in backward. Its `retain` policy
keeps the original graph and forward weight lease through backward. Streamed
keys used by retain blocks occupy a separate step cache, leaving transient
prefetch slots free to progress. Shared uses contribute
to the same declared gradient buffer; the update waits for **all** backward uses and old-version
lease releases.

The adapter replays default-generator dropout and restores the outer CPU/CUDA
RNG state. It rejects registered buffers and changes to training mode. Modules
must not mutate parameters, inputs or Python state. External generators need a
custom replay contract. Declared activation bounds and cache capacity feed the
retained-state admission budget. See [activation policies](activation_policy.md)
for retirement gates, shared-arena publication fences and budget exclusions.

FP32 is the default persistent gradient dtype. With BF16 functional weights,
autograd first produces a BF16 weight gradient. Native accumulation performs
FP32 addition; selecting BF16 device storage rounds the sum back to BF16 after
every contribution, rather than retaining an FP32 sum. CPU storage remains
FP32. BF16 device reduction uses the declared BF16 wire dtype, without a claim
of FP32 collective arithmetic. True FP32 weight-gradient GEMM output requires
a specialized adapter; this implementation does not provide that kernel.

## Asynchronous completion

`Task.action(context)` enqueues work on the current lane and returns a Python
result. A returned CUDA Tensor may exist before its contents are ready:

- CUDA consumers wait on the producer event in their own stream.
- CPU consumers launch only after actual completion. This protects D2H reads,
  CPU updates, pinned-source mutation and storage recycling.

The backend retains input/output storage, tracked work and explicitly retained
objects until completion. The executor retires outputs after consumers capture
them, rather than retaining all activations for the whole step. Resource capacity
is held until actual completion, not merely enqueue.

CUDA actions must not launch untracked work on another stream. Distributed work
registers with `context.track_work`; the backend orders its current stream after
NCCL before recording its completion event. CPU actions must remain CPU-only.
Custom adapters own external tensor stream handoffs and storage lifetimes.

Ordinary device communication declares a queue matching its process group.
The engine negotiates one mode across all ranks before certifying the graph:
supported setups use separate queue streams with a common host launch order;
unsupported or unproven setups retain a serial completion chain. Same-queue
operations and explicit data dependencies still wait for completion. Steady-state
1F1B boundary exchanges submit the forward activation and backward gradient in
one P2P batch. Warmup and drain preserve the stage's send-before-next-receive
order. See [communication concurrency](communication_concurrency.md),
[PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html) and
[process-group semantics](https://docs.pytorch.org/docs/stable/distributed.html).

Custom fused distributed tasks can opt into a separate declared launch-order
contract on COMPUTE, AUX_COMPUTE or COMM. Their registered backend finalizer must
join all internal work into whole-task completion. The complete graph also
certifies CUDA stream FIFO, device queue and CPU_COMM order, and finite resource admission.
Ordinary CPU tasks use a bounded worker pool and explicit data/lease dependencies
instead of a lane-wide completion chain. Enabling launch order does not silently
remove those physical constraints. Unannotated and fused tasks remain
completion boundaries around ordinary queues; fused launch domains retain
their declared adapter contracts. See
[fused operation contracts](fused_operations.md) for registration, certification
and the limits of this extension.

## Distributed topology and normalization

`ParallelTopology` registers named groups and equal-length, stage-ordered PP
paths. Block contracts select their module participant groups; parameter records
select the actual replica groups and optimizer owners. Group labels do not
implement parallel algorithms or imply physical co-location. `ParallelMesh`
converts its legacy replica/stage/expert-lane coordinates to the same explicit
relationships. See [parallel contracts](parallel_contracts.md).

The application initializes distributed state and binds the CUDA device first.
Group creation is explicit and identically ordered on all ranks, including
nonmembers. Optional setup warmup initializes NCCL before subset P2P calls.
Imports do not initialize distributed state.

Communication tasks have predetermined order IDs. Local readiness never changes
that order. Explicit Gloo preflight validates group, operation, root/peer, dtype,
shape, order and all-to-all split counts, then rejects cycles in the merged
communication completion graph. The integrated engine gathers the fully lowered
rank graphs and uses `compiler.validate_joint_graphs` to collapse matching
communication endpoints and validate their
combined compute, offload, slot-reuse and communication dependencies. This
includes dependencies absent from an abstract PP schedule. The first distributed
step requires a world-sized Gloo control group. Later steps agree on phase,
microbatch count and cached certification generation; new or mismatched plans
require joint recertification. Topology and incompatible storage changes require
rebuilding all engines together. Initial numerical weights must agree across replicas;
metadata validation does not compare all parameter bytes.

Preflight entries describe communication launch order and queue identity.
Full rank-graph certification also checks completion dependencies, the selected
concurrency mode and executor admission limits. A `batch_p2p` entry represents
one atomic same-peer exchange with ordered `P2PMessage`
signatures. Its two endpoints are collapsed as a whole when certifying the
combined rank graphs; the messages are not modeled as sequential completions.
Both peers must agree on batch boundaries and complementary message order.
Arbitrary multi-peer batches need a separate graph/manifest contract; the raw
batched-P2P primitive does not override this scheduling contract.

Roots and peers use global ranks. All reductions use SUM. For token-sum loss,
pass `loss_scale=1/global_valid_tokens`. Dense and expert group sizes differ, but
both must represent the same objective. Do not divide expert gradients by a
smaller group size again. Distributed parameter order is explicit and globally
agreed; local order defaults to reverse earliest forward use to prioritize
gradients that become ready first, including shared weights.

## Clipping, failure and step boundaries

Finite checking introduces a global acceptance fence before authoritative CPU
or device component commits.
Finite-only checks reduce an FP32 nonfinite flag without computing a norm.
For clipping, owner gradients contribute once to a single FP32 world SUM of
`[sum_of_squares, nonfinite_flag]`. Each owner computes its local statistics
where the gradient lives. Partial scans group unique parameter keys by bucket
and final block contribution; each waits for only its bucket reduction. Device
partials use the `AUX_COMPUTE` stream, allowing them to overlap unrelated backward
work on the compute stream. Shared parameters enter one final-use partial only.
Per-location scalar merges precede the single global collective. When any global bucket uses CPU gradients, device
summaries move to CPU and merge with independently computed CPU summaries before
the CPU collective; otherwise the collective stays on the compute device.
Packed buckets and certified communication/admission order remain readiness
constraints; the statistical split does not repartition or reorder them.
There is no gradient relocation or global max-abs prescaling pass. Nonfinite
gradients or squared-norm overflow reject the update. The accepted scalar
`min(1, max_grad_norm / (sqrt(sum_of_squares) + 1e-6))` scales optimizer
inputs in FP32 without rewriting BF16 gradient storage. On the
default CPU-authoritative path, GPU candidate updates may be speculative after
the local backward phase while authoritative state waits for finite acceptance.
Clipping waits for the accepted coefficient before candidate computation.
Component updates with device-resident master/state wait for acceptance before
preparing the update. These numerical checks do not bypass the offloaded-state
phase gate or change collective ordering.
Unused parameters have zero gradients, with consistent momentum/decay semantics.

The engine drains publications at `train_step` return. In the integrated PP
path the final world fence waits for local CPU publication commits, all weight
leases, record retirement and pipeline completion. Every stage therefore starts
the next step under the committed version. It overlaps work inside a step but
does not start step t+1 forward during step t publication. The callback-only PP
runtime also supplies a synchronous completion fence. Custom
multi-step graphs need per-parameter version/read dependencies before removing
these conservative boundaries.

Exceptions are fail-stop. Scheduling stops after a reported failure; backend
close drains launched work while retaining its buffers. A failed store may have
outstanding leases or partial commits and must be recreated from a checkpoint.
In-memory rollback and distributed process-failure recovery are not implemented.

`state_dict` and `load_state_dict` are drained-boundary primitives requiring
matching keys, ownership, shapes, dtypes and optimizer settings. They do not
reshard checkpoints across worlds themselves. The checkpoint layer coordinates
rank files, publishes a global manifest, and can prepare a target-compatible
snapshot through its explicit reshard mode before invoking these primitives.
Checkpoint export normalizes device master/state tensors to CPU through explicit
blocking copies at the drained boundary; restore targets the configured placement.

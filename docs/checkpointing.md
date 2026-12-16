# Training checkpointing and layout changes

`tierweave.training.checkpointing` adapts named training states to PyTorch
Distributed Checkpoint (DCP), then restores them after coordinated validation.
It supports a single worker or a complete distributed training world,
independent CPU snapshots and synchronous or asynchronous persistence on a shared
filesystem. The source map is in its
[package README](../tierweave/training/checkpointing/README.md).

Loading defaults to exact-layout resume. Explicit `reshard=True` supports
DP/world-size changes, ZeRO/HSDP owner/copy changes, store-key remapping and
bucket/pack reorganization. It can repartition direct AdamW parameters and their
first and second moments across declared TP layouts. Distributed optimizer tasks
can retain their complete state while their parameter shards move. See [resharded restore](#resharded-restore).

DCP owns distributed tensor reads/writes, storage metadata and read/write plans.
TierWeave owns logical state identity, physical placement contracts, drained-step
admission, optimizer/task consistency and application state restoration. The
backend uses public DCP APIs from the existing PyTorch 2.5+ dependency; it does
not require FSDP or DTensor in the training execution path. See the
[official DCP tutorial](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html).

The proposed [SSD offload tier](ssd_offload.md#temporary-offload-and-checkpointing)
extends a live working set; temporary files and I/O completion do not establish
a recoverable checkpoint. Coordinated capture, validation and publication remain
checkpoint responsibilities. SSD offload is not implemented.

## CUDA migration boundary

**Migration status: checkpointing is CUDA-coupled.** Its public RNG selection,
saved state schema and restore compatibility rules need review when adding a
different accelerator backend. CPU-only checkpoints remain supported: omitting
`cuda_devices` does not enumerate or initialize CUDA, and DCP persistence uses
CPU snapshots and Gloo coordination. This dependency belongs to TierWeave's
checkpoint contract, not a requirement that DCP always run on CUDA.

| Location | CUDA coupling to handle during migration |
| --- | --- |
| [`RNGState`](../tierweave/training/checkpointing/states.py) | The public `cuda_devices` argument, descriptor fields `cuda_streams`/`cuda_devices`, and payload field `torch_cuda` explicitly name CUDA. Named generators accept only CPU/CUDA and record their device types and placements. |
| [Runtime RNG helpers](../tierweave/runtime/backends/rng.py) | Selected default CUDA generators and CUDA get/set-state callbacks implement capture/restore. Validation creates a scratch generator on the declared device; CPU byte tensors do not make its RNG format portable across backends. |
| [`ParameterStoreState`](../tierweave/training/checkpointing/store.py) and [restore validation](../tierweave/training/checkpointing/manager.py) | Store descriptors include `device_type`; RNG descriptors include selected device identities. Exact-layout loading compares both descriptions. Resharded store loading preserves device type; selected application/RNG states still require exact descriptors. Cross-backend migration is not inferred. |

A migration therefore needs an explicit compatibility policy for old checkpoint
schemas, device identities and RNG formats, alongside any transfer changes.
Moving native calls behind runtime helpers alone does not decouple the saved
format. See the repository [CUDA dependency map](cuda_dependencies.md) for the
other migration boundaries; the current schemas and behavior are unchanged.

## State owners and usage

```python
from tierweave.training.checkpointing import (
    CheckpointManager, ParameterStoreState, RNGState, MappingState,
)

progress = {"consumed_tokens": 0}
states = {
    "store": ParameterStoreState(store, parameter_shards=declared_parameter_shards),
    "progress": MappingState(progress, schema="training_progress"),
    "rng": RNGState({"data": data_generator},
                    cuda_devices=[store.device] if store.device.type == "cuda" else []),
}
compatibility = {"model": model_recipe, "data": dataset_identity, "schedule": schedule_recipe}

# Close the manager before destroying any training/control process groups.
with CheckpointManager(output_dir, rank=rank, world_size=world_size,
                       control_group=gloo_control_group) as manager:
    # Complete model/storage initialization and seeding before restoration.
    if resume_path is not None:
        restored = manager.load(resume_path, states=states,
                                expected_compatibility=compatibility)
    # Build TrainingEngine from the restored store, then run training.
    # At a completed, drained step boundary:
    pending = manager.async_save(step=engine.version, states=states,
                                 compatibility=compatibility)
    # Continue training while DCP persists the independent CPU snapshot.
    # At a common boundary on every rank, or automatically at context exit:
    published_path = manager.wait()
```

All ranks call save/async_save/load together, with the same registry, checkpoint step, path,
compatibility and metadata. The manager owns no engine or numerical state.
Call snapshot capture on the training thread at a drained step boundary; training
may resume after `async_save` returns. Do not load into a store whose existing
engine is still in use. Reconstruct the engine from the restored store: its
training version is distinct from each parameter's optimizer update count.
No-update steps preserve optimizer counts while advancing the training version.

`ParameterStoreState` validates saved versions against the declared checkpoint
step. `MappingState` holds a caller-owned dictionary with fixed keys and offers
pure `validator(state)` and `step_validator(step, state)` callbacks. Use the
latter for relationships such as step versus consumed tokens. Its restore
preserves the dictionary identity and replaces its values with CPU copies.

### Replica value validation

`ParameterStoreState(store, replica_validation="exact")` retains the default
bitwise comparison of replicated compute weights, master weights and optimizer
state. Set `replica_validation="off"` explicitly to omit those tensor-value
comparisons during save and same-layout restore. Every participating rank must
select the same policy. Layout, ownership, tensor schema, integer optimizer
steps, task epochs, training versions, drained-state admission and file integrity
checks remain mandatory. The policy is a current operation setting, not a saved
state-layout or optimizer-recipe change; an `off` checkpoint can later be loaded
with `exact`, which rejects differing replicas before any provider is applied.

For each planned bucket, `exact` compares compute weights on every member of
its parameter replica group, including ranks without optimizer state. Master
weights and optimizer state are compared only across owners of the same logical
shard or optimizer unit. Independent TP partitions keep distinct identities.
Same-layout persistence keeps each rank's existing namespace and restores its
own saved values. Shared physical CPU storage still has one declared writer.
The switch does not average, broadcast or otherwise reconcile independent replicas.

For layouts with replicated parameters, pass `communicator=` to
`ParameterStore.from_plan` on every rank. The store reuses the layout's CPU
routes or prepares just the world Gloo metadata group when these checks are
the only reason for CPU communication. Plans built without a communicator
still support rank-local capture and `validate_state_dict(..., collective=False)`.
With replicated parameters, collective validation, `check_replicas()` and
restore require the communicator even with `off`, since versions and policy
still require agreement.

Resharded restore still requires exact **source** replica agreement, even with
`replica_validation="off"`: its planner may select backing, master and optimizer
task tensors from different source ranks. Skipping that source audit would need
an explicit, coherent source-replica selection policy, which is not implemented.

`store.check_replicas()` separately checks live values with exact comparison at
an explicit drained boundary. All ranks call it together; snapshot capture
failures are coordinated before value validation. This optional diagnostic makes
CPU snapshots and exchanges hashes, so it is not a lightweight per-step guard.
It leaves authoritative weights, optimizer state, counters and RNG unchanged,
and may refresh stale CPU compute-weight mirrors through the existing snapshot
path. Its behavior is independent of the checkpoint adapter's policy. Neither
API introduces periodic state synchronization or establishes that numerical
differences are harmless for long training runs.

`StatefulState` adapts an object with `state_dict` and `load_state_dict`; it
requires an explicit pure validator and supports caller-provided logical/layout
descriptions. The framework cannot infer compatibility for an arbitrary object.
Provider payloads contain ordinary dense strided CPU tensors, plain string-keyed dictionaries,
lists/tuples and finite scalar values. Providers must return independent CPU
snapshots; the manager avoids duplicating an already captured full-model snapshot.
Noncontiguous dense tensors are supported; sparse, quantized and nested tensors
are not accepted by this backend.

`RNGState` captures the default Torch CPU RNG, optional Python RNG, explicitly
selected CUDA default streams, and arbitrary named Torch generators. It does
not initialize or discover unselected CUDA devices. CUDA generator validation
requires those selected devices. Restore order is explicit: ordinary providers
default to `restore_priority=0`; RNG uses `100`. Custom providers that consume
randomness during restoration must run before RNG restoration. The registry
records these priorities so ranks agree on their order.

## Asynchronous persistence and staging

`save(...)` remains synchronous. `async_save(...)` accepts the same arguments and
returns a `CheckpointSave` after snapshot capture and validation. Its completion
includes DCP writes, checksum collection, manifest publication and the update of
`latest.json`; returning a handle does not mean the checkpoint is published.

Capture stays on the caller's thread: parameter/master/optimizer tensors become
independent CPU copies, and progress and RNG state describe that same completed
step. Existing CPU offload tensors are copied too because the next update can
mutate them. Provider descriptors and local/distributed validation finish before
training resumes. The DCP adapter receives these owned snapshots through its
staging interface without making a second full CPU copy. DCP's public
`async_save` performs the background persistence; TierWeave adds a small
publication worker for checksums and completion records. No new dependency is
required. See PyTorch's
[async checkpoint recipe](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html).

The first async call collectively creates a private, world-sized Gloo process
group. Background DCP and publication collectives use that group, so they cannot
interleave with training/control collectives on the same communicator. Separate
groups still share CPU, memory, network and storage bandwidth. Their creation is
an additional first-save setup cost.

Only one save can be in flight per manager. The next save or load waits for it
before allocating another snapshot. `wait()` returns the published path, or
`None` if there is no pending save, and surfaces background failures. If a wait
is interrupted, the manager keeps the operation pending so it can still be
joined. `close()` waits and then releases the publication worker and private
process group; call it, or use the context manager, before destroying any other
process groups. An active DCP save cannot be cancelled safely.

The handle provides `step`, `path`, `staging_seconds`, `staging_bytes`,
`backpressure_seconds`, `done()` and `result()`. Staging time includes snapshot
capture and validation; backpressure is time spent joining the preceding save.
These timings do not include every first-call setup cost. `done()` only reports
local completion. Do not use it to choose different distributed training branches
or surface an exception on only one rank. Observe completion at an agreed save,
load, wait or close boundary on every rank. Keeping a completed handle does not
retain its snapshot tensor payload.

`CheckpointManager(..., max_staging_bytes=N)` optionally bounds each rank's
snapshot tensor payload. Before copying, every provider must supply a pure
`estimate_snapshot_bytes()` upper bound, and all ranks agree that their local
estimate fits. `ParameterStoreState`, `MappingState` and `RNGState` implement it;
`StatefulState` accepts a `snapshot_bytes` callback. Custom providers without the
hook are rejected when a budget is configured; the default `None` preserves their
existing behavior. After capture, actual tensor bytes must fit both the estimate
and budget. The `contracts.state_tensor_bytes(tree)` helper measures a supported
live tensor tree without copying its tensors, including noncontiguous and device
tensors.

The budget counts each exported tensor's `numel() * element_size()`, including
repeated references exported into separate snapshot slots. It is not a limit on
process RSS or all staging allocations: Python/container metadata, provider-owned
temporary allocations, DCP buffers and allocator overhead are additional. A
provider that underestimates its snapshot is rejected after capture; its callback
must therefore be accurate for pre-copy admission to prevent excess allocation.

| Concern | Current behavior and cost |
| --- | --- |
| Training pause | CPU capture, any device-to-host copies and consistency checks remain synchronous. Disk I/O, checksum reads and publication can overlap later steps. |
| Throughput | Background work can contend with CPU offload or training for host memory, CPU cores, network and storage. A cadence faster than persistence adds wait time at the next save. Measure staging and backpressure separately on the target system. |
| Correctness | An independent snapshot fixes tensor, optimizer, progress and RNG state before training resumes; only a completed generation becomes latest. Restore validates isolated staging before applying live state. |
| Memory | One in-flight generation avoids an unbounded queue of full-model snapshots; the optional per-rank tensor budget rejects oversized captures before copying when estimates are valid. |
| Scale | DCP supplies distributed I/O and planning. TierWeave still stores rank-local namespaces and replicas independently, and checksums require reading written files. Large-cluster throughput, replica deduplication and elastic recovery are separate work. |
| Structure | Providers define state semantics; the manager owns capture/completion ordering; DCP owns I/O; filesystem helpers publish manifests. Async adds explicit completion and cleanup without changing the checkpoint format or model/optimizer state APIs. |

Moving device-to-host staging into the background is future work. It requires
source readiness/lifetime tracking and a fence before the next mutation, or
copy-on-write, plus a pinned-memory budget. Simply running `state_dict()` on a
worker thread would race training and would not preserve the saved step.

## Logical state versus physical layout

Each provider emits a versioned `StateDescriptor` with two independent records:

| Record | Contents |
| --- | --- |
| `logical` | Stable parameter identities, global shapes, dtypes, optimizer recipes and mathematical whole/head unit definitions; application schema and RNG slot identities |
| `layout` | Local shard coordinates, store-key mappings, ranks/owners, optimizer task hosts/copies, packs, arenas and selected device placement |

The store adapter reuses distributed optimizer shard declarations. Other global
parameter identities can be supplied explicitly as a mapping from store keys to
`core.ParameterShard`. Undeclared identities are marked local and rejected by
resharded restore. TP region coordinates
belong to the layout mapping, not the definition of a global logical tensor.

Snapshots store canonical parameter tensors, not opaque packed arenas. The
payload retains ParameterStore's existing v1-v3 state schemas, while the layout
record explains the physical keys/task IDs within those payloads. Global optimizer
unit descriptions remain independent of their current host or local batch size.
Changing whole-matrix Muon to headwise Muon changes logical mathematics.

Default loading requires both logical and physical descriptors to match, including
world size, task/ownership/pack layout and device placement as described by each
provider. Layout changes require the explicit mode below; neither mode changes
optimizer semantics automatically.

## Sliced optimizer recovery

The sliced partition for [AdamW](training_sharding.md#sliced-adamw)
and [Muon](training_sharding.md#sliced-muon) with replicated compute weights
uses store snapshot format 4. Each rank saves full compute weights and only its
valid master and moment or momentum intervals. The descriptor and snapshot both record
key order, group ranks, segment width and key-local bounds. Empty intervals
carry no optimizer tensors. Wire padding never enters the snapshot.

[FSDP](training_sharding.md#single-stage-fsdp) uses format 5. The FP32
master shard also supplies the committed weight. The snapshot carries
`backing=None`, valid local fields and their epochs. It excludes gradients
and padding. A replicated target assembles its compute weight directly
from the checked master intervals. A sharded target reads just its fields.
For inference, restore the training store and use [live handoff](../tierweave/orchestration/README.md).
The offline `open_weights` reader requires saved compute backings.

For Muon, a declared unit layout records its axis and block size. Changing
either, or switching to whole-matrix math, fails compatibility checks even
when momentum tensor shapes match. The owner of a temporary matrix can
change on restore. The saved momentum follows the original parameter
coordinates. For explicit heads keep the target sliced with the same
unit declaration.

Load into newly allocated storage before constructing the engine. Default
restore requires the original cuts. To change DP size or move between
whole and sliced storage, supply explicit global `ParameterShard` identities
on both sides and use `CheckpointManager.load(..., reshard=True)`. Keep the
model-parallel regions fixed for this conversion. A one-rank target uses
the default bucket partition. The planner checks interval coverage, replica
values and update counts before writing training state. Independent slices
of the same parameter can hold different values and must agree on their
optimizer step. That count can lag the published weight version.
When multiple [pipeline transfers](training_sharding.md#sliced-pipeline-execution)
share a rank, each saved segment records its logical stage, group, order
and width. The single-transfer format remains unchanged.

## Resharded restore

Create the target groups, allocation plan and store first, using the desired DP
size, optimizer owner scope and physical packing. Every parameter needs an
explicit global identity. Distributed optimizer bindings supply it automatically;
for other parameters, pass `parameter_shards` to `ParameterStoreState`. A complete
parameter can use `ParameterShard("model.layers.0.weight", global_shape)`; use
actual axis/ranges for a TP shard, never declare a slice as a complete tensor.

```python
restored = manager.load(
    checkpoint_path,
    states={
        "store": ParameterStoreState(target_store, parameter_shards=global_parameters),
        "progress": MappingState(progress),
        "rng": RNGState(cuda_devices=selected_cuda_devices),
    },
    expected_compatibility=compatibility,
    reshard=True,
    state_sources={"progress": 0, "rng": None},
)
# Build TrainingEngine afterward using target_store and its new plan.
```

The provider registry and compatibility contract must match the checkpoint.
Keep model/data/schedule identity in that contract; putting world size or owner
IDs in it deliberately prevents a changed-topology load.

| Change | First-stage restore rule |
| --- | --- |
| DP world size, parameter owner, ZeRO/HSDP scope or copy count | Reuse canonical parameter/master/optimizer state; validate saved copies before choosing one. |
| Buckets, packs, store keys and allocation placement within the same device type | Build a snapshot using target keys/signatures, then run normal store validation. Bucket members must still have compatible optimizer steps. |
| Whole/head Muon task IDs and hosts | Match logical optimizer units and their unit ranges, then move state to new hosts/copies. |
| Direct AdamW parameter partition changes | The backing, master and both elementwise moments follow declared global coordinates. All shards contributing to a target entry must agree on version and optimizer step. |
| Parameters managed by distributed optimizer tasks | Backing and master follow the new layout. Whole-matrix Muon and other tasks retain their logical unit, unit partitions and state shapes, so their fields can move intact to new hosts. |
| Other direct optimizer fields | The original parameter partition and math definition must match. |
| Dtype, optimizer configuration/recipe, whole-matrix versus headwise mathematics | Rejected; these require explicit semantic conversion. |

Resharding preserves `RuntimeOptimizerConfig` baseline settings and field-to-control
bindings for both ordinary parameters and distributed optimizer tasks, including
empty bindings. Changing a binding is a semantic change; subsequent step admission
resolves the saved declaration using the caller's current controls. See
[runtime hyperparameters](optimizers.md#runtime-hyperparameters) for schedule ownership.

Whole expert parameters can move by their global IDs; this does not infer EP
configuration or provide arbitrary TP/EP-degree conversion. Direct per-parameter
optimizer state and distributed optimizer-task state must retain their respective
representations. Unknown global identities, missing regions, conflicting
versions/steps and divergent source copies fail before any live state is applied.

`state_sources` controls **non-store** providers only. A saved rank selects that
provider's state; `None` keeps its caller-initialized state untouched. With a
changed world size every non-store provider requires an explicit entry. With
the same world size omitted entries default to the current rank. Rank mappings
may differ between target ranks, but whether a provider is restored or kept must
agree across the target world. Selected states must still match their logical
and physical descriptors. This does not remap CUDA RNG streams or sampler
cursors, or promise bitwise-identical continuation after data redistribution.
Construct and seed skipped states before loading.

The loader reads source structure/descriptor metadata, exchanges target
descriptors, and plans transfers by global identity plus tensor region. It audits
replicated source tensors in batches, exchanging only fingerprints, then reads
each rank's selected tensors into independent CPU staging. All local and
distributed validation finishes before applying any provider. Save format v2 is
unchanged; existing checkpoints with sufficient global declarations work.

`max_staging_bytes` also bounds selected restore tensor payloads and replica-audit
batches in this mode. Metadata, Python allocations, live target storage and DCP
reader scratch are outside that bound. The filesystem reader may decode an entire
saved tensor chunk even for a region read. Source metadata is currently indexed
on each target rank; very large-world metadata scaling and CUDA/NCCL execution
have not been established by the CPU tests.
File-integrity validation still reads all published checkpoint files across the
target world before selective tensor loading; selection limits tensor staging,
not total checksum I/O.

## DCP representation

Each rank contributes its independent state beneath a rank-specific namespace
inside a common DCP root. This prevents DCP from treating different ordinary
rank-local tensors, sampler cursors or RNG states as duplicate replicas. A small
JSON structure record preserves dictionaries, lists, tuples, scalar values and
empty containers. All tensor values, including tensors nested inside tuples,
are separate native DCP tensors; the snapshot is not serialized into one opaque
tensor-bearing Python blob.

The logical/layout provider descriptors remain distinct from this storage
representation. The reshard reader indexes existing rank namespaces without
rewriting the save format. TierWeave resolves logical IDs and regions; DCP reads
selected tensors or rectangular regions through its load planner. Region reads
fill disjoint slices of the independent CPU target buffers in the same DCP load.
Direct AdamW can use different source and target axes, uneven partitions and
multiple ordered ranges per local shard.

## Publication and restoration

Each step directory contains `data/`, managed by DCP, and `manifest.json`.
DCP writes its `.metadata` and tensor data files under `data/`. The TierWeave
manifest records those files' sizes and SHA-256 checksums, a common provider
registry, the compatibility contract and informational metadata. `latest.json`
points only to a complete published checkpoint. The envelope is named
`tierweave.training.checkpoint`, version 2, with backend
`torch.distributed.checkpoint`, separately from nested store snapshot versions.

Saving proceeds through independent CPU capture/local validation, distributed
state validation, DCP save, then manifest and latest publication. Async saving
moves only the DCP persistence and publication stages to the background. DCP handles
its own data writes; TierWeave atomically replaces its small publication files
after flushing them, with directory fsync.
Already published steps cannot be overwritten. Incomplete steps may be retried
by the same job. During snapshot admission rank zero checks the shared output
path before any DCP write. The step and `data/` must be ordinary directories
when present. Any manifest entry, including a dangling link, blocks a save.
Retries require regular files under `data/` with no symbolic or hard links.
This check assumes exclusive job ownership throughout the save. It adds no
collective and only inspects file metadata on retries.

If manifest publication succeeds but latest replacement fails,
the previous latest remains valid and the new complete step can be loaded
explicitly. If the replacement succeeds but its directory fsync fails, save
reports an error: the visible latest references the complete new step, but its
durability after a storage failure is unconfirmed.

Loading checks the manifest and file integrity before parsing DCP metadata.
The backend allocates isolated CPU staging from the saved tensor shapes and
dtypes, then lets DCP load into that staging. It does not load into live store
tensors or use the current provider values as a schema template, which could
hide extra fields or incompatible saved shapes. The manager then checks provider
schema, logical meaning, physical layout and every provider's local semantics.
All ranks agree on success before optional distributed state checks, including
HSDP copies and optimizer-task epochs. Only after these checks pass are live
providers restored. Agreement exchanges manifest hashes, not a complete manifest
from every rank.

Checkpoints must come from trusted jobs: DCP metadata uses Python serialization.
File checksums detect corruption; they do not establish a checkpoint's authenticity.

Validation failures leave all live providers unchanged. Application validators
must be nonmutating and must not issue collectives. Optional
`validate_distributed_state_dict` hooks run in the agreed provider order after
local validation. Failures during actual application, such as a device copy
failure or a faulty user callback, abort recovery; there is no rollback of
already applied providers. Discard that runtime and restore a fresh one.

One healthy training job owns the output directory. DCP coordinates its I/O
failures; TierWeave normalizes those failures and coordinates its semantic checks
across live workers. If DCP has started but the publication worker cannot accept
the job, that invocation joins DCP and publishes synchronously before returning;
it does not cancel the running collective or lose the save request. Resource or
thread creation failure before submission can still leave other ranks starting
collectives and requires stopping the job. This is outside the coordinated
read/write failure guarantee. Process death/hangs require external timeout and
restart handling. Storage-side replica deduplication, cross-job writer fencing,
multilevel storage, object-store publication and mid-step recovery are not
implemented.

## Applications and verification

The application selects its resume contract rather than comparing every CLI
option. Model mathematics, data identity and scheduler configuration may be
required to match; logging cadence and output path need not be. A deterministic
schedule can store its recipe and derive the next controls from the restored
step; stateful schedulers register their own provider.

nanoGPT registers `store`, `progress` and `rng`, validates step/token accounting,
and constructs its engine after restoration. Its training/evaluation generators
are names in the common RNG provider. End-to-end tests compare uninterrupted
and resumed dropout training with AdamW and headwise Muon schedules, saving every
step and switching between synchronous and asynchronous persistence. Framework
tests independently exercise publication failures, validation before mutation,
logical/layout separation, ordinary DP and distributed optimizer state.
See [validation boundaries](validation.md) for actual environments and results.

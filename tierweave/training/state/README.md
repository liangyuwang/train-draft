# Parameter state

This package owns training state over the runtime weight store. Start with
[store.py](store.py) for allocation and [layout.py](layout.py) for metadata.

| File | Responsibility |
| --- | --- |
| [ownership.py](ownership.py) | Parameter identities, replica groups and optimizer subgroup owners |
| [layout.py](layout.py) | Buckets, optimizer copies, persistent regions and CPU routes |
| [buffers.py](buffers.py) | Pure staging-slot sizing shared by execution and previews |
| [records.py](records.py) | Parameter specifications/entries and transfer/update records |
| [store.py](store.py) | `ParameterStore` construction, allocation, registration and weight leases |
| [gradients.py](gradients.py) | Accumulation epochs and device/CPU gradient transfers |
| [benchmark.json](benchmark.json) | Declare comparisons of FP32 and BF16 gradient storage on identical inputs |
| [optimizer_updates.py](optimizer_updates.py) | Optimizer staging, candidate computation and accepted commits |
| [optimizer_buckets.py](optimizer_buckets.py) | Owner-local eager CPU optimizer work buckets and device-gradient AdamW views |
| [optimizer_compilation.py](optimizer_compilation.py) | Replica source selection and the coordinated `prepare_optimizer_artifacts()` state operation |
| [optimizer_tasks.py](optimizer_tasks.py) | Complete matrix-batch state, tentative results and canonical TP master updates |
| [publication.py](publication.py) | Weight publication, version transitions and retirement |
| [snapshots.py](snapshots.py) | Drained snapshots, public nonmutating validation, same-layout restore and fingerprints |

The private gradient/update/publication/snapshot method groups operate on one
store, entry mapping and lock. Preserve the version and lease checks when
changing a lifecycle operation. Optimizer formulas live in `optimizers`; task
ordering lives in `compilation`; runtime owns physical memory and transfers.

Pass each original gradient or optimizer transfer back to the issuing
`ParameterStore` at the matching stage. A candidate belongs to its parameter
or complete bucket layout, including the selected regions when multiple
optimizer branches share a bucket ID. Copies cannot commit or retire it.

## Compare gradient storage

Run the [gradient accumulation workload](../../../benchmarks/workloads/gradient_accumulation.py)
directly from the repository root.

```python
from benchmarks.workloads.gradient_accumulation import gradient_accumulation_case
from tierweave.benchmarking import run_benchmark

case = gradient_accumulation_case(elements=4096, contributions=8, seed=2026)
report = run_benchmark(case, ["bfloat16"], warmup=2, repeats=5)
```

Each trial resets one device-resident accumulator with `begin_step(0)`.
The CPU backend also uses this local path. Timing covers ordered
`ParameterStore.accumulate` calls through completion. The case excludes
input transfer, reset, DP reduction and optimizer work. It records actual
gradient tensor bytes in `metadata.gradient_bytes`. Total peak memory stays
unknown. The [precision registry](../policy/precision.py) supplies
`conditions.configuration` with the changed option, effects and warnings.

For N contributions the fixture draws independent FP32 values uniformly
between -1/N and 1/N. After each timed sample the workload checks the
accumulator's identity, dtype, device and mutation count. Each final
gradient must match an independent CPU calculation exactly in its storage
dtype, including rounding after every addition. A separate
`drift_vs_float32` check compares the results in FP32.
The default absolute tolerance of 0.01 is 1% of the fixture's unit bound
on the exact sum, with zero relative tolerance. Adjust these limits to
the desired drift budget. They never relax the storage checks or establish
training convergence. See the [command examples](../../benchmarking/README.md#run-a-comparison).

## Optimizer preparation

`ParameterStore(..., optimizer_compile_options=None)` and `from_plan` keep eager
optimizer math by default. An explicit mapping opts into grouped phase compilation
within an already-ready bucket segment or complete optimizer task. State owns
the prepared-call cache (one entry per declared execution boundary/mode), keyed by
algorithm implementation, phase plan and static configuration. Changed structure
replaces the prepared call; close clears it. Calls receive current gradients,
state, scalar controls and update counts, and write only tentative outputs.
The fixed store layout bounds its size; changing a specialization replaces that
entry instead of accumulating versions. The cache retains metadata and callables,
never invocation tensors or leases.
Offload, acceptance, reader/version checks and commits remain unchanged. See the
[optimizer compilation contract](../../../docs/optimizers.md#optional-optimizer-computation-compilation).
Planned DDP/HSDP duplicate-state boundaries select fixed native compilation
choices and compare options, environment and tensor geometry during setup.
The first nonduplicated optimizer subgroup supplies each bucket's compiler;
managed tasks use the first declared copy of each `replica_key`. Before graph
execution, the engine calls `store.prepare_optimizer_artifacts(step_context)`
to coordinate source compilation, byte distribution and loading. The store
selects the fixed-choice profile; native compilation and serialization live in
[runtime/backends/compilation.py](../../runtime/backends/compilation.py).
Every corresponding owner, including the source, validates the same
artifact on independent scratch. Scratch follows the runtime allocation recipes,
is bounded to one bucket/task and is released after validation. Artifact bytes
are not retained after installation.

The prepared-call cache remains bounded by local boundaries/modes. Changing a
bound static math control prepares a replacement at the next coordinated step
boundary; floating controls and update counts remain runtime inputs. Ordinary
steps reuse installed calls without artifact communication. Native guard misses
or changed math implementations fail instead of compiling inside optimizer tasks.
Nonreplicated calculations retain ordinary local compilation. Native function
serialization and rank-independent device support are required; there is no
cache-dump or independent-compilation fallback for replicas.

Explicit `check_replicas()` audits committed values independently of checkpoint
policy. See [replicated optimizer calculations](../../../docs/optimizers.md#replicated-optimizer-calculations).

`BucketLayout.device_publication` selects resident device-master publication for
device-gradient buckets, independently of optimizer-state placement. Both update
paths feed the fixed resident arena without a per-step CPU weight mirror. CPU
masters, streamed weights and shared CPU-gradient publication retain their host
routes. Snapshots explicitly materialize stale resident CPU mirrors through the
weight store after validating a drained committed state. See
[component placement](../../../docs/cpu_offload.md).

State does not depend on the engine or a checkpoint persistence subsystem.
`optimizer_matrix_batch_bytes` reserves no persistent storage. A positive
value permits bounded eager and compiled matrix calculations inside one ready bucket or
among complete gradients hosted on this rank in one TP optimizer microgroup.
Ordinary buckets use their existing candidate buffers. Managed TP tasks
retain their individual directions and next-state tensors. Offload copies,
authoritative commits and publication keep their original owners and
completion boundaries. If candidate math or a result copy fails, the store
retires the affected calculation's temporary slots after confirmed completion
on its compute stream. An unconfirmed drain retains the leases and surfaces
the original error. See [matrix batching](../../../docs/optimizers.md#muon-matrix-batching).

`state_dict()` and `load_state_dict()` require drained execution and matching
ownership topology. Public `ParameterStore` and `ParameterSpec` imports remain
available from both `tierweave.training` and `tierweave.training.state`.
`validate_state_dict(..., collective=False)` checks locally without writes or
communication; an external coordinator can call with `collective=True` after
all ranks pass local validation. Validation and same-layout loading accept
`replica_validation="exact"` (default) or `"off"`; the latter omits only replicated
tensor-value comparisons, retaining version/step/task-epoch and schema checks.
All participating ranks agree on the policy before checking replica values.
Validation, restore and the explicit replica audit share `_validated_snapshot()`;
only restore applies the validated state.
`check_replicas()` is an independent explicit diagnostic: at a drained boundary,
all ranks capture CPU snapshots and perform exact comparisons without changing
authoritative numerical state. It may materialize stale CPU weight mirrors;
it is not part of ordinary step execution. Durable publication and application/RNG state
coordination live in [checkpointing](../checkpointing/README.md).

Distributed optimizer plans keep complete state in `optimizer_unit_states`,
separate from local master shards. Their v3 snapshots include task topology,
full states and update counters; restore does not infer a different TP layout.
Independent-unit state uses the declared mathematical batch shape, while directions
return to canonical storage coordinates. HSDP fingerprints compare corresponding
canonical unit regions through `replica_key`, not different TP head batches.

An explicit no-update phase preserves parameter/master values, optimizer state
and optimizer update counts, but still publishes the next storage epoch. This
keeps readers and shared CPU gradient initialization aligned with successful
training steps. The compiler owns the update policy; publication owns the
unchanged-value transition. See [step-dependent behavior](../../../docs/step_behavior.md).

## Persistent storage and invalidation

Replace a tensor through its `ParameterEntry` only at a drained boundary.
Keep its shape, dtype, device and contiguous layout. Do not resize a tensor
or change its storage in place. The store checks the following constraints
before a training step, snapshot or restore.

- For individually registered parameters, compatible replacements of
  `gradient`, `backing` and `gpu_weight` update the flat bucket views together.
  New regions must be writable, independent of other persistent state and
  free of autograd history. Readers and pending publication block rebinding.
- For `from_plan`, each replacement must still view the same arena at the
  declared offset, including when a bucket contains just one parameter.
  Create a new store to change the physical layout.
- Use the original [store handles and publication payloads](../../runtime/README.md#ownership-and-lifetime).
  A staged CPU publication rechecks its pending version and active readers
  under the store lock before writing the resident bucket.
- Multiple optimizer owners retain the [agreed base recipe](../../../docs/step_behavior.md#distributed-agreement).
  The [checkpoint replica policy](../../../docs/checkpointing.md#replica-value-validation)
  controls cross-rank tensor comparisons independently of these local checks.

Repeated execution reuses store-owned bindings for fixed gradient destinations
and optimizer packet schemas. `ParameterEntry.structure_generation` includes
weight replacements through the shared runtime entry. When either the
parameter or weight registry changes, the store verifies that both still
refer to the same weight entries. It rechecks bucket regions on structural
changes and keeps one current view per bucket and storage kind. Owned
state-mapping revisions invalidate packet bindings.
Versions, pending publication and active readers remain live checks. Unknown
external mappings use conservative validation.

Pure pack indexes live in `core.parameter_layout`; typed allocation recipes,
lease alias indexes and persistent-slot view reuse live in `runtime`. A
`VersionedDict` revision alone never certifies tensor storage: packed-view
certificates require the live runtime owner of that exact mapping. State
selects those mechanisms and owns placement, shared-arena epochs and optimizer
packet coverage. Cache no autograd leaves or temporary-slot tensor views.
An optimizer schema may omit packet zeroing only when every element is proven
to be overwritten; heterogeneous holes remain initialized.

Bindings are bounded by the owning store and cleared on close. Recipe caches
hold at most 256 schemas; runtime persistent-slot view caches hold at most 32
view sets per slot, and temporary slots retain none after retirement. A recipe
key covers the bucket identity, entry structure generation and optimizer state
mapping identity/revision; gradient recipes additionally cover invocation keys
and slot configuration. Versions and shared-arena epochs are never cache keys
that authorize a write: they must still be checked at the lifecycle boundary.
Follow the [hot-path development rules](../../../docs/development/README.md)
when adding a binding, including invalidation, retirement and operation-count
regression tests.

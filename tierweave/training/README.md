# Training source map

Start with the package responsible for the change. Shared public entries are
exported by [__init__.py](__init__.py); specialized entries live in the package
listed below. Internal code imports the owning leaf module.
For repeated execution, follow the [hot-path development contract](../../docs/development/README.md):
cache preparation at the owning layer and keep live checks with their lifecycle owner.

For usage, start with [integrated training](../../docs/integrated_training.md).
Configuration and inert plan
inspection are described in [public interfaces](../../docs/public_interfaces.md).
The [documentation index](../../docs/README.md) locates precision, offload,
parallelism and other feature contracts.

| Work | Read first | Main entry |
| --- | --- | --- |
| Run steps, register phases, reuse or certify plans | [engine](engine/README.md) | `TrainingEngine` |
| Compare placement, scheduling windows and gradient storage on complete Linear or GPT updates | [training step comparison](engine/README.md#compare-completed-training-steps) | `TrainingEngine.train_step` |
| Expose a completed step's compute weights for online handoff | [weight source](engine/weight_source.py) | `weight_source(engine, parameter_shards=...)` |
| Save and restore complete named training states | [checkpointing](checkpointing/README.md) | `CheckpointManager`, `ParameterStoreState`, `RNGState` |
| Allocate or mutate parameters, gradients and optimizer state | [state](state/README.md) | `ParameterStore`, `BucketLayoutPlan` |
| Compare FP32 and BF16 persistent gradient accumulation | [gradient storage comparison](state/README.md#compare-gradient-storage) | `ParameterStore.accumulate` |
| Choose placement, optimizer owners or buckets | [planning](planning/README.md) | `partition_pipeline`, `plan_bucket_layout` |
| Compare forward gather windows and full-view budgets | [sharded windows](../../docs/training_sharding.md#unequal-blocks-and-scheduling-costs) | `ShardedWeightPlanner` |
| Turn a selected training plan into one task graph | [compilation](compilation/README.md) | `compile_training_step` |
| Change ordinary/VPP scheduling or boundary transfers | [pipeline](pipeline/README.md) | `PipelineGraphBuilder` |
| Declare or resolve precision, offload and engine options | [policy](policy/README.md) | `EngineConfig`, `OffloadPolicy`, `apply_block_config` |
| Select optimizer recipes before placement | [logical parameter rules](policy/README.md#resolve-optimizer-names) | `LogicalParameter`, `OptimizerChoice`, `resolve_optimizer_policy` |
| Change algorithm behavior on selected steps | [step behavior](../../docs/step_behavior.md) | `StepBehavior`, `StepField`, `register_phase`, `controls` |
| Schedule optimizer hyperparameters without replanning tasks | [runtime hyperparameters](../../docs/optimizers.md#runtime-hyperparameters) | `RuntimeOptimizerConfig`, `controls` |
| Inspect a configuration without executing tensors | [inspection](inspection/README.md) | `compile_training_preview` |
| Trace fields through buckets and arenas | [field coordinates](../../docs/bucket_layout.md#inspect-field-coordinates) | `TrainingFieldMap` |
| Add optimizer state or numerical update rules | [optimizers](optimizers/README.md) | `Optimizer`, `register_optimizer` |
| Plan whole or independent matrix updates across TP | [optimizer units](../../docs/optimizers.md#independent-matrix-units-and-per-head-muon) | `OptimizerUnitLayout`, `collect_optimizer_parameter_shards`, `plan_bucket_layout` |
| Bind a model or external kernel to training contracts | [adapters](adapters/README.md) | `Invocation`, `FunctionalBlock` |
| Declare every component's parameter layout and arrange packed weights/gradients | [physical parameter layouts](../../docs/parameter_layouts.md) | `ParameterLayoutContract`, `ParameterPack`, `collect_parameter_layouts` |

Planning chooses layouts; compilation expands them into tasks; the engine owns
execution lifecycle and distributed agreement. Inspection calls the same
compiler with inert metadata. Generic graph certification stays in
`tierweave.compiler`, and storage/stream/communication mechanisms stay in
`tierweave.runtime`.

Device-specific pin/copy/event and random-stream mechanics are prepared by the
[runtime device boundary](../runtime/README.md#prepared-device-operations).
Training binds these operations while retaining recompute decisions, checkpoint
schemas, gradient/version ownership and optimizer mathematics. Metadata-only
compilation continues to work without importing PyTorch.

Contracts live with their owning feature. [contracts.py](contracts.py) only
preserves the aggregate configuration/step-record imports; new internal code
uses their canonical modules. Subpackage initializers are API facades, not
places to put cross-feature implementation.

Run `python3 scripts/check_structure.py` from the repository root to enforce
the [feature dependency table](../../docs/package_structure.md#training-feature-boundaries).
Internal feature code cannot import this package's aggregate public API or
`training.contracts` to bypass those boundaries.

The private engine/store method groups organize source files but still share
one `self`; they do not provide independent state encapsulation. If one group
needs a separate lifecycle, reuse or independent testing, first define its
required inputs, owned state and collaborator protocol. Extract that interface
without passing the whole engine/store into a new helper. Until then, preserve
the single state owner and existing lock/version rules.

The tensor snapshot boundary remains [state/snapshots.py](state/snapshots.py):
drained state export, nonmutating validation and same-layout restore.
[checkpointing](checkpointing/README.md) uses PyTorch Distributed Checkpoint for
synchronous or asynchronous persistence and coordinates restoration of
store/application/RNG states. Staging captures an independent CPU snapshot before
training resumes; background I/O uses an isolated Gloo group and one in-flight
request. TierWeave retains logical/layout contracts and validation before live
writes. Explicit resharded restore supports DP/world-size and ownership changes
and repartition direct AdamW parameters and elementwise moments by global
coordinates. Distributed optimizer tasks preserve their own mathematical-unit
partitions as the parameter shards move.
See the [checkpointing source map](checkpointing/README.md).

See [package dependency rules](../../docs/package_structure.md) and
[runtime architecture](../../docs/architecture.md) for the broader contracts.

# Training source map

Start with the package responsible for the change. Shared public entries are
exported by [__init__.py](__init__.py); specialized entries live in the package
listed below. Internal code imports the owning leaf module.

| Work | Read first | Main entry |
| --- | --- | --- |
| Run steps, register phases, reuse or certify plans | [engine](engine/README.md) | `TrainingEngine` |
| Allocate or mutate parameters, gradients and optimizer state | [state](state/README.md) | `ParameterStore`, `BucketLayoutPlan` |
| Choose placement, optimizer owners or buckets | [planning](planning/README.md) | `partition_pipeline`, `plan_bucket_layout` |
| Turn a selected training plan into one task graph | [compilation](compilation/README.md) | `compile_training_step` |
| Change ordinary/VPP scheduling or boundary transfers | [pipeline](pipeline/README.md) | `PipelineGraphBuilder` |
| Declare or resolve precision, offload and engine options | [policy](policy/README.md) | `EngineConfig`, `OffloadPolicy`, `apply_block_config` |
| Inspect a configuration without executing tensors | [inspection](inspection/README.md) | `compile_training_preview` |
| Add optimizer state or numerical update rules | [optimizers](optimizers/README.md) | `Optimizer`, `register_optimizer` |
| Bind a model or external kernel to training contracts | [adapters](adapters/README.md) | `Invocation`, `FunctionalBlock` |

Planning chooses layouts; compilation expands them into tasks; the engine owns
execution lifecycle and distributed agreement. Inspection calls the same
compiler with inert metadata. Generic graph certification stays in
`tierweave.compiler`, and storage/stream/communication mechanisms stay in
`tierweave.runtime`.

Contracts live with their owning feature. [contracts.py](contracts.py) only
preserves the aggregate configuration/step-record imports; new internal code
uses their canonical modules. Subpackage initializers are API facades, not
places to put cross-feature implementation.

The current checkpoint boundary is [state/snapshots.py](state/snapshots.py):
drained state export and same-layout restore. Durable checkpointing, resharding
and full training resume have not been added by this structural refactor.

See [package dependency rules](../../docs/package_structure.md) and
[runtime architecture](../../docs/architecture.md) for the broader contracts.

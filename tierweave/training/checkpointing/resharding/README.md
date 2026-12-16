# Checkpoint resharding

This package maps saved global parameter and optimizer identities to an already
constructed target store. Start with the file matching the question below;
loading and source validation do not require reading the complete checkpoint
manager. Public usage and supported layout changes are documented in the
[checkpointing guide](../../../../docs/checkpointing.md#resharded-restore).

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Logical tensor coordinates, replica-check records and target snapshot plans; materializes an independent state tree from validated staging tensors |
| [metadata.py](metadata.py) | Indexes store descriptors, checks global coverage and groups saved backing references by logical weight and region. Both `open_weights` and resume use these groups. Also validates saved optimizer declarations and signatures. |
| [planner.py](planner.py) | Matches source and target training semantics, collects replica checks for master weights and optimizer state, and builds the target snapshot template. |
| [transfers.py](transfers.py) | Builds the source layout from saved reference groups and binds the resume plan to DCP reads and target-local offsets. |
| [restore.py](restore.py) | Coordinates admission, application-state source policies, replica audits, tensor staging and provider validation across target ranks |

Import internal types and functions directly from their owning modules.

`CheckpointManager.load(..., reshard=True)` enters `restore.py`. The restore
coordinator reads source metadata and asks `planner.py` for each store's plan.
Planning uses the contracts and metadata helpers without reading tensor payloads,
running collectives or writing live target state. The coordinator then audits
replicas, reads selected tensors, materializes the planned state and validates
each provider. The manager performs distributed state validation before applying
any provider.

Source-replica audits remain exact even when a target `ParameterStoreState` uses
`replica_validation="off"` for ordinary save/same-layout restore. Independently
selected source backing, master and optimizer-task tensors are safe to combine
only after this audit. Selecting a coherent source replica when saved copies
differ requires an explicit future planning policy.

The dependency direction is manager → restore → planner → metadata/contracts.
[ParameterStoreState](../store.py) describes state semantics;
[tensor_references.py](../tensor_references.py) describes saved storage locations
and rectangular reads; [dcp_backend.py](../dcp_backend.py) executes I/O. The last
two stay in the parent package because storage references and DCP requests are
shared I/O concepts. The planner does not own DCP storage layout or group lifetime.

For [sliced AdamW](../../../../docs/checkpointing.md#sliced-optimizer-recovery),
`metadata.py` reconstructs legal intervals from the ordered keys, the
planner matches counts at parameter granularity, and `transfers.py` binds
each optimizer field independently of the full compute-weight rectangles.

The restore supports DP/world-size changes, optimizer owner/copy changes,
task relocation and store-key/packing changes. Direct AdamW parameters have an
explicit rule covering their backing, FP32 master, first moment and second
moment. Each follows the parameter's declared global coordinates. All source
shards contributing to one target entry must agree on optimizer step and version.
The shared planner handles differing cut axes, uneven shards and concatenated
ranges. DCP writes the rectangles directly into independent CPU target buffers.

Other direct fields preserve their original parameter partitions. Distributed
optimizer tasks can retain whole-unit state while backing and master tensors
change partition. Task unit definitions, unit ranges and per-field state shapes
must match, including for factored and scalar fields. Whole expert tensors may move by global identity. Whole-matrix and
headwise Muon have different update rules and require distinct declarations.

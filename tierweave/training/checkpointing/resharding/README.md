# Checkpoint resharding

This package maps saved global parameter and optimizer identities to an already
constructed target store. Start with the file matching the question below;
loading and source validation do not require reading the complete checkpoint
manager. Public usage and supported layout changes are documented in the
[checkpointing guide](../../../../docs/checkpointing.md#resharded-restore).

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Logical tensor coordinates, replica-check records and target snapshot plans; materializes an independent state tree from validated staging tensors |
| [metadata.py](metadata.py) | Indexes descriptor identities and regions, validates partition coverage, reconstructs saved optimizer configurations/plans (including runtime bindings) and checks source snapshot signatures |
| [planner.py](planner.py) | Matches source and target semantics, selects authoritative tensor references, emits replica checks and builds the target snapshot template |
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

The current policy supports DP/world-size changes, optimizer owner/copy changes,
task relocation and store-key/packing changes. Global identities, parameter
partitions, optimizer-unit partitions, dtype and optimizer mathematics must stay
compatible. Whole expert tensors can move by global identity, but arbitrary
TP/EP-degree conversion is not implemented. Whole-matrix and headwise Muon are
different mathematical definitions and cannot be silently converted.

Future partition conversion belongs in the region contracts, metadata checks
and planning policy. It can reuse the existing rectangular I/O requests and the
coordinator's validation-before-apply boundary. This directory reorganization
does not add conversion behavior or change the checkpoint format.

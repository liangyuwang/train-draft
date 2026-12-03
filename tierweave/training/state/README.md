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
| [optimizer_updates.py](optimizer_updates.py) | Optimizer staging, candidate computation and accepted commits |
| [publication.py](publication.py) | Weight publication, version transitions and retirement |
| [snapshots.py](snapshots.py) | Existing drained snapshots, restore validation and fingerprints |

The private gradient/update/publication/snapshot method groups operate on one
store, entry mapping and lock. Preserve the version and lease checks when
changing a lifecycle operation. Optimizer formulas live in `optimizers`; task
ordering lives in `compilation`; runtime owns physical memory and transfers.

State does not depend on the engine or a checkpoint persistence subsystem.
`state_dict()` and `load_state_dict()` require drained execution and matching
ownership topology. Public `ParameterStore` and `ParameterSpec` imports remain
available from both `tierweave.training` and `tierweave.training.state`.

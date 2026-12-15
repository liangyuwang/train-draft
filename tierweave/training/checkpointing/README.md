# Training checkpoints

This package adapts named training states to PyTorch Distributed Checkpoint
(DCP). DCP owns distributed tensor I/O and its storage format; TierWeave owns
state semantics, coordinated validation and complete-checkpoint publication.
The implementation captures independent CPU snapshots at drained step boundaries,
then persists them synchronously or through DCP's asynchronous save API. It uses a
shared filesystem. Default restoration requires the same physical layout;
explicit resharded restoration can change DP size and storage/optimizer ownership
and repartition direct AdamW parameters and their elementwise moments.
It uses the existing PyTorch 2.5+
dependency without vendoring another library.

| File or directory | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | Logical/layout descriptors, provider protocol, metadata and state-tree validation |
| [manager.py](manager.py) | Provider admission, tensor staging budget, distributed validation, async lifecycle, publication ordering and `read_latest_step` |
| [lifecycle.py](lifecycle.py) | CheckpointSave completion handle and staging/backpressure measurements |
| [dcp_backend.py](dcp_backend.py) | Public sync/async DCP API adapter, rank-local namespaces, owned-snapshot staging and isolated restore staging |
| [filesystem.py](filesystem.py) | Save directory validation, manifest/latest publication and DCP file integrity records |
| [weights.py](weights.py) | `CheckpointManager.open_weights` projects a committed compute-weight layout and reads rank-local rectangles |
| [store.py](store.py) | ParameterStore adapter and logical parameter/optimizer identity mapped to current placement |
| [resharding/](resharding/README.md) | Region/plan contracts, source metadata validation, target planning and coordinated resharded restoration |
| [tensor_references.py](tensor_references.py) | Immutable saved tensor references and rectangular read requests |
| [states.py](states.py) | MappingState, explicit StatefulState adapters and selected RNG streams |

Start with [the checkpointing guide](../../../docs/checkpointing.md) for usage,
format guarantees and limitations. For layout-change work, use the
[resharding source map](resharding/README.md) to locate planning and execution
separately. Shared tensor references and DCP I/O remain at this package level.

**CUDA migration dependency:** checkpointing retains CUDA-specific RNG selection
and schema fields in [states.py](states.py), native RNG format handling in the
[runtime helpers](../../runtime/backends/rng.py), and device-type/application-layout
matching through [store.py](store.py) and [manager.py](manager.py). CPU-only
checkpoints and CPU/Gloo persistence remain supported; this label identifies a
saved-state/API boundary to migrate, not a CUDA-only DCP implementation. See the
[checkpoint migration notes](../../../docs/checkpointing.md#cuda-migration-boundary)
and [CUDA dependency map](../../../docs/cuda_dependencies.md).

`ParameterStore` retains ownership of tensors, versions and layout validation.
Checkpointing calls its public snapshot/validation/restore APIs; state does not
import this package. Applications own data cursors, scheduler policies, model
compatibility and save cadence. Rebuild the engine after restoring its store.

`ParameterStoreState(..., replica_validation="exact")` selects replicated tensor
comparison for save and same-layout restore. Explicit `"off"` preserves per-rank
snapshot values while keeping layout, schema, ownership, step/version and file
integrity checks. Ranks must select the same policy; no state synchronization is
performed. Resharded restore retains its exact source-replica audit independently.
See [replica validation](../../../docs/checkpointing.md#replica-value-validation)
for the diagnostic API and restoration limits.

Logical descriptions name parameters and optimizer units. Physical descriptions
map those identities to shard regions, store keys, owners, task hosts, device
types, packs and buffers. Undeclared parameter identity is explicitly local.
The DCP adapter keeps each rank's state in a separate namespace, with tensor
values stored as native DCP tensors. Container structure is separate, preserving
tuples, lists and empty mappings without hiding tensor values in a single blob.
Resharding indexes those namespaces without reading full rank payloads, matches
global parameter/unit identities, validates saved replicas, and loads selected
rectangles into independent target staging. Direct AdamW backing, master and
first/second moments follow the target parameter regions. A distributed optimizer task can keep its complete state when
its parameter shards change axis or degree. The unit geometry and field shapes
must match on both sides.

Loading uses independent CPU staging allocated from saved DCP metadata. Only
after local and distributed semantic checks pass does the store apply state.
DCP never receives live training tensors as restore destinations.

`read_latest_step(directory)` in [manager.py](manager.py) validates the local
`latest.json` pointer and returns its step without a collective or payload read.
Applications can compare this step and the run directory with a restored
`CheckpointInfo` before writing to an existing run. The pointer alone cannot
establish checkpoint integrity. Use `CheckpointManager.load` for a validated
restore.

All ranks must invoke the same provider registry and operation in the same order
through a world-sized Gloo control group. `async_save` keeps snapshot capture and
validation on the training thread, then uses a private Gloo group for background
persistence, checksums and publication. One save may be in flight; the next
save/load waits before allocating another snapshot. `wait()` observes completion
and errors. `close()` or context exit joins the save and releases async resources
before the application destroys its process groups.

An optional `max_staging_bytes` budget checks provider estimates before copying
and checks the actual tensor payload afterward. It limits per-rank exported
tensor bytes, not total RSS, Python metadata or DCP/provider temporary buffers.
`StatefulState` needs a `snapshot_bytes` callback to participate in budgeted saves.
CPU snapshot copies and device-to-host staging still pause training; asynchronous
persistence can overlap later steps but shares bandwidth with training.

Node-failure restart, object-storage publication and mid-step snapshots are not
provided. See the
[validation record](../../../docs/validation.md) for measured coverage.

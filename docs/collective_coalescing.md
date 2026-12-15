# Planned collective coalescing

TierWeave can plan batches of compatible DP collectives before executing a
training step. A batch preserves each bucket's storage and collective arguments;
it submits several operations through one backend coalescing context and tracks
their joint completion. It does not concatenate tensors, change optimizer
ownership, or replace the parameter bucket layout.

The feature is opt-in. Start with `safe` when preserving current consumer
dependencies matters:

```python
from tierweave.training import EngineConfig

config = EngineConfig(
    coalescing_mode="safe",
    coalescing_max_ops=8,
    coalescing_max_bytes=1_048_576,
)
```

Pass this configuration to `TrainingEngine(..., config=config)` alongside the
existing store, invocations, executor and communicator. Every rank must use
compatible settings. The byte limit is the sum of collective tensor payload
sizes in one batch, not an estimate of network traffic or temporary storage.
There is no automatic tuning, timing-based collection window, or dependency
installation.

After `train_step()`, `engine.coalescing_policy` reports `requested`, `selected`,
`candidates`, `batches` and `reasons` for the last selected phase. Reading this
property does not probe the device. Before selection an enabled mode is
`unresolved`; unsupported environments select `off` with reasons. A selected
`safe` or `ready` mode can still have zero batches when the graph has no agreed
eligible candidates.

`compile_step()` exposes local `coalescing_candidates` before runtime agreement.
Training previews report these candidates by rank and keep the selected mode
`unresolved`; their ordinary communication graph is not evidence that a batch
has been enabled on hardware.

## Modes and completion boundaries

| Mode | Planning rule | Completion effect |
| --- | --- | --- |
| `off` | No coalescing batches | Existing per-task communication |
| `safe` | Same readiness boundary; existing consumers already wait for all batch members | Avoids introducing a new joint wait for an earlier consumer |
| `ready` | Same readiness boundary; permits consumers of individual members | Those consumers wait for the whole batch |

Both enabled modes require the batch inputs to share a readiness boundary in
the declared graph. They do not wait for a future backward task merely to fill a
batch. The default limits are eight operations and 1 MiB of total payload per
batch. Oversized or incompatible operations retain their original execution.
One eligible operation alone does not form a batch.

`safe` can legitimately select zero batches. For example, bucket A and bucket B
may become ready together while separate optimizer tasks consume their results.
Waiting for both communications would add a dependency to each consumer, so
`safe` keeps them separate. `ready` permits joint completion in that situation.
It still does not merge A with B when B depends on a later producer.

These modes describe dependency policy. Neither promises a speedup or an
unchanged physical overlap timeline: NCCL scheduling, launch overhead and GPU
resource contention still affect execution. Evaluate complete training-step
time on the deployment workload.

## Eligible operations

The first implementation considers explicit DP operations emitted by the
training update planner:

- Gradient reduction to an optimizer owner.
- Gradient all-reduce between optimizer owners when sharding uses subgroups.
- Parameter publication by broadcast.

Candidates must be compatible with the same process group, communication queue
and collective operation, and must keep the declared collective order. They
must also satisfy payload, readiness, dependency and admission constraints.
Arbitrary user actions are not inspected to discover their communication.
The current planner leaves tasks with explicit resource claims unchanged rather
than altering their per-operation resource admission. Batch members must share
their declared producer dependencies, priority and communication dtype; tensor
shapes and rooted collective owners can differ when their metadata agrees across
the group.

Existing publication tasks have sequencing dependencies, so broadcasts normally
remain separate even though the runtime supports grouped broadcast submission.
Likewise, the dependent chain
`subgroup reduce -> owner all-reduce -> optimizer update -> subgroup broadcast`
is not one batch. Each communication phase has separate inputs and consumers.
CPU/Gloo operations, PP point-to-point transfers, fused adapter internals and
cross-queue operations retain their existing paths.

## Planning, agreement and fallback

Planning happens before distributed graph certification. Each rank proposes
eligible batches from its graph. Proposals are intersected across the members
of each communication group, so a batch is selected only when all its
participants agree. A rank does not independently collect whichever operations
happen to be ready at runtime.

Disjoint optimizer subgroups that reuse the same joint schedule ordinals must
also agree on those batch boundaries. Backend capability and implementation
compatibility are negotiated across the world: one unsupported rank selects
the original path for all ranks.

The selected batches become part of the executable plan and its certification.
Changing membership, order or dependencies requires a new plan. Collective
agreement precedes execution; an unsupported rank cannot silently change the
protocol halfway through a batch.

The runtime requires a compatible CUDA/NCCL environment and PyTorch coalescing
support. When that support is unavailable, the original communication path is
used. CPU execution can validate this fallback, but cannot validate NCCL's
grouping behavior. The separate
[communication concurrency policy](communication_concurrency.md) still controls
independent communication queues; coalescing does not create additional process
groups or merge independent queues.

## Runtime completion and overlap

All operations in a batch are submitted asynchronously inside the backend
coalescing context. Only after leaving that context does the runtime join the
aggregate work into its communication stream and record completion. Individual
operations are not waited on while the group is still open. Tensor references
remain alive until the batch completes.

The c10d adapter checks each aggregate handle returned by the native manager.
An explicit `False` from a wait, a missing aggregate handle or an error while
closing the batch leaves completion unconfirmed. The runtime attempts all
available aggregate waits and [retains the affected storage](../tierweave/runtime/README.md#ownership-and-lifetime).

Independent computation can continue on its own stream. A calculation that
consumes a batch member uses the batch completion dependency. This is the
explicit tradeoff accepted by `ready`: fewer communication launches can come
with a later release of an individual result. `safe` requires consumers already
to have the corresponding collective completion dependencies.

Coalescing and tensor bucketing are separate mechanisms. NCCL group submission
can reduce launch overhead while keeping buffers separate. Grouping operations
from multiple streams would introduce dependencies between those streams;
TierWeave's planner therefore keeps communication queues separate. See the
official [NCCL group-call semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)
and [CUDA stream semantics](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html).

## Validation boundaries

Metadata and simulated-event tests establish selection, rank agreement,
dependency handling and buffer lifetime. CPU/Gloo execution establishes fallback
and numerical behavior of the ungrouped path. Neither is evidence of GPU
throughput or actual NCCL overlap. GPU validation requires an existing compatible
installation; the repository does not install or vendor dependencies. Actual
test results and remaining limits are recorded in
[validation boundaries](validation.md).

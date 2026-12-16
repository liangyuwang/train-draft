# Training graph compilation

This package lowers explicit training metadata into one task graph. Start at
[step.py](step.py); compilation constructs actions but does not execute them.

| File | Responsibility |
| --- | --- |
| [sharded.py](sharded.py) | Per-invocation gathers, temporary gradient views and reduce-scatter calls for [FSDP](../../../docs/training_sharding.md#single-stage-fsdp) |
| [contracts.py](contracts.py) | `Microbatch`, `CompiledStep` and `StepResult` records |
| [step.py](step.py) | `StepCompileRequest` and complete step graph assembly |
| [blocks.py](blocks.py) | Block/chunk forward-backward lowering and staging lifetimes |
| [updates.py](updates.py) | Reduction, statistics, optimizer and publication tasks |
| [owner_transfer.py](owner_transfer.py) | Rank-ordered RS and AG for whole owners and sliced fields |
| [cpu_optimizer.py](cpu_optimizer.py) | Owner-local CPU optimizer work, transform scratch lifetimes and source publication dependencies |
| [optimizer_tasks.py](optimizer_tasks.py) | Local unit math or fused gradient/update All-to-All, shared commit and bounded lifetimes |
| [joint.py](joint.py) | Combined PP/block/DP communication order and manifests |
| [resources.py](resources.py) | Declared topology resources bound to graph tasks |
| [validation.py](validation.py) | Registry, chunk, boundary and bucket checks |
| [bindings.py](bindings.py) | Per-run inputs/version attached to unbound templates |

Compilation consumes state, policy, adapters and pipeline contracts without
owning an engine or its cache. Actions capture only their needed state and
bindings. Keep the parameter-version, buffer-lifetime and communication-order
dependencies visible in the graph.

The final backward producer uses the stage's public output task ID directly.
With CPU gradient offload, the input-gradient projection owns that ID while the
backward packet retains its separate DMA lifetime. Neither path needs an extra
identity compute task; the CPU retirement fence still waits for cleanup.
The private backward result is a mutable pair: the input-gradient projection
captures its first element, while DMA detaches the gradient packet from the
second element and retains it through copy completion.

Framework-owned result projections and pure dependency joins use the shared
`TaskValue` description. Their logical IDs and completion dependencies remain in
the graph; supporting runtimes can evaluate these descriptions without a separate native
submission. Reader acquisition/release, record cleanup, version transitions and
publication remain ordinary actions. The declarations apply equally to resident
and streamed weights, retain/recompute and CPU/device gradient paths.
Custom forward-state output properties remain ordinary actions because the
adapter protocol does not require a stored-reference lookup.

Update lowering selects publication from each resolved bucket's placement.
Resident device-master/device-gradient buckets prepare their fixed device
payload directly, broadcast only when required by their optimizer subgroup,
and commit on the CPU after actual completion. Host weight mirrors and their
transfer tasks are absent on this path; CPU optimizer-state transfers and
host-based publication routes remain explicit. Both component and managed
optimizer task updates use the same publication choice.

The internal [whole-owner transfer](../../../docs/training_sharding.md#whole-owner-transfer)
combines the gradient and publication calls for equal-size device buckets.
The joint compiler owns their shared ordinals. The per-bucket preparation,
optimizer settings, resident targets and version commits stay independent.
[Sliced Muon](../../../docs/training_sharding.md#sliced-muon) reuses the
optimizer task window and the two all-to-all directions. The transfer holds
intermediate values before normalization and returns complete-unit directions
to the owners of the local state intervals.

[Sliced pipelines](../../../docs/training_sharding.md#sliced-pipeline-execution)
assign ordinals separately per logical stage and replica group. Rank-local
lowering takes its own valid intervals from each segment.

With CPU gradients, master and optimizer state, ordinary eager AdamW and Muon
use independent work buckets. Each work bucket waits for the final reductions
of its source parameters and gradient acceptance when enabled. Muon's input
and device scratch retire after the direction reaches the host. Its work slot
becomes reusable after CPU apply releases the output. Each weight publication
waits for every work bucket that updated one of its members. An interleaved
collective schedule splits work at publication boundaries.

The compute action of each managed TP microgroup submits its complete
rank-local gradients to the store after staging or assembly. The store
selects eligible numerical batches. The graph owns the ordered collectives,
copy tasks and window-slot retirement. On each participating rank a
microgroup gets a `device_apply` task when it updates a local device master
shard or commits a hosted device optimizer state. With neither write, CPU
retirement depends directly on copy completion, reader releases and commit
dependencies.

Each ordinary device-gradient bucket with CPU master and optimizer state
stages its own host packet and releases it after its H2D copy. A separate
task retires device scratch after D2H. CPU apply waits for that release,
reader retirement, commit dependencies and any required gradient acceptance.
Host-staged publication also releases its packet in a separate task after H2D.

When all requested weights are resident or cached for the step, a separate
H2D-lane task acquires the reader directly from existing weight storage.
Retained readers retire after backward and all readers must retire before
publication. Retain lowers record cleanup followed by reader
release into one CPU task, preserving their failure ordering and retirement
dependencies; recompute keeps its independent cleanups. See
[activation lifetimes](../../../docs/activation_policy.md#weight-lifetime-and-prefetch-safety).
Offloaded gradient packets use the runtime's
lease storage index to protect escaping weight aliases without scanning all
weights for each contribution. No per-step tensor belongs in a cached template.

The separate `tierweave.compiler` package owns workload-independent graph
validation, previews and coalescing transformations. Training-specific batch
agreement belongs to [engine/coalescing.py](../engine/coalescing.py).

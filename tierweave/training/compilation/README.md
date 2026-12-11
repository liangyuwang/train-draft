# Training graph compilation

This package lowers explicit training metadata into one task graph. Start at
[step.py](step.py); compilation constructs actions but does not execute them.

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | `Microbatch`, `CompiledStep` and `StepResult` records |
| [step.py](step.py) | `StepCompileRequest` and complete step graph assembly |
| [blocks.py](blocks.py) | Block/chunk forward-backward lowering and staging lifetimes |
| [updates.py](updates.py) | Reduction, statistics, optimizer and publication tasks |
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

The compute action of each managed TP microgroup submits its complete
rank-local gradients to the store after staging or assembly. The store
selects eligible numerical batches. The graph owns the ordered collectives,
copy tasks and window-slot retirement.

Ordinary device-gradient buckets with CPU master and optimizer state can
share a host staging task when their owner, placement, group and slot
prerequisites agree. This applies in the initially open optimizer window.
Each later slot waits for its own publication commit. Each bucket releases
its packet after its own H2D completion. When acceptance is already known
at D2H completion, the CPU apply task first retires device scratch. Finite-only
speculative updates retain a separate retirement so scratch can be released
while acceptance is pending.

For a singleton optimizer subgroup publishing a resident weight from host
staging, the CPU commit first releases its host packet after H2D completes.
An intervening broadcast retains its independent completion and release.
Managed optimizer groups with no local device master or device state to update
retire directly on the CPU after the copy, reader releases and commit fences. Stores
opt in on each concrete class via `supports_optimizer_task_merging` and
provide `stage_optimizer_buckets` with per-packet release and failure rollback.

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

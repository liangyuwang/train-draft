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

Update lowering selects publication from each resolved bucket's placement.
Resident device-master/device-gradient buckets prepare their fixed device
payload directly, broadcast only when required by their optimizer subgroup,
and commit on the CPU after actual completion. Host weight mirrors and their
transfer tasks are absent on this path; CPU optimizer-state transfers and
host-based publication routes remain explicit. Both component and managed
optimizer task updates use the same publication choice.

Invocations whose weights are all resident or retained acquire readers directly
on the H2D lane, preserving device-event dependencies without allocating an empty
host transfer lease. Retained readers still retire after backward and all readers
must retire before publication. Retain lowers record cleanup followed by reader
release into one CPU task, preserving their failure ordering and retirement
dependencies; recompute keeps its independent cleanups. See
[activation lifetimes](../../../docs/activation_policy.md#weight-lifetime-and-prefetch-safety).
Offloaded gradient packets use the runtime's
lease storage index to protect escaping weight aliases without scanning all
weights for each contribution. No per-step tensor belongs in a cached template.

The separate `tierweave.compiler` package owns workload-independent graph
validation, previews and coalescing transformations. Training-specific batch
agreement belongs to [engine/coalescing.py](../engine/coalescing.py).

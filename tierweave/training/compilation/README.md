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

Invocations whose weights are all resident or retained acquire readers directly
on the H2D lane, preserving device-event dependencies without allocating an empty
host transfer lease. Retained readers still retire after backward and all readers
must retire before publication. Offloaded gradient packets use the runtime's
lease storage index to protect escaping weight aliases without scanning all
weights for each contribution. No per-step tensor belongs in a cached template.

The separate `tierweave.compiler` package owns workload-independent graph
validation, previews and coalescing transformations. Training-specific batch
agreement belongs to [engine/coalescing.py](../engine/coalescing.py).

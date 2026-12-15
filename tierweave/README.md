# TierWeave source map

Start with the package that owns the behavior you want to change. Each directory
has a README linking its implementation files and relevant feature guides.
For project scope, see the [repository overview](../README.md).

| Work | Package | Responsibility |
| --- | --- | --- |
| Define shared graph, tensor, layout or communication contracts | [core](core/README.md) | Runtime-independent descriptors, protocols and pure validation |
| Map tensor regions between participant layouts | [resharding](resharding/README.md) | Plan source and destination rectangles for checkpoint recovery and inference loading |
| Publish a compute-weight version across groups | [orchestration](orchestration/README.md) | Execute a bounded transfer plan and deliver complete local stores to inference ranks |
| Register or bind a collective or transport implementation | [communication](communication/README.md) | Communication semantics, applicability, backend adapters and prepared operations |
| Execute tasks or manage streams, storage and completion | [runtime](runtime/README.md) | Execution mechanisms, process groups and resource lifetimes |
| Validate, preview or rewrite a generic task graph | [compiler](compiler/README.md) | Action-free graph certification, descriptions and coalescing proposals |
| Describe options, configuration schemas or capability evidence | [configuration](configuration/README.md) | Inert registration, parsing and validation contracts |
| Build a model or implement a mathematical component | [modeling](modeling/README.md) | GPT composition, component families and optional kernel integration |
| Run training or change its state, planning and policies | [training](training/README.md) | Engine lifecycle, parameter/optimizer state, schedules and checkpointing |
| Load compute weights or run cached generation | [inference](inference/README.md) | Weight loading, sequence state, KV page policy and in-process serving |
| Define or run an implementation comparison | [benchmark suite](../benchmarks/README.md) | Workload factories, reference calculations and checks for cases declared in each owner's `benchmark.json` |
| Validate benchmark declarations, score results or simulate graph timing | [benchmarking](benchmarking/README.md) | Shared schema, timing, scoring, measurement database and lane/resource simulation |

[__init__.py](__init__.py) exports only `Lane`, `Task`, `TaskContext` and
`TaskGraph`. Internal code imports the module that owns its implementation;
package initializers do not own execution or initialize distributed state.
Ordinary package imports leave PyTorch and optional kernels unloaded.

Read the [package dependency rules](../docs/package_structure.md) before moving
code across layers. The [development guide](../docs/development/README.md)
describes preparation, cache and lifecycle requirements. Detailed behavior and
measured coverage belong in the [documentation index](../docs/README.md) and
[validation record](../docs/validation.md), rather than being duplicated in
every source map.

# TierWeave package structure and import migration

TierWeave separates shared contracts and execution mechanisms from
training policy. These are implemented modules, not placeholders for future
subsystems. `configuration` now implements registration, validation and declared
capability metadata. There are no inference or workflow packages.

```text
tierweave/
  __init__.py              Minimal graph API
  core/
    graph.py               TaskGraph, cached dependency metadata and backend contracts
    blocks.py              Block, WeightView, GradientSink and Invocation
    tensors.py             TensorSpec boundary metadata
    communication.py       Mesh, group/call contracts and manifest validation
    topology.py            Physical placement, CPU memory domains and transfer-path metadata
    parameters.py          ParameterPlacement registry metadata
    layout.py              Immutable buckets, optimizer shards and arena regions
    pipeline_layout.py     Immutable logical chunks and physical-rank mapping
    optimizer.py           Optimizer state, phase and execution-plan contracts
    schedules.py           Schedule-view protocols
  runtime/
    executor.py            Incremental ready queues, traces and ThreadBackend
    profiling.py           Opt-in host intervals and separate CUDA lane durations
    backends/torch.py      PyTorch stream/event backend
    distributed.py         ProcessGroups and Communicator execution
    memory.py              Bounded typed host/device slots and retirement leases
    host_memory.py         Shared-memory backend contract, POSIX arenas, locks and epochs
    weights.py             Compute-weight storage, leases and publication
  compiler/
    validation.py          Generic topology and complete rank-graph validation
    preview.py             Immutable, action-free execution-plan descriptions
  configuration/
    models.py              Option, constraint, effect and validation contracts
    registry.py            Registration, freeze, schema, CLI and JSON parsing
    capabilities.py        Declared support and separate validation evidence
  modeling/
    functional.py          Concrete functional/recomputing PyTorch adapter
  training/
    engine.py              Training phases, template cache and orchestration
    contracts.py           Configuration and step input/result records
    step_compilation.py    Explicit compile request to combined training graph
    validation.py          Pure registry, chunk, boundary and bucket checks
    step_bindings.py       Per-execution inputs/version for unbound templates
    state.py               Gradients, owner state and training checkpoints
    offload.py             Init-time block component placement resolution
    buffers.py             Shared pure transfer-slot sizing for runtime/preview
    topology.py            Declared path/access envelopes for existing task admission
    optim.py               Compatible functional optimizer entry points
    optimizers/            Common lifecycle, registry and AdamW/Muon phase math
    lowering.py            Rank-owned windows/cache and per-chunk block lowering
    updates.py             Reduction, owner update and publication tasks
    schedules.py           Ordinary/interleaved synchronous 1F1B policy
    pipeline_common.py     Shared PP contracts and dependency/retirement helpers
    pipeline.py            Stage lowering and ordinary matched PP transfers
    vpp_pipeline.py        Interleaved chunk/rank projection and bounded PP slots
    joint_schedule.py      Combined PP/reduction/publication ordering
    options.py             Launch/offload schemas, effects and shared validation
    capabilities.py        Training implementation conditions and limitations
    preview.py             Explicit metadata adapter to the existing compiler
    configuration.py       Candidate validation with training-plan context
  planning/
    profiles.py            Shared parameter, invocation and bandwidth profiles
    cost_model.py          Typed segment summaries and common cost accounting
    placement.py           Profile-driven placement and owner assignment
    virtual_pipeline.py    Profile-driven chunks with shared physical-rank budgets
    buckets.py             Bucket-first ownership and persistent arena planning
  profiling/
    database.py            Measured cost database and graph estimates
    simulation.py          Lane/resource timing simulation
```

## Dependency rules

The table lists allowed dependencies between package layers; dependencies inside
one layer are permitted. Standard-library imports are omitted.

| Layer | Other package layers it may import | Responsibility |
| --- | --- | --- |
| `core` | None | Shared protocols, descriptors and pure contract validation |
| `runtime` | `core` | Execute graphs, communicate and manage weight storage |
| `compiler` | `core` | Validate graph composition without executing actions |
| `configuration` | `core` | Describe/validate options and capabilities without runtime probes |
| `modeling` | `core` | Implement model adapters against contracts |
| `planning` | `core` | Plan from explicit profiles and a supplied schedule policy |
| `profiling` | `core` | Store measured costs and simulate core graphs |
| `training` | `core`, `runtime`, `compiler`, `modeling`, `planning`, `configuration` | Compose training state, schedules, execution and contextual validation |

The root `tierweave` initializer exports only `Lane`, `Task`, `TaskContext`
and `TaskGraph`. Public APIs for the other components are explicit exports of
their subpackages. Internal implementations generally import leaf modules to
keep dependencies visible. PyTorch imports are deferred to methods that use
tensor execution; importing a public package does not initialize a backend or
distributed state.

Generic certification belongs in `compiler.validation`: it inspects dependency
metadata, merges matching communication endpoints and checks the complete graph.
It does not decide when backward, clipping or publication should occur. Those
decisions belong to `training.schedules`, `training.pipeline` and
`training.joint_schedule`.

Reusable scheduling follows the same split. `core.graph` caches immutable
action-free graph analysis, and `runtime.executor` maintains ready tasks using
submission/completion dependencies and resource admission. `training.engine`
owns the bounded template cache, registered phase selection and distributed
selection/certification protocol. `training.step_bindings` attaches current
batches, loss, version and stream event to a fresh graph copy; cached templates
do not own those execution values. See [reusable schedules](scheduling.md) for
phase compatibility and lifecycle rules.

`training.contracts` defines configuration and step records; existing imports
from `training` and `training.engine` continue to resolve to the same classes.
The engine checks current lifecycle and mutation guards, then supplies an
explicit `StepCompileRequest` to `training.step_compilation`. That compiler
combines blocks, PP, optimizer work and publication into one graph without an
engine reference. Runtime actions capture only the storage and execution data
they need; a dynamic template does not retain its compilation request or input
batches. `training.validation` checks resolved metadata without owning a store
or communicating with other ranks. Certification and cache state remain in the
engine.

Generic configuration code has no training dependency. `training.options`
registers the engine's actual controls, and `EngineConfig` consumes that schema's
defaults and rules. `training.configuration` resolves candidates and delegates
to `training.preview`, which constructs metadata stores and invokes the existing
engine compiler. The engine never imports the preview/candidate adapter. Generic
`compiler.preview` strips executable actions and validates complete rank graphs;
it does not infer training policy or perform runtime measurements.

`planning.partition_pipeline` and `search_pipeline_plans` require a
`schedule_factory` keyword argument. The factory returns the core
`PipelineScheduleView` protocol. Applications pass
`training.make_1f1b_schedule` for the implemented training policy, so the planner
does not import training. Its current costs and activation accounting still
describe forward/backward training workloads.

Both placement planners use `planning.profiles` and `planning.cost_model` for
shared-parameter affinity, typed `SegmentProfile` summaries, H2D/PP traffic,
per-dtype streaming windows and optimizer workspace. Ordinary PP and VPP retain
their own search objectives and schedule-dependent memory aggregation; shared
statistics do not imply identical liveness or boundary-buffer models.

VPP follows the same separation. `core.PipelineLayout` owns the immutable
logical-to-physical mapping and invocation registry. The virtual planner accepts
the core `VirtualPipelineScheduleView` returned by
`training.make_interleaved_1f1b_schedule`; it evaluates boundaries without
importing training or allocating tensors. `training` consumes the resulting
layout and stage costs. Its `RankLoweringContext` owns shared prefetch/gradient
dependencies, retained-cache lifetime and retirement state; chunk lowerers own
their local invocation records. `FunctionalStageLowerer` coordinates those
chunks through composition and delegates ordinary PP to its one owned chunk.
Neither placement nor chunk lowering creates another
physical communicator topology or parameter store.

## Actual weight and training-state composition

`runtime.WeightStore` owns compute-dtype CPU backing, optional resident device
copies, streamed weight leases, staging buffers and publication versions. It
does not allocate gradient buffers, FP32 master weights or optimizer moments.
`WeightSpec` identifies the publication source, residency and compute dtype.

`training.ParameterStore` owns a `weights: WeightStore` instance and a separate
mapping of training entries. Each `ParameterEntry` references its `WeightEntry`
and adds a gradient accumulator, owner-only FP32 master and optimizer state,
optimizer step and master version. CPU gradients always use FP32 storage;
device gradients select FP32 or BF16 storage with FP32 arithmetic and rounding
on each accumulation write. Master and optimizer state independently select
CPU/device storage. Its weight-related properties delegate to that entry;
backing tensors and published versions are not duplicated. The store's device,
rank, pinned pool and lock delegate to the same runtime store, so weight and
optimizer staging share one bounded pool and coordinated state protection.

Training computes and applies updates, then calls the runtime publication path.
The weight store tracks backing and pending versions and blocks readers until
publication commits on both sources and receiving replicas. Training checkpoint
metadata and optimizer restore remain in `training.state`; drained weight
restore belongs to `runtime.weights`.

CPU gradient offload keeps the same boundaries: `training.offload` resolves
block choices to one placement per unique parameter before allocation;
`planning.buckets` derives accumulation-group intersections and representative ranks
from explicit replica groups. `core.topology` describes domains independently
of physical hosts and logical parallel coordinates. `runtime.host_memory` owns
the backend contract, shared mappings and locks,
while `runtime.distributed` executes the CPU hierarchy and setup/restore
metadata exchanges. Training retains gradient readiness, optimizer math,
checkpoint validation and publication dependencies. CPU and device update
paths share these existing contracts rather than introducing another optimizer
or parallelism framework. See [CPU offload](cpu_offload.md) and
[resource topology](resource_topology.md).

Locality planning keeps coherent capability domains separate from selected
accumulation groups and records each persistent CPU arena's target endpoint.
Backend admission decides whether that target/strict locality can be honored.
`training.topology` binds declared path resources to the existing task graph;
`runtime.executor` retains its per-rank capacity mechanism. It adds neither a
network router nor a distributed resource-lock service.

`modeling.FunctionalBlock` consumes `core.WeightView` rather than a concrete
runtime lease type. Its backward method accepts `core.GradientSink`, using only
`parameter_version(key)` and `accumulate(key, gradient)`. `ParameterStore`
implements that protocol. The adapter has no import of training state or
optimizer code.

## Public API examples

Training callers import components from their owning packages:

```python
from tierweave.core import Invocation, ParallelMesh, ParameterPlacement, TensorSpec
from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
from tierweave.modeling import FunctionalBlock
from tierweave.training import (
    EngineConfig, Microbatch, OptimizerConfig, ParameterSpec, ParameterStore,
    PipelineConfig, TrainingEngine,
)
```

Planning explicitly receives the training schedule policy:

```python
from tierweave.planning import partition_pipeline
from tierweave.training import make_1f1b_schedule

placement = partition_pipeline(
    parameter_profiles,
    invocation_profiles,
    placement_config,
    schedule_factory=make_1f1b_schedule,
)
```

Graph inspection and profiling use their own APIs:

```python
from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.profiling import ProfileDatabase, simulate

description = describe_rank_graph(compiled_step.graph)
# validate_joint_graphs(mesh, descriptions_by_rank, manifests_by_rank)
# simulate(compiled_step.graph, capacities=resource_capacities)
```

Configuration and inspection use explicit public APIs:

```python
from tierweave.configuration import ConfigRegistry, OptionSpec, CapabilityCatalog
from tierweave.compiler import ExecutionPlanPreview, describe_execution_plan
from tierweave.training import (
    TrainingDescription, compile_training_preview, get_training_registry, get_offload_registry,
    get_training_capabilities, validate_training_candidate,
)
```

See [public interfaces](public_interfaces.md) for registry extension, structured
candidate reports and metadata-only PP/offload preview examples. Configuration
registration does not introduce an experiment runner or autotuner.

These snippets describe imports and composition; they were not executed during
the source-only refactor. Constructing tensor stores or a PyTorch backend still
requires an existing PyTorch environment.

## Migrating former imports

The Python namespace and distribution name are now `tierweave`. Update
existing `train_runtime` imports to the corresponding TierWeave package;
there are no compatibility aliases for the former namespace. Repository
and checkout directory names do not change as part of this rename.

The flat implementation modules are replaced by the packages below. Use the
owning subpackage API rather than relying on incidental imports in another
module. Tests that inspect private implementation symbols may use leaf modules.

| Former import | New public import |
| --- | --- |
| `train_runtime.TrainingEngine`, `EngineConfig`, `PipelineConfig`, `Microbatch` | `tierweave.training` |
| `train_runtime.Invocation` or `train_runtime.engine.Invocation` | `tierweave.core.Invocation` |
| `train_runtime.ParameterPlacement` or `train_runtime.joint_schedule.ParameterPlacement` | `tierweave.core.ParameterPlacement` |
| `train_runtime.TensorSpec` or `train_runtime.pipeline.TensorSpec` | `tierweave.core.TensorSpec` |
| Graph types from `train_runtime.core` | `tierweave.core`; implementation is now `core.graph` |
| `train_runtime.executor.Executor`, `ThreadBackend`, `ExecutionResult` | `tierweave.runtime` |
| `train_runtime.torch_backend.TorchBackend` | `tierweave.runtime.TorchBackend` |
| `train_runtime.communication.ParallelMesh`, `GroupSpec`, `CommunicationCall`, `P2PTransfer`, `validate_manifests` | `tierweave.core` |
| `train_runtime.communication.ProcessGroups`, `Communicator` | `tierweave.runtime` |
| `train_runtime.state.ParameterSpec`, `ParameterStore` | `tierweave.training` |
| `train_runtime.state.Residency`, `WeightLease`, `PinnedPool`, `HostBatch` | `tierweave.runtime` |
| `train_runtime.blocks.FunctionalBlock`, `ForwardRecord` | `tierweave.modeling` |
| `train_runtime.optim.OptimizerConfig` | `tierweave.training.OptimizerConfig` |
| `train_runtime.engine` training APIs | `tierweave.training` |
| `train_runtime.pipeline` builders, plans and stage protocols | `tierweave.training` |
| `train_runtime.updates.UpdateGraphBuilder`, `UpdateGraphPlan` | `tierweave.training` |
| `train_runtime.joint_schedule` joint plan and planning function | `tierweave.training` |
| `train_runtime.joint_schedule` rank descriptions and graph validators | `tierweave.compiler` |
| Placement and owner APIs from `train_runtime.planning` | `tierweave.planning`; pass `schedule_factory` to partition/search |
| `train_runtime.planning.make_1f1b_schedule`, `Phase`, pipeline schedule types | `tierweave.training` |
| Database APIs from `train_runtime.profiling` | `tierweave.profiling`; implementation is now `profiling.database` |
| `train_runtime.simulation.simulate`, `Simulation`, `SimulatedSpan` | `tierweave.profiling` |

Specialized implementation helpers remain in leaf modules, for example
`training.lowering.FunctionalStageLowerer` and `training.optim.update_direction`.
The migration does not create compatibility shims at the old flat paths.

## Static architecture validation

Run only the source checker for the current development workflow:

```sh
python3 scripts/check_structure.py
```

It parses and compiles source without executing it, resolves internal modules
and names, checks exports and dependency cycles, enforces the layer table and
detects eager PyTorch imports and undefined global references. It also checks
source/text whitespace. No
framework module, test, example or training action is imported or run. Runtime
and numerical validation require a later
provisioned environment as described in [validation](validation.md).

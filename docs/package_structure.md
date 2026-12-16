# TierWeave package structure

The framework uses the `tierweave` Python namespace. The repository also
provides [benchmark examples](../examples/benchmarking/README.md). Shared execution
mechanisms are independent of training contracts, state and scheduling. The
training adapters and profile-driven planners belong to `training`. Internal
imports use the owning leaf module. The public `tierweave.training` exports,
the `engine`/`state`/`pipeline` package entries and the small `training.contracts`
record facade remain available; other former flat module paths have moved to
their functional packages. The structure below contains existing modules only.
Modeling includes a reference GPT; inference provides cached execution and
in-process concurrent serving with retained sessions. RL remains unimplemented.
See [hot-path development](development/README.md) for cache ownership,
invalidation, lifetimes and the required regression evidence.

[Inference and KV cache ownership](inference_design.md) records the implemented
boundary: modeling owns cache computation and cross-layer state semantics,
inference owns request lifecycles, and runtime owns physical storage and access
completion. Modeling does not depend on either engine; training and inference
do not import one another.

```text
tierweave/
  __init__.py              Minimal graph API
  core/
    comparison.py          Trial lifecycle shared by operation owners
    model_state.py         Tensor-free state geometry and model computation-view protocols
    cache.py               Observable metadata mappings and copy-on-write snapshots
    execution_bindings.py  Fresh execution bindings over shared task descriptors
    step_context.py        Immutable per-execution scalar controls and scoped access
    module_effects.py      Explicit forward RNG contracts
    parameter_execution.py Invocation-scoped bridge for parameter validation evidence
    graph.py               TaskGraph, cached dependency metadata and backend contracts
    weights.py             Read-only WeightView protocol
    tensors.py             TensorSpec boundary metadata
    communication.py       Mesh, group/call/batch contracts and manifest validation
    topology.py            Physical placement, CPU memory domains and transfer-path metadata
    storage.py             Typed arenas and named tensor regions
    collectives.py         Workload-independent shared CPU communication routes
    pipeline_layout.py     Immutable logical chunks and physical-rank mapping
    precision.py           Compute, communication and single-phase precision metadata
  resharding/
    geometry.py            Multidimensional rectangle intersection
    layout.py              Logical tensors, participant slots and local/global rectangles
    planner.py             Pure source-to-target copy planning and coverage checks
  orchestration/
    weight_handoff.py      Collective binding, version agreement and weight delivery
    _transfer_plan.py      Local layout assembly, replica selection and bounded P2P batches
  communication/
    contracts.py           Correlated operation/backend applicability and completion declarations
    registry.py            Metadata listing and explicit implementation selection
    catalog.py             Inert registration storage without native library imports
    binding.py             Prepared operations over borrowed process groups
    comparisons.py         Operation-owned comparison recipes and completed trial contracts
    group_inputs.py        Match registered implementations to private rank-local inputs
    backends/
      torch_distributed.py Group lifecycle, prepared transports and bound devices
      nccl.py              NCCL setup evidence and local capability checks
      coalescing.py        Native collective manager, submission and aggregate work
      deep_ep.py           Expert buffer binding, dispatch and combine
    collectives/           Functional operations and differentiable variants
      moe_routing.py       Expert routing protocol; DeepEP dispatch/combine
  runtime/
    executor.py            Incremental ready queues, traces and ThreadBackend
    profiling.py           Opt-in host intervals and separate CUDA lane durations
    backends/torch.py      PyTorch stream/event backend
    backends/placement.py  Lossless device selection and transfer scope binding
    backends/streams.py    External stream validation, waits and failure cleanup
    backends/coalescing.py Device and registered route checks for NCCL batches
    backends/device.py     Prepared CPU/CUDA transfers and external-event mechanics
    backends/rng.py        Random-stream capture/replay and device-state validation
    backends/compilation.py Native Torch compilation, artifacts and preparation completion
    backends/module.py     Prepared Torch parameter/buffer injection shared by adapters
    distributed.py         ProcessGroups, per-route collective selection and execution
    coalescing.py          Batch validation, runtime submission and completion ownership
    memory.py              Bounded typed host/device slots and retirement leases
    host_memory.py         Shared-memory backends, POSIX arenas and locked version access
    weights.py             Compute-weight storage, leases and publication
  compiler/
    validation.py          Generic topology and complete rank-graph validation
    coalescing.py          Pure batch proposals and graph contraction
    preview.py             Immutable, action-free execution-plan descriptions
  configuration/
    models.py              Option, constraint, effect and validation contracts
    registry.py            Registration, freeze, schema, CLI and JSON parsing
    capabilities.py        Declared support and separate validation evidence
  modeling/
    backends/
      device.py            Kernel placement, device architecture and initialization scopes
      flash_attention.py   FlashAttention kernel selection and execution
      fla.py               FLA chunk recurrence
      liger.py             Liger RMSNorm and SwiGLU kernels
      local_moe.py         ScatterMoE and SonicMoE expert kernels
      flash_comm.py        Fused FlashComm expert computation and communication
      flashinfer_linear.py FP8/NVFP4 projection kernels, quantization and native operand layouts
      flashinfer_moe.py    Fused expert-group kernels and quantized weight layouts
      transformer_engine.py Native TE CP Attention preparation, checks and calls
      deep_gemm.py        BF16 grouped GEMMs, alignment guards and mathematical backward
    gpt/                   GPT config, component/block/model factories and reference math
      components/
        __init__.py        Unified component exports; no optional library imports
        registry.py        Factory registration, scoped selection and inert capability queries
        contracts.py       Correlated mode/precision recipes and logical communication groups
        precision_recipes.py Shared declarations explicitly selected by component factories
        utils.py           Tensor/group guards, prepared projections and kernel bindings
        attention/
          softmax.py       Softmax attention: SDPA, eager, FlashAttention and CP
          gated_delta.py   Gated DeltaNet reference recurrence and optional FLA kernel
        ffn/
          dense.py         GELU and SwiGLU dense feed-forward implementations
          moe.py           Native EP, ScatterMoE, SonicMoE, DeepEP/DG and FlashComm
        norm/
          rms.py           Reference, PyTorch and Liger RMSNorm
        embedding/
          learned.py       Token and absolute-position embeddings
        head/
          linear.py        Untied vocabulary projection
  training/
    README.md              Start points, functional package map and dependency boundaries
    __init__.py            Stable public training exports
    contracts.py           Compatibility exports for configuration and step records
    engine/                Lifecycle, phase guards, template cache and distributed agreement
    state/                 Parameter storage, ownership, field coordinates, gradients and publication
    checkpointing/         Logical/layout state contracts, PyTorch DCP adapter and coordinated resume
    planning/              Placement, bucket/arena planning and profile-based costs
    compilation/           Block/update lowering, joint communication and step graph assembly
    pipeline/              Ordinary/VPP builders, schedule contracts and 1F1B policies
    policy/                Engine configuration, optimizer selection, offload and precision policies
    inspection/            Metadata preview, field maps, candidate validation and capabilities
    optimizers/            Optimizer contracts, registry, gradient statistics and phase math
    adapters/              Block protocols, model mapping and external-backend completion
  inference/
    contracts.py           Model-independent execution adapter and token/sequence limits
    weights.py             Canonical compute-weight loading into a fresh WeightStore
    weight_source.py       Bind shared reshard plans to rank-local inference tensors
    engine/
      execution.py         InferenceEngine, weight readers and cache execution transactions
      resources.py         Allocation-free local resource plans, budget admission and execution preview
      graph.py             Cached execution graph construction and communication certification
      pipeline.py          Forward stage ordering, transfers and pipeline graph construction
    state/
      cache.py             Sequence lengths, bounded pages and append reservations
    serving/
      generation.py        Sampling parameters, token events, results and generation handles
      scheduler.py         Request admission, batching, retained sessions and retirement
      worker.py            Distributed follower command execution
      routing.py           DP replica selection and session ownership
    adapters/
      functional.py        Torch parameter/buffer injection and computation-resource lifecycle
      guards.py            Prepared model snapshots, configuration guards and warm checks
      gpt.py               GPT component admission, layout adaptation and backend selection
      pipeline.py          Explicit local GPT stage admission and global pipeline schema
    backends/
      torch.py             Physical KV allocation, tensor metadata and paged views
      computation.py       Prepared component bindings, weight versions and native graph resources
      flashinfer.py        Optional paged-attention wrappers and workspace
      distributed.py       Native control transport and distributed completion adaptation
      pipeline.py          Prepared P2P/broadcast payloads and tracked native transfers
      connection.py        Serving endpoints over caller-established CPU connections
  benchmarking/
    schema.py              Validate the versioned JSON format and named comparisons
    registry.py            Bind experiment identifiers to caller-supplied workloads
    suite.py               Run comparisons over seeds and report results
    runner.py              Comparison contracts, correctness checks and timed measurements
    errors.py              Shared preparation exclusions for unavailable or inapplicable trials
    evidence.py            Fixed execution conditions for live trials and saved reports
    measurement.py         Sampling policies, warmup and timing statistics
    resources.py           Independent resource observations outside timed samples
    metrics.py             Comparable rates, observations and rankings
    history.py             Validate and compare saved reports
    report.py              Format timing and accuracy results as plain text
    backends/
      torch.py             Torch device binding, RNG, completion, event timing and allocator probes
      torch_distributed.py Borrowed group placement, control packets and maximum durations
    database.py            Measured cost database and graph estimates
    simulation.py          Lane/resource timing simulation
    discovery.py           Discover module, tensor and group comparisons from a caller-supplied registry
    groups.py              Agree on distributed trials and report completed per-sample maxima
    modules.py             Shared local module preparation and gradient observations
    tensors.py             Compare named numerical results using canonical operands
    projection.py          Project logical tensors onto local shards and token positions
examples/benchmarking/
  defaults.json            Editable experiments, baselines, settings and sweep values
  catalog.py               Bind sample workloads to the public registry
  workloads/
    nanogpt.py             Training and cached generation with the nanoGPT smoke model
    transformer_block.py   Compose attention, normalization, residuals and FFN in one comparison
    inference.py           Prefix reuse, decode traces and greedy serving
    gradient_accumulation.py  FP32 and BF16 accumulation on identical inputs
    optimizer.py           CPU AdamW store-level group updates and version checks
    _training_config.py    Training configuration validation and effective workload settings
    training_step.py       Complete Linear and GPT updates, reset and state checks
  references/
    adamw.py               Seeded training batches and whole-model PyTorch references
```

Every maintained source directory under `tierweave/` has a `README.md` with its source map and
entry points; see the [documentation rules](development/README.md#documentation-maintenance).
Package initializers expose their declared APIs. Backend variants share their
family's implementation file; dense MLP and MoE share the `ffn` directory and
retain the public `mlp` selection slot.
See [component navigation and capabilities](component_backends.md) for the
maintenance convention and complete implementation catalogue.

The [training source map](../tierweave/training/README.md) links each functional
package's short file guide. Read the relevant package guide before opening its
implementation files. Contracts live with the feature that owns them; the
compatibility `training.contracts` module contains no implementations.

## Dependency rules

The table lists allowed dependencies between package layers. Training also has
the feature-level rules below. Standard-library imports are omitted.

| Layer | Other package layers it may import | Responsibility |
| --- | --- | --- |
| `core` | None | Shared protocols, descriptors and pure contract validation |
| `resharding` | `core` | Plan rectangular copies between logical tensor layouts |
| `orchestration` | `core`, `resharding`, `communication`, `runtime` | Coordinate versioned weight handoff across participating ranks |
| `communication` | `core` | Register communication operations, bind implementations and adapt external transports |
| `runtime` | `core`, `communication` | Execute graphs, own communication lifetimes and manage weight storage |
| `compiler` | `core` | Validate graph composition without executing actions |
| `configuration` | `core` | Describe/validate options and capabilities without runtime probes |
| `modeling` | `core`, `communication` | Model computation and component construction |
| `benchmarking` | `core` | Validate comparison declarations, time and score cases, store measured costs and simulate core graphs |
| `training` | `core`, `resharding`, `orchestration`, `communication`, `runtime`, `compiler`, `modeling`, `configuration` | Own training contracts, adapters, planning, state and execution policy |
| `inference` | `core`, `resharding`, `orchestration`, `communication`, `runtime`, `compiler`, `modeling`, `configuration` | Own compute-weight loading, sequence/cache state, request scheduling and cached execution policy |

Production packages declare capabilities through their own APIs and
registries. They contain no benchmark files and cannot import benchmarking
or repository tools. The [generic runner](../tierweave/benchmarking/README.md)
depends only on `core` within TierWeave. Callers pass a component, tensor or group registry
to [discovery](../tierweave/benchmarking/discovery.py). Each operation owns
its defaults, input setup and independent equation. The
[example catalog](../examples/benchmarking/catalog.py) combines these built-ins
with caller-defined workflows. Each workload prepares the operation and
checks results against its reference.

Within inference, only `adapters` discover models and admit components.
`backends.computation` may import native implementations from `modeling/backends`
and the existing call-scoped kernel binder from `modeling.gpt.components.utils`;
it receives admitted weight mappings and never inspects a model. The `engine`
and `state` packages consume explicit contracts; other backends consume shared
state geometry and runtime mechanisms. Modeling never imports inference or
depends on its concrete page views. The structure checker enforces this boundary.

Inference feature boundaries follow state ownership. `engine.execution` owns a
single cached execution transaction and its completion/rollback; `engine.graph`
builds and certifies its task graph without owning live requests or resources.
`engine.resources` prepares immutable local capacity reports using adapter
memory declarations and those same graph builders. It reuses compiler preview
and runtime capability metadata without importing training planners or owning
an allocator. Byte accounting and optional budget validation run during setup;
online batch/page admission remains inference policy.
`state.cache` owns sequence lengths, page assignments and append reservations.
`serving.scheduler` remains the sole owner of its request/session state machine;
`serving.worker` executes the distributed leader's commands and `serving.routing` chooses
independent replicas. Shared generation records and handles live in
`serving.generation`, so routing and connection transport do not import the
concrete scheduler. Inference backends adapt native transport and paged cache
execution. Reusable native computation belongs to `modeling/backends`.
Distributed inference reuses the shared group registry and `PipelineLayout`.
`adapters.gpt` admits TP/EP declarations; `adapters.pipeline` admits an explicitly
constructed local GPT stage. `engine.pipeline` owns inference forward ordering,
while `backends.pipeline` binds existing P2P/broadcast implementations and tracks
native completion. Local weight/KV ownership stays in inference and runtime;
training retains its separate forward/backward schedules and optimizer state.
For FlashInfer Linear/MoE, inference adapters own a prepared computation backend
that manages selected native instances, weight-version binding, byte accounting
and completion-safe release. Model discovery/admission stays in adapters;
native graph orchestration stays in `backends.computation`, reusing runtime's
capture/replay mechanism. These modeling
backends accept an explicit device and tensors, without runtime services or
inference state. TE Attention
and DeepGEMM grouped computation use native helpers in the same backend package;
their component factories retain parameters, mathematical composition and
capability declarations. DeepEP routing remains in `communication`, and
training adapters retain completion and failure cleanup. These helpers need no
shared backend base class or inference weight-cache lifecycle. See the
[inference source map](../tierweave/inference/README.md) and
[modeling backend guide](../tierweave/modeling/backends/README.md).

The root `tierweave` initializer exports only `Lane`, `Task`, `TaskContext`
and `TaskGraph`. Public APIs for the other components are explicit exports of
their subpackages. Internal implementations generally import leaf modules to
keep dependencies visible. PyTorch imports are deferred to methods that use
tensor execution; importing a public package does not initialize a backend or
distributed state.

Ordinary imports of `core`, `resharding`, `orchestration`, `communication`, `runtime`, `compiler`, `configuration`, `benchmarking`
and `modeling` do not load `training`, `inference` or PyTorch. Importing inference
also leaves Torch, optional kernels and training unloaded. Training contracts, adapters
and planners are imported from their training-owned modules. The structure
checker enforces these dependencies without special compatibility exceptions.

### Training feature boundaries

`scripts/check_structure.py` enforces `TRAINING_DEPENDENCIES` for explicit
imports between training features. Imports within the same declared feature are
allowed; the table lists the other training features each may import.

| Feature | Other training features it may import |
| --- | --- |
| `optimizers` | None |
| `adapters` | `optimizers`, `policy` |
| `state` | `optimizers`, `policy` |
| `checkpointing` | `state`, `optimizers` |
| `pipeline` | `state` |
| `planning` | `optimizers`, `pipeline`, `state` |
| `policy` | `adapters`, `optimizers`, `state` |
| `compilation` | `adapters`, `optimizers`, `pipeline`, `policy`, `state` |
| `engine` | `adapters`, `compilation`, `optimizers`, `pipeline`, `policy`, `state` |
| `inspection` | `adapters`, `compilation`, `engine`, `optimizers`, `pipeline`, `policy`, `state` |

For example, state cannot import engine, compilation cannot import inspection,
and adapters use the gradient/weight protocols rather than a concrete store.
Adapters bind declared TP regions to optimizer metadata; planning consumes
optimizer state schemas and complete-unit task descriptions. Neither imports
an optimizer executor or takes ownership of numerical state.
Adding a feature or dependency requires updating the rule table and reviewing
its ownership. Policy contracts are used by state and adapters; policy
resolution also consumes their metadata. These package-level relationships are
allowed, while concrete module import cycles remain forbidden.

Only the public `training` initializer and compatibility `training.contracts`
facade may aggregate feature implementations without these restrictions.
Internal feature code must not import either aggregate facade, even for an
otherwise permitted symbol; it must name the owning module. Feature-level
initializers obey the same rules as their other files. External callers,
examples and tests may continue to use the public facades.

The checks cover absolute, relative, star and statically resolved dynamic
imports, including imports inside functions. Implicit Python ancestor-package
loads are included in cycle detection but are not mistaken for explicit
facade use. This source check does not infer arbitrary runtime attribute access
or evaluate imported code.

`training.planning` stays alongside `training.adapters`: planners choose pipeline
partitions, bucket ownership and storage layouts, while adapters translate model
and kernel interfaces into training invocations. Bucket planning exposes one
`plan_bucket_layout` entry point; private functions in the same file handle
packing, owner assignment and storage layout. Its optional `optimizer_shard_groups`
mapping partitions a parameter replica group without changing logical parameter
keys or splitting matrices. `state.ownership.OptimizerOwnership` records the
subgroup owners; `state.layout` validates replicated state arenas and projects the
required subgroup/owner groups and CPU communication routes.
`compilation.updates` synchronizes owners, accounts norm once per logical
parameter and publishes within subgroups. The internal
[`compilation.owner_transfer`](training_sharding.md#whole-owner-transfer) path
combines transfers across direct AdamW owners. [`state.sliced`](training_sharding.md#sliced-adamw)
describes the valid intersections when keys cross owner boundaries.
`state` owns initialization and checkpoint agreement. See
[optimizer sharding scope](optimizer_sharding.md) for the public setup API.
PP and VPP share profile accounting
but retain their distinct schedule and memory models.

Generic certification belongs in `compiler.validation`: it inspects dependency
metadata, merges matching communication endpoints and checks the complete graph.
It does not decide when backward, clipping or publication should occur. Those
decisions belong to `training.pipeline.schedules`, `training.pipeline` and
`training.compilation.joint`.

[Collective coalescing](collective_coalescing.md) follows the same ownership
boundary: training proposes batches of its typed DP collectives; generic graph
metadata records batch membership and completion; compiler certification checks
the agreed rank descriptions; runtime submits and retains the batch through
actual completion. Batch planning does not inspect Python action closures or
introduce a dependency from runtime/compiler into training.

Reusable scheduling follows the same split. `core.graph` caches immutable
action-free graph analysis, and `runtime.executor` maintains ready tasks using
submission/completion dependencies and resource admission. `training.engine`
owns the bounded template cache, registered phase selection and distributed
selection/certification protocol. `training.compilation.bindings` attaches current
batches, loss, version and stream event to a fresh graph copy; cached templates
do not own those execution values. See [reusable schedules](scheduling.md) for
phase compatibility and lifecycle rules.

Shared arenas expose locked version reads/writes without changing their payload.
Training decides when a shared gradient arena is cleared, including new-step
accumulation and checkpoint restore. Runtime retains allocation, locking,
visibility and completion mechanisms. `Lane.AUX_COMPUTE` is an independent
accelerator compute stream; training assigns optimizer and gradient-statistics
work to it without making the runtime aware of update policy.

`training.policy.config` defines `EngineConfig`, `training.pipeline.config`
defines `PipelineConfig`, and `training.compilation.contracts` defines step
input/result and compiled-plan records. The small `training.contracts` facade
re-exports those classes; imports from `training` and `training.engine` remain
available, including legacy engine pickle globals.
The engine checks current lifecycle and mutation guards, then supplies an
explicit `StepCompileRequest` to `training.compilation.step`. That compiler
combines blocks, PP, optimizer work and publication into one graph without an
engine reference. Runtime actions capture only the storage and execution data
they need; a dynamic template does not retain its compilation request or input
batches. `training.compilation.validation` checks resolved metadata without
owning a store or communicating with other ranks. Certification and cache state
remain in the engine.

Generic configuration code has no training dependency. `training.policy.options`
registers the engine's actual controls, and `EngineConfig` consumes that schema's
defaults and rules. `training.inspection.configuration` resolves candidates and
delegates to `training.inspection.preview`, which constructs metadata stores and
invokes the existing engine compiler. The engine never imports the
preview/candidate adapter. Generic
`compiler.preview` strips executable actions and validates complete rank graphs;
it does not infer training policy or perform runtime measurements.

`training.planning.partition_pipeline` and `search_pipeline_plans` require a
`schedule_factory` keyword argument. The factory returns the training-owned
`PipelineScheduleView` protocol. Applications pass
`training.make_1f1b_schedule` for the implemented policy. The planners keep their
explicit schedule input and describe forward/backward training workloads;
moving them does not add a new scheduling policy.

Both placement planners use `training.planning.profiles` and
`training.planning.cost_model` for
shared-parameter affinity, typed `SegmentProfile` summaries, H2D/PP traffic,
per-dtype streaming windows and optimizer workspace. Ordinary PP and VPP retain
their own search objectives and schedule-dependent memory aggregation; shared
statistics do not imply identical liveness or boundary-buffer models.

VPP follows the same separation. `core.PipelineLayout` owns the immutable
logical-to-physical mapping and invocation registry. The virtual planner accepts
the training `VirtualPipelineScheduleView` returned by
`training.make_interleaved_1f1b_schedule`; it evaluates boundaries without
allocating tensors. The training compiler consumes the resulting
layout and stage costs. Its `RankLoweringContext` owns shared prefetch/gradient
dependencies, retained-cache lifetime and retirement state; chunk lowerers own
their local invocation records. `FunctionalStageLowerer` coordinates those
chunks through composition and delegates ordinary PP to its one owned chunk.
Neither placement nor chunk lowering creates another
physical communicator topology or parameter store.

## Actual weight and training-state composition

`runtime.WeightStore` owns physical computation-weight CPU backing, optional resident device
copies, streamed weight leases, staging buffers and publication versions. It
does not allocate gradient buffers, FP32 master weights or optimizer moments.
`WeightSpec` identifies the publication source, residency and physical storage
dtype. Encoded payloads and scales occupy ordinary separate tensor entries;
their mathematical interpretation belongs to the component/kernel owner.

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
The weight store tracks published, device, backing and pending versions and
blocks readers until publication commits on sources and receiving replicas.
Resident publication may leave CPU backing stale; explicit drained host reads
materialize it through runtime, and training snapshots select that boundary.
Training checkpoint
metadata and optimizer restore remain in `training.state`; drained weight
restore belongs to `runtime.weights`.

`inference.weights` owns canonical computation-parameter admission and loading;
model recipes own external format/configuration interpretation and tied-source
normalization. Training retains complete checkpoint restore semantics. Both
consume the existing `core` and `runtime` layers; independent `WeightStore`
instances permit separate physical storage without a new shared checkpoint
hierarchy. [Live weight handoff](../tierweave/orchestration/README.md) connects
training and inference groups within a distributed world. The [loading contract](inference_design.md#loading-compute-weights)
defines source validation, frozen buffers, ownership and version limits.

CPU gradient offload keeps the same boundaries: `training.policy.offload` resolves
block choices to one placement per unique parameter before allocation;
`training.planning.buckets` derives accumulation-group intersections and representative ranks
from explicit replica groups. `core.topology` describes domains independently
of physical hosts and logical parallel coordinates. `runtime.host_memory` owns
the backend contract, shared mappings and locks,
while `runtime.distributed` consumes the resulting `CpuCommunicationPlan` and
executes CPU routes and setup/restore metadata exchanges. It does not import
training layout contracts. Training retains gradient readiness, optimizer math,
checkpoint validation and publication dependencies. CPU and device update
paths share these existing contracts rather than introducing another optimizer
or parallelism framework. See [CPU offload](cpu_offload.md) and
[resource topology](resource_topology.md).

Locality planning keeps coherent capability domains separate from selected
accumulation groups and records each persistent CPU arena's target endpoint.
Backend admission decides whether that target/strict locality can be honored.
`training.compilation.resources` binds declared path resources to the existing task graph;
`runtime.executor` retains its per-rank capacity mechanism. It adds neither a
network router nor a distributed resource-lock service.

`training.adapters.FunctionalBlock` consumes `core.WeightView` rather than a concrete
runtime lease type. Its backward method accepts `training.GradientSink`, using only
`parameter_version(key)` and `accumulate(key, gradient)`. `ParameterStore`
implements that protocol. The adapter has no import of training state or
optimizer code.

`core.storage.StorageArena` validates storage geometry, dtype, rank visibility
and allocation endpoints. It does not require a gradient, master or optimizer
arena. `training.state.layout.PersistentBufferSpec` adds training roles and projects
its generic arena through `.storage`; `BucketLayoutPlan` retains the existing
training-specific completeness, ownership and precision checks. Its
`cpu_communication_plan()` projects only the groups, payloads, representatives
and roots needed by the runtime. The source layout signature is an opaque
identity in that projection; the runtime also validates and identifies the
route contents independently.

## Public API examples

Training callers import components from their owning packages:

```python
from tierweave.core import ParallelMesh, TensorSpec
from tierweave.runtime import Communicator, Executor, ProcessGroups, Residency, TorchBackend
from tierweave.training import (
    EngineConfig, Invocation, Microbatch, OptimizerConfig, ParameterPlacement,
    ParameterSpec, ParameterStore, PipelineConfig, TrainingEngine,
)
from tierweave.training.adapters import FunctionalBlock
```

Planning explicitly receives the training schedule policy:

```python
from tierweave.training.planning import partition_pipeline
from tierweave.training import make_1f1b_schedule

placement = partition_pipeline(
    parameter_profiles,
    invocation_profiles,
    placement_config,
    schedule_factory=make_1f1b_schedule,
)
```

Graph inspection and cost simulation use the compiler and benchmarking APIs.

```python
from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.benchmarking import ProfileDatabase, simulate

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

The original source-only refactor did not execute these snippets. They document
imports and composition, not numerical validation. Constructing tensor stores
or a PyTorch backend still requires an existing PyTorch environment; see
[validation](validation.md) for the recorded checks.

## Public API owners

Use `training` for training contracts, configuration and the engine,
`training.adapters` for module adaptation, `training.planning` for placement,
and `training.optimizers` for optimizer algorithms. For example, optimizer
state initialization is `get_optimizer(config).initial_state(master, config)`.

Generic `WeightView`, `ParameterRegion`, `StorageArena`, `PipelineLayout` and
graph/communication contracts live in `core`; shared precision atoms remain in
`core.precision`. Component placement uses `OffloadPolicy`; gradient precision
uses `PrecisionPolicy`. Apply both through `apply_block_config` before planning
or allocating storage.

## Static architecture validation

Run the source checker without importing the framework:

```sh
python3 scripts/check_structure.py
```

It parses and compiles source without executing it, resolves internal modules
and names, checks exports and dependency cycles, enforces the package-layer and
training-feature dependency tables, and detects undefined global references.
It checks the [CUDA backend ownership rules](cuda_dependencies.md#backend-ownership-rule),
eager imports of PyTorch and optional kernels, and source/text whitespace.
The checker itself imports or runs no framework module, test, example or
training action. Runtime and numerical validation need the appropriate
provisioned environment as described in [validation](validation.md).

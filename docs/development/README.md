# Development guide

This guide defines development rules for TierWeave. Start with the
[package boundaries](../package_structure.md) and the relevant package README;
use the [documentation index](../README.md) to locate the feature's contracts.
Package READMEs identify source owners and entry points. Feature documents
describe behavior; [validation records](../validation.md) describe what was
actually checked.

## Working rules

Use these guides together when changing the project:

| Decision | Guide |
| --- | --- |
| Which principles guide an architectural decision | [Design philosophy](design.md#design-philosophy) |
| Where to add a compute operation, communication operation or model module | [Registration and ownership](design.md#register-extensions-with-their-owners) |
| Where code belongs, when to introduce an abstraction, and what a refactor should remove | [Design and change boundaries](design.md#one-framework-explicit-owners) |
| How to justify a shared optimization and preserve ordering, memory and completion | [Safe optimization and performance evidence](optimization.md) |
| How to admit a registered implementation to a shared workload, check numerical alignment and measure completed work | [Benchmark comparison rules](optimization.md#benchmark-comparison-rules) |
| How to scope work, manage experiments, validate and deliver changes | [Development workflow](workflow.md) |

These are accepted development rules, not a list of implemented features or a
request to implement future designs. The detailed contracts below complement
them; feature support and measurements remain in their owning documents.

For work that spans owners, the [change impact proposal](change_impact.md)
connects these rules to the training, inference and benchmark development
plans. It includes a [worked attention example](change_impact.md#example-across-training-and-serving).

## Contents

- [Working rules](#working-rules)
- [Ownership](#ownership)
- [Repeated execution](#repeated-execution)
- [Step-dependent behavior](#step-dependent-behavior)
- [Cache contracts](#cache-contracts)
- [Boundaries and guards](#boundaries-and-guards)
- [Mathematics and external dependencies](#mathematics-and-external-dependencies)
- [Validation](#validation)
- [Documentation maintenance](#documentation-maintenance)

## Ownership

Place reusable mechanisms in the layer that owns their semantics. Keep
backend-specific requirements with the component or adapter that understands
them. Add a shared contract when callers need it, and make specialized
implementations consume that contract. Do not dispatch on backend names inside
generic storage, graph execution or training-state code. Follow the
[CUDA backend ownership rules](../cuda_dependencies.md#backend-ownership-rule)
for native device operations, optional imports and capability checks.

Internal imports use the owning leaf module; package initializers expose APIs.
Follow the [dependency rules](../package_structure.md#dependency-rules), including
training's feature boundaries. Keep component folders organized by function,
with implementations of the same mathematical family together; see the
[modeling source map](../../tierweave/modeling/README.md).

| Responsibility | Owner |
| --- | --- |
| Tensor-free immutable descriptors and observable metadata mappings | `core` |
| Graph snapshots and per-execution binding mechanism | `core` |
| Streams, completion, storage slots, allocation recipes, transfer mechanics | `runtime` |
| Generic graph certification and inert execution descriptions | `compiler` |
| Configuration schemas and declared capability metadata | `configuration` |
| Editable sample experiments | [`examples/benchmarking/defaults.json`](../../examples/benchmarking/defaults.json) |
| Built-in comparison declarations, input setup and independent equations | The operation's own [component registration](../../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison) |
| Composed workloads, workflow-specific inputs and reference calculations | Caller code or [`examples/benchmarking/`](../../examples/benchmarking/README.md) |
| Benchmark schema, workload registration, suite execution, timing, scoring and structured reports | [`tierweave.benchmarking`](../../tierweave/benchmarking/README.md) |
| Model computation and kernel input/layout requirements | `modeling` |
| Reusable native computation, quantization and operand-layout implementations | `modeling/backends` |
| Tensor-free model-state geometry and computation-view protocols | `core/model_state` |
| Cached-call execution, weight readers, completion and rollback | `inference/engine` |
| Logical sequence lengths, page assignments and append reservations | `inference/state` |
| Generation jobs, retained sessions, request scheduling and replica routing | `inference/serving` |
| Canonical compute-weight loading and inference target validation | `inference/weights` |
| Model-to-inference admission, schema guards and prepared calls | `inference/adapters` |
| Paged tensor access, cache-specific kernel/workspace integration and transports | `inference/backends` |
| Native Torch compilation, artifacts and preparation completion | `runtime/backends/compilation` |
| Prepared Torch parameter/buffer injection and module calls | `runtime/backends/module` |
| Registered communication implementations and external transport adapters | `communication` |
| Precision resolution and training admission | `training/policy`, `training/engine` |
| Parameter/gradient/optimizer storage and publication epochs | `training/state` |
| Training snapshots, checkpoint providers and coordinated resume | `training/checkpointing` |
| Optimizer mathematics and its structural plan | `training/optimizers` |
| Training module admission, autograd/replay and backend completion adaptation | `training/adapters` |

The source maps for [runtime](../../tierweave/runtime/README.md),
[modeling](../../tierweave/modeling/README.md) and
[training](../../tierweave/training/README.md) locate the implementation files.
The architecture checks in `scripts/check_structure.py` enforce source
dependencies; they do not prove correct ownership of arbitrary behavior.

Inference engines consume an adapter contract. Model-family discovery and
component admission stay in `inference/adapters`, just as training adapts models
from outside. Modeling consumes explicit computation-state protocols; it must
not require an inference allocator, concrete paged view, request phase or kernel
workspace. Backend preparation owns native-device interpretation and optional
kernel resources. Sharing parameter injection does not move training policies
or inference cache policy into the shared runtime.

Inference resource preparation runs at setup or explicit inspection, not per
token. `engine.resources` combines adapter declarations with weight/KV geometry
and bounded call payloads, and reuses the production graph builders plus shared
compiler preview. The engine enforces the same local capacity calculation
before allocation; distributed setup first creates a small control allocation
to agree planning failures. No new per-call vote or task split follows from
adding a resource report. Online admission only checks current page availability
and the prepared batch/token limits. Keep request/cache policy in inference;
training's gradient, optimizer and forward/backward cost model remains separate.

Report known persistent payloads, call capacities, host bytes, caller reserves
and unknown backend costs separately. A successful declared-budget check is not
a proof of total peak memory. Borrowed-storage padding, external model/source
tensors and later serving transport need explicit scope and allowance. Adapter
memory descriptions use shapes/dtypes and native backend sizing helpers without
allocating tensors or loading optional libraries. Unknown lazy prepared storage
must not inherit a zero from an unprepared backend's current `nbytes`. Keep
preview metadata independent of model, tensor, group and action lifetimes.

Separate implementation ownership from prepared-instance ownership. Reusable
Linear/MoE kernel calls, quantization and native operand layouts belong to
`modeling/backends`; their CUDA checks and optional imports stay in those backend
files. They consume an explicit device and tensors, without requiring runtime
device-operation objects, an engine, a weight lease or request state. Inference
adapters create and hold selected instances, bind their weight version, count
derived storage and release resources only after completion. A kernel's
prefill/decode mode declaration does not by itself make its implementation
inference-owned or imply training backward support.

Apply the same boundary to TE Attention and DeepGEMM grouped computation.
Components retain logical parameters, mathematical composition, layout and
capability declarations. Native helpers own library loading, device/precision
guards, operand conversion and mathematical forward/backward. TE's fused CP
call remains complete; DeepEP dispatch/combine remain in `communication`.
Training adapters own invocation/recompute, resource retention and completion,
including failure cleanup. Helpers need only their concrete computation inputs;
they do not need GPT configuration, a universal backend base class or the
FlashInfer weight-cache lifecycle when no derived weight cache exists.

Keep cache-specific adaptation in inference: the paged FlashInfer attention
backend translates page tables, lengths and phase into native plans and bounded
workspace. Modeling consumes its explicit computation-state interface. Existing
kernel precision declarations, capability guards and supported modes remain
authoritative when source files move between these owners.

Within inference, keep execution transactions in `engine.execution` and graph
construction/certification in `engine.graph`. Logical cache ownership belongs
to `state.cache`; its append reservation remains part of the same atomic state
transition. Serving's scheduler owns requests and retained sessions together.
Generation parameters, events, results and handles live in `serving.generation`
for direct reuse by routing and connection transport. Moving code into feature
packages must preserve one owner for each mutable state machine, including
completion, cancellation and retirement ordering.

Prepared model snapshots and attribute-access plans belong to
`inference/adapters/guards.py`. Construct them once, reuse prepared layout
records for parameter binding, and keep live checks against their original
expectations. The adapter continues to own parameter injection and frozen
buffer/kernel lifecycles; a guard object does not own invocation tensors or
weight leases. Public inference exports come from the package initializer,
while internal imports name the owning leaf directly.

Distributed inference adapts model-declared communication and parameter
sharding; it does not import training adapters or infer a partition from a
parallelism degree. Describe parameter, activation-token and cache-head layouts
together. Reuse `core/parameter_sharding` for computation-weight coordinates and
`core/model_state` for the local cache geometry. Model components implement their
collectives through `communication`; inference adapters admit the supported
combination and bind a whole-call completion contract to the shared runtime.
Native process-group operations, device-dependent control buffers and completion
registration belong in `inference/backends`.
GPT communication admission requires registered, nonempty native TP/EP
communication contracts for both prefill and decode. Group attributes and a
signature alone cannot establish current-stream completion. Custom local
computation remains extensible without acquiring a distributed completion claim.

Distributed inference uses explicit `DistributedExecution` metadata. TP has
local weight/KV-head shards; native EP has declared complete-expert ownership
and assigns replicated token rows once before dispatch/combine. Their public
token and logit boundaries are replicated, and both may share one native group.
Basic PP adds `PipelineExecution` over the shared `PipelineLayout`: modeling
constructs only each declared stage, adapters admit its local weights/cache and
global schema, and inference graphs own forward stage order. P2P/broadcast
adaptation stays in backends and every native Work remains runtime-tracked.
It currently requires one path, one chunk and at least one block per rank;
custom composition, cross-stage shared state, stage-local TP/EP, virtual stages
and overlap need their own contracts. Training's pipeline schedules are unchanged.
CP has degree one and SP is disabled for cached execution.
Do not expose configurable SP/CP execution until token redistribution, positions,
history ownership and the corresponding collectives are implemented together.
The engine API is collective over its declared group: callers provide the same
operation order, sequence identities and tokens on every member. Distributed serving
has one scheduler and sampling owner on group-local rank zero; other members
execute its create/release/prefill/decode/stop commands. The serving worker loop
owns this policy, while the backend reuses shared communication for bounded
typed command transport. A caller-owned public distributed Store notifies idle
workers before they enter tensor collectives. Tool waits must not occupy a GPU
or consume the model process group's timeout. Do not discover a Store through
Torch's private process-group helpers or create a second group implicitly.

DP serving routes requests to independent replicas, each of which may own a
TP, EP or PP execution group. This is inference request policy, not training data partitioning or a
model-level collective. Session identity remains attached to the replica that
owns its KV until explicit release. Accepted requests and retained sessions do
not silently migrate or replay after failure. The router borrows endpoints
exclusively so its bounded pending/active counts reflect actual admitted work.
A remote endpoint adapts a caller-established trusted connection; it does not
spawn processes, create groups, move KV or choose a replica.

Public result cancellation does not prove that execution or release completed.
Serving handles expose a separate retirement acknowledgement; routing keeps
request identities and capacity until that acknowledgement completes. A failed
acknowledgement reports unconfirmed cleanup, not reusable cache storage. Session
continuations retain their existing cache after successful job retirement.
Borrowed engine/group/Store ownership remains explicit at shutdown. Training and
inference may reuse these distributed mechanisms without sharing state policy;
online weight synchronization and rollout coordination are separate future work.

Agree admission and current call inputs before entering model collectives, and
publish cache lengths only after completed execution and group agreement. Local
admission failures must undo reservations and weight readers on all participants.
After execution starts, failures invalidate the engine; safe rollback and release
still require confirmed runtime completion. A collective timeout or a rank that
never participates is not an ordinary recoverable request error. Preserve
quarantined resources when completion cannot be confirmed. Graph certification
and runtime fused completion describe execution order; they do not recover a
failed native communicator.

Inference loads compute weights against an already declared adapter. Model
recipes own configuration decoding, source-name conversion and validation of
duplicated tied weights; buffers must be initialized before adapter construction
and remain part of its frozen execution state. The weight loader consumes the
adapter's canonical unique parameter names, not an arbitrary model `state_dict`
containing aliases or buffers. Training checkpoint resume separately owns master
weights, optimizer state, RNG and progress. Neither side imports the other's
state-management code. Distributed loading consumes rank-local weights directly.
Cross-layout loading uses the [shared reshard planner](../../tierweave/resharding/README.md)
with declared global identities and coordinates. Online publication also
requires source-version stability and coordinated activation on the target.

Reuse existing `core` contracts and `runtime` storage, transfer and completion
mechanisms. Shared implementation does not require training and inference to
share a store or memory: separate deployments can own independent `WeightStore`
instances. Borrowing one store requires compatible local execution and an
explicit weight version. Add shared
mechanisms when both consumers need them rather than creating a shared
checkpoint package or placeholder coordination API in advance. The
[inference loading contract](../inference_design.md#loading-compute-weights)
defines the implemented format, ownership and version limits.

Use the [CUDA dependency map](../cuda_dependencies.md) when reviewing device
migration work. Update it when moving a native operation or device assumption;
checkpoint interfaces and saved-state compatibility are part of that map.

## Repeated execution

Execution code has three phases: prepare a validated description, execute it
with current inputs and bounded guards, and invalidate or rebuild it when its
structural contract changes. This applies to all components and backends.

Resolve module topology, parameter aliases, layout membership, communication
routes, precision recipes, optimizer plans and transfer geometry before repeated
execution. Cache hits must not repeat discovery, serialization, sorting or plan
construction for unchanged metadata. A local invocation must not scan all model
parameters, packs, process groups or graph nodes.

## Step-dependent behavior

Freeze the structure of each declared execution variant. Keep values that may
change each step in its typed runtime controls, resolved into a fresh immutable
`StepContext`. Register another phase for different structural choices and
resource/communication requirements. Rebuild storage for changed parameter or
optimizer-state layouts. See the [step behavior contract](../step_behavior.md).

Do not infer algorithm behavior from step numbers in generic runtime code.
Algorithms consume declared controls in their math; the caller selects phases.
Static plan/schema/cache-key construction must not depend on ambient step
context. Neither current controls nor context objects belong in reusable graph
templates. Forward/recompute/backward must use the same saved control snapshot.
Custom autograd functions save backward controls explicitly instead of relying
on Python context propagation across arbitrary threads.

RNG declarations cover all allowed control values. Global no-update behavior
uses the explicit phase policy; zero gradients or learning rates do not imply
that optimizer state and counters remain unchanged. Preserve separate training
epochs and optimizer update counts. Validate both changed math on a warm cache
hit and unchanged state on a no-update step, including distributed agreement
and the next shared-memory gradient epoch.

## Cache contracts

A cache documents five things: its owner, key, invalidation rule, memory bound,
and retained references. Prepared descriptions contain names, dimensions,
offsets, dtype objects, topology and immutable requirements. Invocation-specific
autograd leaves, gradients, completion events and step tensors remain owned by
their invocation or lease.

`core.cache.VersionedDict` owns its metadata mapping and increments `revision`
on public membership/reference changes. Copies and readonly snapshots share
storage until a write. Mutating objects stored inside the mapping needs their
own guard; the mapping revision does not certify tensor storage or numerical
contents. Raw writes to private implementation fields are outside the contract.

`TaskGraph` uses observed task-map and policy mutations to cache signatures and
backend requirements. Immutable Task metadata is shared across executions.
Binding a run creates fresh execution state without recreating every Task.
Native backends receive this binding through TaskContext; direct calls to
`graph.tasks[key].action(context)` use a lazy bound-action view of the current
execution. This is an active calling convention, not a deprecated import alias.
Graph copies preserve membership isolation through copy-on-write storage.

Use `core.task_values.TaskValue` only for pure dependency joins, aliases and
exact tuple/list projections with exact integer indices. Attribute and mapping
lookups remain ordinary actions: descriptors, metaclasses and even keys in a
built-in dict may invoke user code. Reject unsupported projections without
executing their lookup; do not scan objects or mapping keys on the hot path.
Graph preparation caches eligible declarations and includes their selectors in
the execution signature; it never infers purity
from a task name, zero duration or a previous result. Runtime captures each
current reference once and preserves its dependencies and consumer lifetime.
The supported path omits native submission, not logical ready/admission order,
capacity accounting or completion conditions. Resource, communication, fused and
unknown backend behavior retain ordinary execution. Backend subclasses default
to ordinary submission; overriding `supports_task_values` explicitly promises
that omitting the whole native submission loses no hooks, work or resource
obligations. The capability is checked once per execution with prepared
candidates; empty candidate tables skip that query. Executions without eligible
candidates skip logical completion allocation, candidate lookups and polling
filters within the same executor. Select this path anew for each execution,
without caching backend eligibility or duplicating scheduling/lifetime logic.
The capability owner must also reject unknown subclasses, preserve device
eligibility and complete dependency forwarding; unregistered internal streams
or asynchronous work violate the existing runtime contract.
Reader updates, cleanup, validation and version publication are effects, not
empty tasks. Device-specific
eligibility and dependency expansion stay in backends; CUDA requires explicit
scheduling metadata. Step controls and data-dependent outcomes remain current
execution inputs, never cached branch decisions.

Torch module structure needs a different guard: ordinary module dictionaries
are externally mutable. Cache the known module/attribute locations and compare
the relevant references or structural fields, rather than rediscovering the
tree. Custom dynamic declaration providers retain validation unless they supply
an explicit immutable contract. Disabling `strict` or tie handling alone is not
a substitute for proving parameter coverage and alias equivalence.
Prepare attribute-access and comparison strategies as well as attribute names.
An access shortcut needs evidence for Python class/descriptor semantics; when
that evidence changes, use normal lookup against the original expected values.
Plain mutable dictionaries still require live content checks unless mutations
are reliably observed. Do not cache a successful validation without an
invalidation rule.

For storage, distinguish a static recipe from an allocation. A recipe can cache
shape/dtype variants and offsets. A persistent arena/slot can also cache views
under its lifetime/generation contract. A temporary device allocation must not
be kept alive by a view cache. Lease storage membership can accelerate escaping
alias checks, but must be invalidated when the lease's tensor mapping changes.
Count persistent buffers in memory budgets. Cache geometry independently of
storage, and require an explicit runtime owner and allocation/lifetime evidence
before caching tensor views. Do not retain old step bindings, current inputs,
gradients or graph-connected tensors past their invocation or lease.

## Boundaries and guards

Run full validation on construction, phase registration, configuration changes,
new shape specializations, and explicit diagnostics. On repeated execution use
the smallest reliable guard: immutable descriptor identity, observed revision,
allocation generation, current tensor metadata, or numerical version.

Guard configuration because an explicit contract or known implementation uses
it for computation, layout or prepared execution. A field being a scalar or a
frozen dataclass does not establish that role. Do not freeze diagnostic counters,
logging settings or unrelated descriptions by scanning a module's dictionary.
Adapters resolve declared attribute owners and configuration values at setup,
then check those prepared locations. Custom implementations must declare their
additional computation settings; unchecked mutation is not an execution-control
interface. Existing forward-effect attribute lists may inform configuration
guards without claiming that their RNG proof is valid. See the
[inference adapter contract](../../tierweave/inference/adapters/README.md).

Do not replace an uncached traversal with an equally expensive fingerprint.
Avoid per-parameter lookups that scan every pack or every bucket. Resolve each
invocation's own members and process-group routes ahead of time. Missing caches
must have bounded fallback work and must not silently reuse stale evidence.

The following remain dynamic: input/output shape or dtype where not constrained
by a certified lease, input in-place mutation, released/consumed state, numerical
weight version, publication readers, async completion, collective plan agreement,
and shared-memory epochs under their lock. Dynamic routing results cannot be
reused from a previous microbatch. New RNG exemptions require an explicit
randomness contract; absence of a Dropout module is insufficient evidence.
`core.module_effects.declare_forward_rng` makes this contract explicit;
`declare_composed_forward_rng` requires declarations from every child. The
adapter guards declared scalar attributes and forward implementations. Unknown
external kernels and custom modules keep RNG preservation; forward hooks also
require preservation. Declaration-time evidence uses weak references to bind
the owned implementations and composition dependencies. Changes before adapter
construction make the declaration unknown; changes after admission require
rebuilding the adapter. Hook and child-module order are part of the guard.
This is an opt-in semantic promise, not module-name detection.

Unknown custom modules, allocators, optimizers or backends keep the validated
fallback. A fast path must not guess their semantics from a name or silently
remove hooks, cleanup, collective ordering, or optimizer matrix boundaries.

## Mathematics and external dependencies

Preserve logical parameter identities, aliases, optimizer units, reduction
semantics and declared completion when changing physical layouts or batching.
In particular, concatenating independent Muon matrices changes their update
rule; their mathematical boundaries must survive storage and transfer packing.
Changes to fusion or arithmetic need their own numerical validation at the
declared precision.

Component precision contracts describe external input, weight and output
representations. Internal casts, scaling and mixed arithmetic belong to the
selected implementation; optional recipes and guarantees describe that behavior,
not a framework-controlled per-operation precision plan. Inference adapters bind
prepared computation resources without making modeling depend on inference.
Derived weight copies still need an explicit owner, version/invalidation rule,
bounded storage accounting and completion-safe retirement. Document external
library caches separately when their public API does not expose ownership.

Encoded weights and their scales are real named parameter tensor slots, not a
framework tensor bundle. The component/kernel owner declares their physical
shapes, dtypes, scale meaning and logical input/output geometry. Runtime stores
and leases those slots without interpreting the encoding. Inference declares
each parameter dtype separately from output and KV dtypes; registered buffers
keep their dtype unless explicitly overridden. Encoded activation payloads and
scales use the selected component's explicit call arguments. Do not infer a
quantization recipe, add automatic graph-wide casts or extend training precision
from the presence of raw storage types.

Document optional libraries, supported interfaces and setup in the
[component backend guide](../component_backends.md). Keep those libraries
external to the repository and load them only on selected execution paths.
Shared packages and metadata inspection must retain their documented import
boundaries. Use an existing dependency environment for validation.

## Validation

Use warmed-call tests that fail if named-module discovery, plan construction,
protocol parsing, sorting or serialization unexpectedly recurs. Test both a
cache hit and invalidation, including direct metadata replacement where the API
permits it. Verify outputs/gradients, alias preservation, exception restoration,
retain/recompute, slot reuse and finite/publication fences as relevant.
Do not weaken an existing mutation or error test to make a cache pass.

Run the tests relevant to the changed behavior. For execution changes spanning
layers, run the complete suite in an existing environment, and record any
dependency or hardware skips. From the repository root:

```sh
python -B -m unittest discover -s tests
python3 scripts/check_structure.py
git diff --check
```

Documentation-only changes need link and structure checks; they do not require
rerunning training tests. Static checks use the standard library and execute no
project code. Runtime tests require the applicable existing dependencies; see
the [validation guide](../validation.md).

Timing microbenchmarks supplement these tests; they are not portable pass/fail
thresholds. GPU performance must be measured on the target backend. CPU timing
or fewer Python calls does not establish CUDA overlap or end-to-end throughput.
Kernel fusion and reference backward replacements remain separate mathematical
changes requiring their own numerical and backend validation.
Use the [optimization guide](optimization.md#performance-evidence) for comparison
conditions, path verification and interpretation of host/device timing.

For optional computation compilation, keep parameter installation, leases,
versions, replay policy and completion retirement with their existing owners.
Compile the selected calculation region, not the engine's scheduling/state
transaction. Verify current weights, alias/layout gradients, RNG replay and
exception restoration, plus warm-cache reuse and structural invalidation.
Report full-graph capture, partial compilation and eager execution separately;
a communication declaration does not prove compiler compatibility. Preserve
existing native-backend rejection guards until that backend is validated.

Native graph capability belongs to the selected implementation/condition recipe.
Adapters admit an explicit calculation boundary; CUDA capture/replay mechanics
belong to runtime backends. A set of individually capturable children does not
prove their Python composition capturable. Prepare at a quiescent boundary on
independent scratch; preserve current inputs, host state effects and completed
resource retirement. Geometry misses may select ordinary execution before
submission, but native failures must not trigger an implicit retry. Report known
graph payloads and unknown native pool allocations separately. See
[native computation graphs](../native_graphs.md) for the implemented subset.

Optimizer compilation follows the same rule: training selects an already-ready
bucket segment or complete optimizer task, and compiles its pure candidate math.
One device alone does not establish readiness, ownership or a memory bound.
Preserve per-block offload and independent matrix units; candidate scratch must
not alias authoritative inputs. Numerical step controls are current call inputs,
while phase/layout changes invalidate the prepared calculation. Acceptance,
master updates, communication and publication retain their existing boundaries.
The [training block compile contract](../gpt.md#optional-block-computation-compilation)
records the initial scope without making one model block the permanent maximum
compilation region.

For replicated optimizer state, agree calculation choices within each logical
replica group, including corresponding HSDP shards; unrelated shards may differ.
Training selects fixed compiler choices from replica ownership; the native
backend implements their translation into compiler options. Artifact export
consumes those options without selecting a profile itself. Admit these choices
during setup, not with a new collective inside each optimizer call. Compile
corresponding replicas from one nonduplicated
source copy of the layout: each source rank compiles its own buckets/tasks and
the replicated ranks load those native artifacts. Keep artifact serialization,
device relocation and guarded loading in `runtime/backends/compilation`; training
owns source selection and coordinated preparation through the state's
`prepare_optimizer_artifacts()` entry. A cache dump does not establish executable
identity, and a follower must not silently recompile on a guard/cache miss.
Preparation uses independent bounded scratch with the production input layouts;
it must neither warm up on authoritative state nor retain invocation tensors.
An explicit drained replica audit may stage state
and communicate, but must not modify numerical state. Checkpoint replica-value
validation is a separate persistence policy; disabling it must retain structural,
version and step checks. State reconciliation belongs to an explicit training
recovery policy, never an implicit checkpoint or diagnostic side effect.

## Documentation maintenance

Keep the root README focused on project scope, quick start and reading routes.
Use package READMEs for file responsibilities and feature entry points. Put
shared development rules here, detailed behavior in its owning feature document,
and measured results in the validation record.

Every maintained source directory under `tierweave/` must contain a `README.md`,
including the package root and nested directories. Create it in the same commit
as a new directory. Generated output and cache directories such as `__pycache__`
are outside this requirement.

A directory README must provide:

- Its responsibility and the boundaries with neighboring modules.
- A short, linked index of implementation files and child directory guides.
- The main entry points and where to start for common changes.
- Links to the parent guide and authoritative feature documentation.

Keep the guide proportional to the directory: a small directory may need only
a few lines. Read the relevant directory guide before opening implementation
files, then follow its links for the current task. Modes, precision combinations,
communication groups and backend applicability remain authoritative in code
registrations; READMEs should point to those declarations or query interfaces.

Framework source and package READMEs must not link to or direct readers to
`examples/`. Model examples and documentation should link to the framework APIs
and source maps they explain.

Keep experiment files and benchmark execution outside production packages.
Component registrations may declare comparison defaults and a trusted input
factory. Keep the factory dormant during import and ordinary model execution.
Document maintained comparisons in the [coverage inventory](../benchmarking.md)
and link their settings and reference calculations from the
[benchmark examples](../../examples/benchmarking/README.md).

When adding, moving, renaming or removing source files or directories, update
their READMEs, parent indexes and affected links in the same commit. Review
directory coverage and validate relative links alongside the change. Prefer
links to the authoritative explanation over copying the same contract into
several READMEs. Label implemented behavior, optional backend requirements and
future designs explicitly. A reader should be able to reach the relevant code
and contract without reading every package document.

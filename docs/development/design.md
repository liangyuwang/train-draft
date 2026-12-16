# Design and change boundaries

These rules guide new code and refactors. The [development guide](README.md)
contains detailed contracts; the [package map](../package_structure.md) records
current owners and imports. A design rule is not evidence that every historical
interface has already been migrated.

## Design philosophy

Six principles guide TierWeave. Apply them together when choosing a public
contract, a storage layout or an execution strategy. The feature guides and
[validation record](../validation.md) describe how far each implementation goes.
The [change impact proposal](change_impact.md) applies them across training,
inference and rollout. The [training sharding proposal](../training_sharding.md)
illustrates how they guide a specific refactor.

### Full-stack LLM support

Design for the life of a model across training, checkpoint recovery, inference,
serving and rollout. Preserve logical parameter identities and committed weight
versions across those boundaries. A training job and an inference service can
choose different layouts, processes and schedules. Share the mechanisms for
[moving weights](../../tierweave/orchestration/README.md) while leaving objectives,
request state and KV cache policy with their respective owners.

### CUDA and NCCL independence

Express shared contracts in terms of devices, participants, operations,
resources and completion. Bind device and transport requirements in the
backend that can check them. Keep CPU execution and metadata inspection usable
without initializing an accelerator. A specialized implementation can require
CUDA or NCCL explicitly. Track remaining assumptions and porting work in the
[dependency inventory](../cuda_dependencies.md).

### Heterogeneous Native

Plan computation, storage and transfers together. Choose the placement of
weights, gradients, masters and optimizer state independently, down to the
block or component. Account for shared host memory, staging space, bandwidth
contention and the time each buffer remains live. A transfer slot becomes
reusable only after its last user completes. Preserve direct execution when
the selected layout already supplies the required data.
See [resource topology](../resource_topology.md).

### Parallelism Composable

Describe which logical elements each participant holds, which contributions
must be combined and which ranks execute each operation. Resolve these facts
per parameter and invocation. For example, experts and dense weights can have
different replica groups within the same pipeline stage. Preserve mathematical
units when repartitioning. Validate the combined layout, collective order and
resource requirements before admitting a combination of parallel strategies.
See [parallel contracts](../parallel_contracts.md).

### Benchmark Native

Design a way to check correctness and measure completed work alongside each
operation. Keep comparison declarations with the owning implementation and
experiment execution outside the production path. Define the numerical reference
independently of the timing baseline. Record inputs, initial state, precision,
environment, completion boundary and exclusions so a comparison can be repeated.
Keep estimates, measured results and untested cases distinct in the
[coverage inventory](../benchmarking.md).

Separate the freedom to explore from the evidence needed to adopt a change.
A warm process can rank candidates cheaply. Before promoting a candidate,
reconstruct it independently from recorded inputs and initial state, check
the actual execution path, then measure the completed workload it claims to
improve. Freeze the reference, evaluation cases and acceptance criteria
outside the candidate's control. Keep rejected results and the baseline
that each decision used. Report time to try a change separately from time
to serve a request or complete a training step.

Apply this principle at each scale, from a kernel or collective to a training
step, a serving trace or a policy rollout. A local improvement earns a local
claim. See the [Benchmark Native development plan](../benchmarking.md#benchmark-native-development-plan)
for proposed checks and evidence.

### Agent Native

Make both development and optimization navigable by people and software agents.
Maintain [source maps](../../tierweave/README.md) that lead from a task to its
owner, contract and checks. Expose supported choices, constraints, effects and
rejection reasons through [queryable metadata](../public_interfaces.md). Use
the production compiler for plan inspection so a candidate can be checked
across ranks before allocating model state.

The [extension rules](#register-extensions-with-their-owners) give an agent
the same starting point as a contributor. From a source map, find a sibling
implementation, follow its format and trace the declarations to every caller
that must change.

An agent can propose a change, compare plans, select experiments and report
the evidence for a decision. Keep validation, resource admission, execution
and publication under the framework's explicit contracts. Preserve the
baseline and record enough context to reproduce a decision or revert a
configuration. Mark unknown costs and unverified capabilities explicitly.
The [proposed gradient diagnostic](../distributed_tensor_semantics.md#feedback-for-contributors-and-agents)
shows how to trace a missing reduction to a component, parameter and group.

Design for four tasks an agent or contributor should be able to complete.

| Task | What the framework should make explicit |
| --- | --- |
| Understand | Trace a named operation or state through its owner, callers, dependencies, tests and source map. |
| Extend | Register a sibling implementation and discover any companion changes to groups, state, adapters or benchmarks. |
| Plan | Compare resolved alternatives before allocation. Identify the affected ranks, resources, reusable state and reasons to rebuild or reject. |
| Optimize | Reproduce a baseline, propose a bounded experiment and follow the evidence from a candidate to an independently verified decision. |

Keep policy proposals separate from execution authority. A policy can rank
placements or propose a batch from a read-only view. The owner checks that
the proposal is still applicable, admits resources and enforces completion
and publication. Preserve direct registration and ordinary execution without
an agent present. The [proposed change analysis](change_impact.md) extends
these rules to changes in code, configuration and state.

## One framework, explicit owners

Keep one `tierweave` namespace. Modeling, training and inference are peers;
shared contracts, execution, communication, configuration and benchmarking remain
independent of their application policies. Share mechanisms where responsibilities
match, not merely because two directories or functions have the same name.
Training and inference can share a mechanism while choosing different schedules,
state layouts and placement policies. Future RL/rollout workloads compose those
owners rather than moving their state into runtime.

Use the existing [ownership table](README.md#ownership) before adding a module.
In particular:

- Shared weight management owns model computation weights. Master weights,
  gradients, optimizer state and update policy belong to training. A generic
  version or lock mechanism must not silently choose a training reset policy.
- Modeling defines computation and explicit state semantics. Training and
  inference adapt models from outside; models must not depend on either engine.
  Cache views remain explicit arguments, with identities that can support
  cross-layer sharing rather than being forced to equal a layer number.
- Inference owns requests and cache policy; runtime owns physical storage,
  transfers and actual completion. A generation job and its retained session
  state can have different lifetimes.
- Shared parallel groups and communication contracts describe participants and
  operations. Components declare their communication needs; adapters admit the
  relevant training or inference execution. Reusing a group does not prove that
  the same distributed algorithm works in both modes.

Each mutable lifecycle needs one owner. Extraction should leave that owner
clear, rather than distributing its state machine among forwarding objects.
Sharing implementation also does not require sharing physical stores, devices
or processes. See [weight and KV boundaries](../inference_design.md).

## Register extensions with their owners

Give each kind of extension a predictable location and format. For a new
selectable model component, register its factory directly in the appropriate
family under `modeling`. A component that fits the existing slot and execution
contracts needs no name-specific branch in the engine or scheduler.

| Extension | Where it belongs | What to declare |
| --- | --- | --- |
| Model compute operation | Define the equation in the [component family](../../tierweave/modeling/gpt/components/README.md#family-file-format). Put native kernel and operand adaptation in [modeling backends](../../tierweave/modeling/backends/README.md). | Document inputs, outputs, gradients and equivalence conditions. Give comparable implementations of the same calculation a shared `operation` ID and an independent reference. |
| Communication operation | Group implementations by semantics in [communication/collectives](../../tierweave/communication/collectives/README.md). | [Register metadata and execution](../../tierweave/communication/README.md#extensions-and-profiling-boundaries) together with `register_communication_implementation(info, execute)`. Specify payload layout, supported conditions, ordering and completion. |
| Model module | For GPT, choose the functional directory, then the mathematical family in [modeling/gpt/components](../../tierweave/modeling/gpt/components/README.md). | [Register a factory](../component_backends.md#register-another-implementation) with `@register_component(kind, name, ...)`. Declare modes, parameter layout, precision, state and communication. Select it through `GPTComponents` or `@use_components`. |

Keep private helpers local. For a new built-in, update the file index, exports
and source map so a reader can find it from its registered name. Check that
catalogue queries expose the declaration without loading optional kernels.

[Trace every communication group](../component_backends.md#trace-a-components-communication-groups).
In the change description, name the participants, the topology code that
supplies the group and the caller that binds it. Say which groups are
reused and update the affected setup and
adapter code alongside the module when requirements change. See the
[MoE and Attention examples](../component_backends.md#when-a-registration-needs-companion-changes).

### Keep operation semantics local

When adding an implementation of an existing operation, ask which contract
would have to change for a shared caller to need an edit. Select behavior
from declared capabilities and resolved plans. Inferring the algorithm from
parameter names, a provider's spelling or the absence of a setting couples
the caller to a particular implementation.

Keep the equation, valid inputs, output placement, state and gradient rules
with the operation. Its comparison also owns the independent check, workload
geometry, admission constraints and logical work count. Share mechanisms such
as binding, resetting operands, converting units and timing completed work.
Use the [GPT family](../../tierweave/modeling/gpt/components/README.md#family-file-format),
[optimizer](../../tierweave/training/optimizers/README.md#algorithm-file-format)
and [collective](../../tierweave/communication/collectives/README.md#operation-file-format)
guides when extending those packages.

Review the ordinary call path separately. A measurement's fallback policy,
diagnostics and resource probes must stay within the
[explicit benchmark](optimization.md#benchmark-comparison-rules).

## Small implementations and useful abstractions

Prefer an existing contract and its owning implementation before adding a new
class, package or wrapper. A new abstraction should enforce a real invariant,
own a resource/lifecycle, or remove meaningful duplication for current callers.
Passing the same arguments through another name is not sufficient justification.
Do not add placeholder APIs or a universal backend base class for hypothetical
future consumers. Keep future plans in design documents until a concrete caller
needs the contract.

Organize files by coherent responsibility. Split when computation families,
state ownership or dependency boundaries become hard to follow; do not use file
length alone or one-file-per-class as a rule. Keep related alternatives together
when that makes selection and comparison simpler. A `utils.py` file does not
override ownership: native-library adaptation, state policy and generic helpers
still need the correct dependency boundary.

Keep public exports intentional and internal imports pointed at their owner.
Prefer a small explicit interface over model-name dispatch, callback inspection
or an opaque object carrying unrelated engine, allocator and request state.
Generic optimization rules are described in [the optimization guide](optimization.md).

## Refactor without accumulating old interfaces

During development, replacing an API, path or responsibility should migrate its
callers, exports, examples, tests and documentation in the same change. Remove
the superseded implementation. Do not add old-path aliases, deprecated-argument
translation, forwarding facades or duplicate entry points merely to preserve
an interface the project has chosen to replace. Retained compatibility needs an
explicit requirement and a documented scope.

A current public re-export, a live calling convention and an ordinary supported
backend path are not obsolete compatibility. Nor does preserving behavior mean
keeping the old source layout. Existing historical compatibility should be
identified honestly when reviewing the affected area; a documentation-only
change does not authorize silently removing it.

Separate structural cleanup from algorithm changes. Preserve current numerical,
state, communication and failure behavior unless the requested change explicitly
alters it. Do not hide a feature expansion, changed default precision or removed
validation inside a file move. Update import/source-map checks alongside moves.

## Composable models and library integration

Keep Component, Block and Model composition open. Replacing an individual
operator is one extension point; cross-component or cross-layer computation
must not be forced into a fixed residual/block arrangement. Scoped component
selection and explicit configuration should reuse the same resolution rules.
See [GPT composition](../gpt.md) and [component contracts](../component_backends.md).

Prefer maintained external kernels and distributed implementations to rewriting
their internals. Preserve a library's meaningful fused calculation or collective
boundary. Adapt its real input/output, parameter, layout, precision and completion
requirements; do not invent unsupported combinations from independent flags.
Declare training, prefill and decode support separately. A mode declaration
alone does not prove cached execution, backward or graph-capture support.

Backend-specific kernel and operand adaptation belongs in `modeling/backends`;
mathematical composition remains in components. Transport adaptation belongs in
`communication`, and storage/stream/capture mechanics in runtime backends.
Cache-specific page/workspace adaptation belongs in inference
backends. Adapters choose and own prepared instances without becoming the home
of native kernels. CPU paths and metadata imports must remain usable without
loading optional accelerator libraries. Capability names such as `cuda_graph`
are inert metadata; invoking CUDA APIs or probing a device is native work.
Keep the [CUDA dependency inventory](../cuda_dependencies.md) current.

Precision contracts describe external inputs, outputs and weight storage.
Internal arithmetic and conversions belong to the implementation; encoded
payloads and required scales remain explicit parts of its contract. Do not
silently quantize, cast or change a training policy to enable a faster kernel.

Automatic selection must be an explicit policy with an explicit override.
Resolve native eligibility during preparation, account the selected resources
before allocation, and keep metadata-only previews free of probes. Known
ineligibility can choose a supported ordinary path before execution; a failure
after native work starts must not silently retry another implementation.

Continue with [safe optimization](optimization.md) and
[development workflow](workflow.md).

# Design and change boundaries

These rules guide new code and refactors. The [development guide](README.md)
contains detailed contracts; the [package map](../package_structure.md) records
current owners and imports. A design rule is not evidence that every historical
interface has already been migrated.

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

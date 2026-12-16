# Step-dependent behavior

Training separates three kinds of change. Each registered phase owns an
immutable `StepBehavior`; each execution resolves a fresh `StepContext`.

| Change | Declaration and lifetime |
| --- | --- |
| Scalar controls inside an existing computation contract | `StepBehavior.runtime` declares typed fields; `train_step(controls=...)` supplies this step's values |
| Fixed algorithm choices, invocation/communication structure or global update policy | Register a separate phase with its behavior, invocations and compatible plans |
| Parameter identities, physical storage, optimizer-state schema or larger memory requirements | Rebuild the relevant storage/engine; a phase cannot resize or reinterpret live allocations |

Runtime controls do not enter the graph cache key. Phase selection and input
metadata still select the template. A cache hit executes current mathematics
with current values; it never caches the result of a step-dependent branch.
See [scheduling](scheduling.md) for phase registration and capacity requirements.

## Declare controls and select a phase

```python
from tierweave.training import StepBehavior, StepField, TrainingEngine

behavior = StepBehavior(
    runtime={
        "aux_weight": StepField("float", 0.0),
        "refresh_statistics": StepField("bool", False),
    },
    structural={"algorithm": "ordinary"},
)
engine = TrainingEngine(store, invocations, executor, behavior=behavior)
engine.register_phase("no_update", behavior=StepBehavior(
    runtime=behavior.runtime,
    structural=behavior.structural,
    update_parameters=False,
))

# The caller chooses the schedule; registration does not create an automatic timer.
for step, batches in enumerate(training_batches):
    phase = "no_update" if (step + 1) % 10 == 0 else "default"
    engine.train_step(batches, loss_fn, phase=phase, controls={
        "aux_weight": 0.1 if step >= 100 else 0.0,
        "refresh_statistics": (step + 1) % 8 == 0,
    })
```

The supplied modules, loss or optimizer must consume these fields; declaring a
field does not itself add an auxiliary loss or update statistics. Runtime
values must stay within the declared precision, state, communication and memory
contract. A branch introducing a new collective, persistent state or resource
requirement needs a corresponding structural declaration.

`StepField(dtype, default, choices=None)` accepts exact plain scalar types:
`"none"`, `"bool"`, `"int"`, `"float"` and `"str"`. Booleans are not integers
for this API; floats must be finite. Optional `choices` constrain the allowed
values. Signatures preserve type and floating-point signed zero. Tensors,
containers and callables are rejected. Omitted runtime fields use their defaults;
unknown names fail admission. Structural values are fixed per phase: an equal
explicit value is accepted, while a different value requires phase selection.
`step_index`, `phase` and `update_parameters` are reserved names.

Mappings are copied and frozen at construction/resolution. Mutating the caller's
dict later cannot change a running step. `register_phase(..., behavior=None)`
inherits the default phase's behavior; `StepBehavior()` explicitly declares an
empty set of controls. Register phases only on a healthy, drained engine.

## Consume the execution snapshot

Modeling and optimizer mathematics can read the tensor-free shared API:

```python
from tierweave.core import current_step_context

context = current_step_context()
coefficient = 0.0 if context is None else context.values["aux_weight"]
```

`StepContext.step_index` is the engine's zero-based successful-step/storage
epoch, and `phase` is the registered variant's name. Neither is the
forward/backward phase name. The context is bound on the actual runtime worker
through action execution, tracked work and finalization; it is reset on exit,
including failures. Standalone calls have no context unless the caller uses
`bind_step_context(StepContext(...))` explicitly. Independent `compile_step`
graphs own their resolved snapshot too; compiling one does not perform
distributed selection or execute it.

`FunctionalBlock` saves the forward snapshot and restores it for recompute and
backward, including retained graphs. Changing an ambient context after forward
does not change that invocation's derivative. Records release their snapshot
when retired; graph templates retain none of these per-step contexts.

Custom autograd functions must save any backward controls on their autograd
`ctx` during forward. A custom backward can use those saved scalar values, or
locally bind a saved `StepContext`. Python context variables do not automatically
propagate into arbitrary autograd workers, new user threads or callbacks. Do
not read a mutable module/global flag again during backward.

RNG-free declarations must hold for every allowed control value. Conditional
dropout is RNG-using even when a particular step sets its probability to zero.
Declare the possible effect so recompute saves/restores RNG correctly. Changing
module attributes or hooks remains subject to the existing structural guards.

## Optimizer updates and successful steps

Built-in optimizer hyperparameters bind to these controls through
`RuntimeOptimizerConfig`, including Muon LR, momentum and Newton–Schulz iteration
count. The engine resolves and validates one immutable config snapshot before
any training actions, shared by task hosts, parameter owners and CPU/device
continuations. See [runtime hyperparameters](optimizers.md#runtime-hyperparameters)
for supported fields, group-specific schedules and checkpoint semantics.

`Optimizer.execute_phase(..., step)` retains its existing per-parameter
one-based optimizer update count. Optimizer math may also read `StepContext` to
implement periodic calculations within its predeclared state and payload
contract. Plan/schema/cache-key construction must not depend on the ambient
step context. `plan_generation` invalidates plan evidence; it does not authorize
changing the engine's allocated optimizer-state schema.

`StepBehavior(update_parameters=False)` explicitly skips all optimizer updates
for that phase. Forward, backward, gradient reduction, configured finite checks
and normal publication/retirement still execute. The compiler omits optimizer
math and its staging. Parameter values, masters, optimizer moments and
`optimizer_step` remain unchanged, including weight decay. Publication advances
the storage epoch so readers and shared CPU gradient initialization work on the
next step. Existing failure handling still applies to nonfinite gradients.

For apply / no-update / apply, model code sees step indices `0, 1, 2` while the
optimizer executes updates `1, 2`. The no-update phase is a successful training
step, with a completed backward; it does not implement gradient accumulation
across steps. `loss_scale` remains positive, and a zero learning rate, zero
gradient or zero update direction must not be used as a substitute for this
policy.

This policy is global to the phase. Per-parameter freezing, dynamically adding
optimizer states and conditional optimizer-plan topology are not provided by
these scalar controls. A phase still references the existing parameter set and
fits the existing memory reservations. No-update phases currently retain normal
gradient/publication communication and existing pool reservations.

## Distributed agreement

For an explicit communicator topology, every training step exchanges both the
schema signature and the effective typed context signature on the existing
control group, including cache hits. Ranks must agree on the phase, successful
step index, declarations, global update policy and effective control values.
Disagreement or an invalid declaration is reported before training actions.
Controls are currently global; rank-local control fields are not supported.

For parameters with multiple optimizer owners, all replicas keep the base
optimizer configuration agreed at store construction. A changed recipe on
even one rank fails step admission before any update, including on a cache
hit. Snapshot capture and restoration enforce the same rule under both
replica validation policies. An equal copy of plain built-in settings is
accepted. Custom settings retain their original instance to avoid depending
on extension equality.
Use `RuntimeOptimizerConfig` bindings for changing rates and other supported
fields. Different parameters can bind different controls. Changing a fixed
recipe requires coordinated store and engine reconstruction. Single-owner
local updates still permit structurally compatible scalar replacements.

The [training example](../examples/training/configs/README.md#optimizer-rules-and-learning-rate-groups)
declares `optimizer.lr` and one `optimizer.<group>.lr` field per named schedule.
Every training rank receives the full set, including ranks without a local
match. [Training previews](public_interfaces.md) accept the same `StepBehavior`
through `TrainingDescription.behavior` and resolve its default values.

Legacy communicators without that topology cannot establish this per-step
agreement and reject nonempty behavior declarations and no-update policies.
Independent compilation does not replace collective agreement or full graph
certification. The behavior schema is a declaration of permitted computations,
not automatic inspection of arbitrary Python branches or hidden communication.

## Source and validation

- [core/step_context.py](../tierweave/core/step_context.py): immutable values and scoped binding.
- [policy/step_behavior.py](../tierweave/training/policy/step_behavior.py): field/schema validation.
- [engine source map](../tierweave/training/engine/README.md): admission, template selection and rank agreement.
- [adapter source map](../tierweave/training/adapters/README.md): saved forward context and replay.
- [compilation/updates.py](../tierweave/training/compilation/updates.py): no-update lowering and publication dependencies.
- [state/publication.py](../tierweave/training/state/publication.py): unchanged publication preparation and epoch guards.

The [validation record](validation.md) distinguishes CPU,
Gloo and optional CUDA coverage. Development requirements, including phase-owned
cache lifetimes, live guards and numerical checks, are in the
[development guide](development/README.md).

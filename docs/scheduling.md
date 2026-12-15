# Reusable training schedules

`TrainingEngine` caches graph templates for repeated training structure. Each
execution still has a fresh task context, completion objects and step bindings.
The cache is local to one engine, with a default `plan_cache_size=8`; eviction
discards a template without changing parameter or optimizer state. The capacity
must be a positive integer and bounds the least-recently-used template cache.

```python
engine = TrainingEngine(store, default_invocations, executor,
                        config=config, plan_cache_size=8)
engine.register_phase("alternate", alternate_invocations,
                      config=alternate_config, block_plans=alternate_block_plans)

result = engine.train_step(batches, loss_fn, phase="alternate",
                           loss_scale=loss_scale, control_group=control_group)
```

The constructor's invocations define the `"default"` phase. Both
`train_step(..., phase="default")` and `compile_step(..., phase="default")`
accept an explicit registered phase. `register_phase(name, invocations=None, *,
config=None, block_plans=None)` records an explicit alternative; it does not
select one from model types or data. Omitted invocations and configuration use
the constructor's default phase; omitted block plans reuse its registry. Phase
names are nonempty and unique. Registration requires a healthy, drained engine,
after the preceding execution has completed its updates and cleanup. Select
another registered phase explicitly rather than replacing `engine.config` or
mutating invocation policies in place.

The constructor and `register_phase` also accept `behavior=StepBehavior(...)`.
This declares typed runtime controls, fixed structural values and the global
optimizer-update policy. `train_step` and `compile_step` accept `controls=...`;
omitted fields use phase defaults. See [step-dependent behavior](step_behavior.md)
for the full contract, no-update steps and forward/backward consistency.

The cache is used by `train_step`. Public `compile_step` builds an independent
graph without exposing or populating the template cache. Metadata inspection
passes `capture_external_stream=False`; it does not capture a device event.

## Template and execution lifetimes

Cache identity follows the selected phase, microbatch count, loss presence and
input/target metadata: type, shape, dtype and device. Parameter layout,
activation policy, communication contracts and scheduling configuration remain
fixed within the phase and engine. A step number, tensor value, loss callable,
loss scale or learning-rate value is not a new graph structure. Changing actual
dependencies or contracts requires a corresponding registered phase or a
rebuilt engine. Descriptor inspection does not infer data-dependent branches
inside a Python module.

A cached template uses stable task IDs under `step/`. Its actions do not retain
the batches, loss function or external CUDA event from the compilation step.
Each execution instead receives a new `StepBindings` containing the current
parameter version, batches, loss callable, loss scale, external event and
immutable `StepContext`. Native backends bind these directly on the execution
worker; direct action callers retain lazy compatibility wrappers. Task metadata
is shared, while asynchronous work and retention lists remain per execution.
The bound graph is never cached. Runtime control values are excluded from the
template key; phase identity selects fixed structural behavior.

The first task waits on the current step's external stream event. Input and
target staging resolve the current batches, and weight/gradient leases and
publication actions resolve the current version. Forward records, retained
autograd graphs, RNG snapshots, transfer leases, gradients and optimizer
results remain execution values; the template owns none of them.

`TaskGraph` separately caches immutable, action-free execution metadata under
its execution signature. This includes dependency information and scheduling
order. Copies and per-step bindings can reuse that metadata; changing task
dependencies, resources or policy changes the signature and rebuilds it.
The executor updates its ready queues on submission and completion. Its
[resource admission](../tierweave/runtime/README.md#resource-admission)
checks current capacity before asking the backend whether a task can run.

Certified FIFO and capacity gates use descending `Task.priority` among
topologically ready tasks, with task IDs breaking ties. Dependencies and the
declared collective launch order take precedence over priority. This keeps
admission waves from defeating the executor's priority before execution starts;
capacity limits and completion-based resource retirement are unchanged. The
priority is already part of graph identity, so changes rebuild and recertify the
prepared schedule rather than selecting a new order from rank-local timing.

## Phase compatibility

Every phase must reference exactly the existing store's parameter keys. Shared
parameters still have one identity, bucket membership, optimizer owner and
version. A phase may change invocation order or adapter policy only when its
declared communication and memory requirements remain compatible with that
store.

The set of streamed parameters requiring retained weight storage must match
the engine's preallocated retained set. Every required host and device slot
family must fit its existing dtype-specific capacity and slot count, including
weight, gradient and optimizer windows. Declared activation budgets remain checked
for the selected phase and microbatch count. Switching phases does not resize
the pools or repartition storage; incompatible layouts, retained sets or slot
requirements require rebuilding the engine/store with suitable allocation.

Adapters remain responsible for declaring complete communication contracts.
An internal TP/CP/SP or other collective can participate through those same
contracts; schedule caching does not implement these algorithms or allow
hidden communication.

## Distributed selection

Each distributed `train_step` with an explicit mesh performs a small selection exchange on a
world-sized Gloo control group before training work starts. Ranks agree on the
phase, parameter version and microbatch count, and exchange their selected
template's certification generation and exact behavior/schema signatures.
Control disagreement is rejected before training tasks, including cache hits.
If any rank has no certificate, or the
generations differ, all ranks participate in the full graph/manifest preflight.
This also recertifies locally cached templates previously certified in different
rank combinations. Only a common certified selection skips the full preflight; a
local cache hit cannot skip a collective that another rank still needs.
The initial selection also agrees on device communication capability and fixes
one concurrent or serial mode before certification. Cached and newly compiled
plans inherit that mode; changing capability requires rebuilding collectively.

The control group supplied by the caller is retained for subsequent steps and
must remain the same object. It remains caller-owned; the engine does not
destroy it. Legacy communicator adapters without an explicit mesh retain their
fixed-manifest path and cannot select nondefault phases. CPU control communication
does not share the GPU PP communication sequence. Existing CPU DP and device
communication domains also retain their separate ordering and completion
rules. Neither separate domains nor cached plans imply physical bandwidth
isolation.

## Validation boundary

Regression tests cover fresh bindings and controls, template lifetimes, graph
metadata invalidation, executor readiness, phase selection and rank agreement.
Numerical tests cover apply/no-update/apply, including shared CPU gradient
epochs. See [validation boundaries and test references](validation.md) for
executed environments and optional-device limits.

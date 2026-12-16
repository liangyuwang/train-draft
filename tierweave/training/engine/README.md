# Engine lifecycle

This package owns one `TrainingEngine` instance's phases, cache, version and
distributed selection protocol. Start at `train_step()` in [engine.py](engine.py).

| File | Responsibility |
| --- | --- |
| [engine.py](engine.py) | Construction, public properties and the step lifecycle |
| [phases.py](phases.py) | Phase registration, setup/storage mutation guards and admission checks |
| [admission.py](admission.py) | Metadata-only storage signatures and prepared layout guards |
| [plans.py](plans.py) | Compile requests, unbound template cache and cache records |
| [communication.py](communication.py) | Capability negotiation, collective setup errors and graph certification |
| [weight_source.py](weight_source.py) | Export a drained weight version as full weights or borrowed shard views for [handoff](../../orchestration/README.md) |
| [coalescing.py](coalescing.py) | Typed DP batch bindings and participant agreement |

The private phase/plan/communication method groups share the engine's existing
state; they are not independent engines and do not import `TrainingEngine`.
Cached templates must not retain per-step inputs. Those inputs are attached by
[compilation/bindings.py](../compilation/bindings.py) after plan selection.

Phase admission resolves layouts, precision and transfer slots once. Warm steps
check adapter contracts and immutable storage descriptions without rebuilding
them. Single-owner local updates can reuse plans after compatible optimizer
scalar replacements. Multiple owners retain their [agreed base configuration](../../../docs/step_behavior.md#distributed-agreement)
and use step controls for schedules. Custom optimizers without an explicit structural
cache declaration and custom adapter validation hooks remain dynamically checked.
Retained-memory descriptions are bounded by `plan_cache_size` and keyed by phase
and microbatch count. Public capacity descriptions are defensive copies. These
caches contain metadata only; every step still participates in distributed
selection and validates live versions, leases and execution ownership.

The internal [whole-owner transfer](../../../docs/training_sharding.md#whole-owner-transfer)
uses the single-stage joint plan even when the caller omits a pipeline.
Its certificate includes an optimizer recipe digest. Warm admission checks
the static settings and allows declared runtime controls to vary.
[Sliced AdamW](../../../docs/training_sharding.md#sliced-adamw) uses the same
agreement rules and derives ownership from the store's immutable slice plan.
For [PP and VPP](../../../docs/training_sharding.md#sliced-pipeline-execution),
global certification compares each transfer's recipe digest within the
owning replica group. All ranks examine the outcome of every group.

Each phase owns a `StepBehavior`. Runtime `controls` resolve into fresh
`StepBindings.step_context`; they do not change template identity. All ranks
agree on effective values and the schema before execution. The phase's fixed
`update_parameters` policy selects the optimizer or no-update lowering.
See [step-dependent behavior](../../../docs/step_behavior.md).

Before executing an updating graph, the engine calls the state's
`prepare_optimizer_artifacts(step_context)` operation. State owns source
selection, independent samples and atomic installation; native compilation stays
in the runtime backend. Unchanged static controls reuse the prepared calls.

The engine consumes state, policy, pipeline and compilation interfaces. It does
not import inspection tools. Generic execution belongs to `runtime.Executor`.
Public entry points remain `tierweave.training.TrainingEngine` and
`tierweave.training.engine.TrainingEngine`; the package also retains legacy
configuration/step-record exports.

## Compare completed training steps

To compare scheduling controls, use identical starting weights, optimizer
state and inputs. Time the step through publication. Verify that the intended
placement, dependencies or staging capacity actually changed. See the
[completed-step guide](../../../docs/benchmarking.md#compare-completed-training-steps)
for prefetch, optimizer and gradient transfer windows, numerical checks and
memory accounting.

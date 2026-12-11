# Optimizer algorithms

This package owns optimizer state/phase contracts and numerical update rules.
Start at [base.py](base.py) when implementing an optimizer.

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | State tensors, numerical phases and versioned optimizer plans |
| [units.py](units.py) | Explicit independent row/column matrix units, batch shapes and shard locality |
| [distributed.py](distributed.py) | Complete optimizer tasks, TP regions, hosts and prepared transport offsets |
| [base.py](base.py) | Common optimizer lifecycle and execution interface |
| [config.py](config.py) | Validated algorithm configuration |
| [runtime.py](runtime.py) | Static hyperparameter bindings, per-step resolution and admission against prepared math contracts |
| [compiled.py](compiled.py) | Optional grouped phase calculation with dynamic scalar inputs; no state or scheduling ownership |
| [matrix_batch.py](matrix_batch.py) | Live admission and byte-bounded grouping of independent Muon matrices |
| [eager.py](eager.py) | Eager optimizer calculations and candidate writes |
| [registry.py](registry.py) | Algorithm registration and lookup |
| [catalog.py](catalog.py) | Built-in algorithm declarations |
| [adamw.py](adamw.py), [muon.py](muon.py) | Algorithm-specific phase math |
| [norms.py](norms.py) | Gradient norm/finite statistics shared by update lowering |

Public entries include `Optimizer`, `OptimizerConfig`, `RuntimeOptimizerConfig`, `get_optimizer` and
`register_optimizer`. Optimizers consume complete registered optimization units;
placement and bucket packing do not change those units.

`RuntimeOptimizerConfig.bindings` maps eligible numerical fields to declared
`StepBehavior` controls. The engine freezes and validates one effective config
per step for local, offloaded and TP task execution. Algorithms explicitly
declare `runtime_fields`; structural values require replanning. See
[runtime hyperparameters](../../../docs/optimizers.md#runtime-hyperparameters).

TP execution uses the same local algorithm interface. `OptimizerUnitLayout` selects
fixed mathematical units independently of TP degree; complete local batches need
no optimizer collective. Algorithms explicitly opt into independent matrix batches
with `supports_independent_matrix_batches`. The task planner and
state owner reconstruct inputs and keep full states at a static host; see
[TP task execution](../../../docs/optimizers.md#tp-task-execution). State shapes
are independently declared. Legacy local packed arenas retain same-shape state;
the task store supports factored and scalar states.

Numerical execution may consume the current `core.StepContext` for periodic
behavior within its declared state and payload contract. The explicit `step`
argument remains the per-parameter optimizer update count; the context's
`step_index` counts successful training steps. A phase with
`StepBehavior(update_parameters=False)` preserves optimizer state and counters.
Plan/schema construction must not read the ambient step context. See
[step-dependent behavior](../../../docs/step_behavior.md) for these boundaries.

The store owns optimizer tensors and commit versions. Update task scheduling
lives in [compilation/updates.py](../compilation/updates.py). Keep mathematical
state transformations here without importing the engine, inspection or store.

Muon admits cross-parameter batching in eager and compiled execution for its FP32 orthogonalization
recipe. All operands and private candidate buffers share the same physical
compute device. The calculation uses the live resolved settings and clips
each gradient before the per-matrix phases. See the
[matrix-batching contract](../../../docs/optimizers.md#muon-matrix-batching).

An optimizer may opt into prepared plan reuse with `plan_cache_key(config)`.
Its hashable key must include every configuration field affecting phase/state
schema or workspace. The common planner adds algorithm/recipe, parameter shape,
`plan_generation`, and declaration method identities, and bounds the cache to
256 metadata-only plans. Advance `plan_generation` when mutable algorithm
metadata changes. Numeric hyperparameters still flow into every execution; a
shared plan never caches parameter values, gradients or update results.

AdamW and Muon declare their structural inputs in their own files. Custom
algorithms, including subclasses of built-ins, remain uncached until explicitly
opting in. Fresh phase payloads retain shape, dtype, device and state-access
validation on every execution. The store owns packet coverage and persistent
transfer-view reuse; algorithms only own their mathematical schema and formulas.
Follow the [hot-path development rules](../../../docs/development/README.md),
and test both repeated plan construction and schema mutation before extending
the cache contract.

`compile_dynamic_fields(config)` explicitly admits an algorithm's pure phases
to grouped compilation. Built-in AdamW and Muon opt in; custom subclasses must
provide their own declaration. Custom prepare/finish/update wrappers are not
silently replaced by phase execution. The state owner selects an already-legal
same-device group and bounds its prepared calculation cache. Each group keeps
individual parameter shapes, state schemas and Muon matrix boundaries. Floating
controls and update counts are fresh scalar tensor inputs; branch/loop settings
select another specialization. Compilation preserves prepare/finish offload
boundaries and does not own master writes, version commits or publication.
Optional destinations are caller-owned candidate buffers; alias validation
prevents overwriting inputs or overlapping candidate outputs. The prepared call
retains only the latest address intervals to reuse that proof, never their
tensors or allocations. Candidate writes may compile together with the phase
math; acceptance and authoritative state changes remain outside the region.
For replicated optimizer state, the state owner selects a fixed native compiler
profile and agrees its calculation metadata with corresponding owners during
setup. One nonduplicated source copy exports native calculation artifacts;
corresponding replicas load the same artifacts before graph execution. Native
compiler knobs and serialization remain in
[runtime/backends/compilation.py](../../runtime/backends/compilation.py), which
consumes the caller's selected options. Actual state audits
are explicit and do not synchronize values; see
[replicated calculations](../../../docs/optimizers.md#replicated-optimizer-calculations).

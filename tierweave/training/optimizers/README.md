# Optimizer algorithms

This package owns optimizer state/phase contracts and numerical update rules.
Start at [base.py](base.py) when implementing an optimizer.

| File | Responsibility |
| --- | --- |
| [contracts.py](contracts.py) | State tensors, numerical phases, versioned optimizer plans and comparison declarations |
| [units.py](units.py) | Explicit independent row/column matrix units, batch shapes and shard locality |
| [distributed.py](distributed.py) | Complete optimizer tasks, TP regions, hosts and prepared transport offsets |
| [base.py](base.py) | Common optimizer lifecycle and execution interface |
| [config.py](config.py) | Validated algorithm configuration |
| [runtime.py](runtime.py) | Static hyperparameter bindings, per-step resolution and admission against prepared math contracts |
| [compiled.py](compiled.py) | Optional grouped phase calculation with dynamic scalar inputs; no state or scheduling ownership |
| [matrix_batch.py](matrix_batch.py) | Live admission and byte-bounded grouping of independent Muon matrices |
| [eager.py](eager.py) | Eager optimizer calculations and candidate writes |
| [registry.py](registry.py) | Algorithm registration and lookup |
| [catalog.py](catalog.py) | Registered algorithm storage and enumeration |
| [comparisons.py](comparisons.py) | Bind declared local comparisons to the same registered algorithms and phase execution as training |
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

The [registry](registry.py) admits two built-in routes for grouped eager CPU
updates. AdamW writes directly on the CPU. Muon uses a separate transform
window. The [work planner](../state/optimizer_buckets.py) checks the registered
implementation and its commit methods, then records the route on each work
bucket for both scratch sizing and task scheduling. When the graph builder
reuses a plan, it checks that the registered algorithm and parameter kinds
still permit the selected route. A change requires replanning the work and
transfer slots. Custom and modified implementations keep their source bucket
ordering. Compiled updates use their own execution plan.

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

## Algorithm file format

1. Describe the update, complete unit, state schema and precision constraints.
   Keep numerical helpers and native kernel requirements with the algorithm.
2. Define comparison inputs, the reference, an independent equation and
   candidate constraints next to that math. Count work at the boundary being
   measured. A direction uses the shared plan-based count. An application
   that writes masters declares those additional reads and writes locally.
3. Declare phases, capabilities and the [comparison records](#declare-a-comparison)
   on the concrete optimizer. Keep execution alternatives together when they
   compute the same result. The shared executor consumes the resolved plan.
4. Check unsupported devices, fallbacks and state restoration. A benchmark
   that requires a specific kernel must detect fallback without adding a
   benchmark switch to the ordinary update.

See [AdamW](adamw.py) for directions and full applications and [Muon](muon.py)
for a split calculation. Standalone statistics follow the same ownership
rules without requiring an optimizer class.

## Built-in comparisons

The [CLI](../../../examples/benchmarking/README.md#run-the-built-in-comparisons)
discovers these operations from `list_tensor_benchmarks()`. A comparison
measures a complete local numerical result. Training still owns the
communication schedule, state acceptance, step counters and publication.

| Experiment | Workload | Candidates and checked results |
| --- | --- | --- |
| `adamw_direction` | `optimizer.adamw.direction` | `eager` and optional `compiled` produce the bias-corrected direction, `first_moment` and `second_moment`. |
| `adamw_apply` | `optimizer.adamw.apply` | CPU `unfused` and eligible `fused` calls update private FP32 `master` and both moments. Each trial restores all three before timing. |
| `muon_direction` | `optimizer.muon.direction` | `eager`, `split` (prepare then finish on one device), `matrix_batch`, optional `compiled` and `compiled_matrix_batch` produce the complete direction and `momentum`. |
| `gradient_statistics` | `optimizer.gradient_statistics` | `eager` computes a finite flag, squared norm with flag, or the local merge of partial summaries. |

The defaults use four independent 32 × 64 matrices. `matrices`, `rows`
and `columns` are positive integers. `dtype` selects FP32 gradient storage
by default or BF16 with `"bfloat16"`. The runner promotes the actual
operands for its untimed CPU reference, checks it against an independent
equation, then checks each measured result at its declared precision.
The timed `functional` implementation uses FP32 arithmetic. Select a
passing timed implementation with `performance_baseline` to report ratios.

### Direction and application settings

- `step` is the positive per-parameter update count, default 2. Step 1
  starts with zero state. For later steps a seeded constant prior gradient
  determines the starting moments analytically. Each sample uses the same
  gradient and FP32 state. No training state or update counter is advanced.
- In Python, `unit_shape` replaces the row and column dimensions with a
  tuple. Use `()` for AdamW scalars, `(width,)` for vectors or
  `(heads, rows, columns)` for independent head matrices. Muon requires
  at least two dimensions. Each logical input and result includes the
  leading group dimension, even for one unit.
- Python calls can set `coefficient` in [0, 1] for gradient scaling
  (default 1 for directions and 0.625 for application), `eps` (1e-8),
  AdamW `beta1` (0.9) and `beta2` (0.999), or Muon `momentum` (0.95).
  Application also accepts `lr` (0.001) and `weight_decay` (0.02).
  The [algorithm configuration](config.py) checks their ranges.
  Fused execution requires the original calculation, an available CPU
  kernel and a step no greater than 2^24.
- Muon uses `nesterov=true`, `ns_steps=5` (positive integer) and
  `orthogonal_dtype="float32"` by default. With `"bfloat16"` the
  accuracy reference still evaluates the full polynomial. The FP32
  functional timing and the FP32-only batch paths are excluded.
  `matrix_batch_bytes` is a nonnegative byte budget, default 8 MiB.
  Zero disables packing. A batch result requires at least one group
  admitted by the [live batching rules](matrix_batch.py).
- Direction compilation is opt-in. `compile_backend="off"` excludes
  compiled candidates. Use `"eager"` for graph capture or `"inductor"`
  with a working native toolchain. Each uses [CompiledOptimizerMath](compiled.py)
  with fixed shapes and a full graph. Compilation requires an opted-in
  algorithm, `torch.compile` and a step no greater than 2^63−1.
  The first specialization runs
  outside timing, including when the requested warmup count is zero.

Preparation excludes an ineligible implementation. If fused CPU execution
or matrix batching loses eligibility during measurement, the run raises
an error so a fallback cannot be credited to that implementation.
Training retains its normal fallback behavior.

### Gradient statistics settings

The default `mode="squared_norm"` computes the squared L2 norm and
nonfinite flag over finite gradients. `"finite"` checks only the flag.
`"merge_sum"` sums FP32 partials containing squared norms and flags.
`"merge_max"` takes the maximum of the partial flags. The latter two
modes time the merge alone. No collective or host clipping decision
occurs inside this measurement.

With the default `flags="auto"`, the finite check includes an infinity
in the last generated gradient. The merge modes mark half the partials
(rounded up), starting at the second partial when available. Use
`flags="clear"` for finite inputs and zero flags. Both settings keep
the squared-norm gradients finite. The result named `nonfinite` must
match exactly, including the count for SUM. The separate `squared_norm`
check uses `rtol=1e-5` and `atol=0`. Long FP32 reductions can exceed
that tolerance on [some CPUs](../../../docs/validation.md#built-in-optimizer-comparisons).

### Declare a comparison

Define a tuple of [OptimizerBenchmark](contracts.py) records on the
concrete optimizer class and use the ordinary `register_optimizer` entry.
Subclasses explicitly opt in even when reusing a parent's equation.
Each record declares its name, workload ID, versioned operation, scalar
defaults, candidates and input factory. The factory receives the bound
execution object and settings. It can reuse `execution.direction` for a
group of complete updates or supply its own [tensor calculation](../../benchmarking/README.md#compare-named-tensor-results).
Keep the reference and its independent check alongside the algorithm.
The [AdamW](adamw.py) and [Muon](muon.py) declarations use this path.
Shared gradient statistics have a standalone declaration in [norms.py](norms.py).

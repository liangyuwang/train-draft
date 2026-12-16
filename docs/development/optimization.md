# Safe optimization and performance evidence

These rules apply to shared mechanisms used by training and inference. They
constrain an optimization's admission and evidence; they do not claim that a
new execution compiler, task merger or whole-step native graph already exists.
Start with [design boundaries](design.md) and the existing
[cache contracts](README.md#cache-contracts).

## State the applicability argument

Before removing work, identify the repeated cost, the declaration that makes
it redundant, and what invalidates that declaration. State the behaviors that
must remain observable: outputs and gradients, state transitions, hooks/RNG,
communication, resource use and failure handling, as applicable.

Eligibility should follow contracts, not a model name, optimizer name, task
label, device coincidence or one successful trace. Specialized paths are useful
when their admission is explicit and other supported paths keep their behavior.
An optimization may help resident execution more than offload, or one workload
more than another; it must not assume those choices throughout shared code.
Unknown callbacks, dynamic providers and backend subclasses need their existing
validated execution unless they explicitly establish the required capability.

Tests cannot enumerate every model, algorithm and distributed combination.
Provide the argument for why the allowed changes preserve the invariants, then
test representative success, invalidation and failure cases. Distinguish
contract-based applicability, tested combinations and remaining limitations.
Neither passing tests nor missing hardware justifies a claim of zero risk.

## Prepare structure, execute current state

Reuse the existing TaskGraph, execution plan, Executor and backend contracts.
Avoid separate training/inference executors or a second scheduling loop solely
for an optimization. Prepare stable task indices, dependency relationships,
routes and resource/release recipes where useful. Actual values, outstanding
work, capacity occupancy and dynamic admission belong to each execution.
Do not turn a legal dynamic schedule into a fixed launch order without proving
that it preserves the required behavior and progress.

Use the existing prepare/execute/invalidate model. Numeric changes such as
current inputs, learning rate, weight values or routing results are current
operands or controlled state updates, not reusable branch decisions. Structural
changes select or rebuild the appropriate bounded variant. Small live guards
should replace repeated discovery, not a full fingerprint of the same objects.
See [step behavior](README.md#step-dependent-behavior) and
[guard rules](README.md#boundaries-and-guards).

Distinguish a structural-plan cache from an executable cache. The current
TaskGraph signature intentionally excludes opaque callback identity so actions
can change without repeating topology analysis. Reusing native code or captured
work additionally requires evidence for the implementation, configuration,
operand bindings and relevant storage generation. A structural cache hit alone
does not establish executable identity. Do not invalidate every structural plan
for ordinary numerical updates, or ignore a changed implementation because the
topology stayed the same.

## Native execution regions and host effects

Native replay can replace repeated device submission for an admitted region.
It does not replay arbitrary Python state effects. Preserve necessary host
actions such as leases, reservations, publication, commit/rollback and cleanup
at their existing owner. A compute lane or a set of individually capturable
children does not prove a whole callback or composition safe to capture.
CPU optimizer work and offload control remain real work even when surrounding
device computation can replay.

Region preparation must name its inputs/outputs, storage needs, effects and
completion boundary. Treat current controls as inputs rather than captured
closure values. Native mechanics and eligibility stay in backends; generic
graph analysis must not import CUDA or learn model algorithms. Keep ordinary
execution for unsupported contracts. The [native graph guide](../native_graphs.md)
records current support separately from these rules.

## Preserve ordering, memory and completion

Keep launch ordering distinct from completion ordering. Removing a wait needs
evidence about the actual execution stream or completion domain and all work
covered by it. Matching logical lanes, fewer events or apparently finished
Python calls do not establish device completion. Account for all internal-stream
work and register asynchronous Work/native completion through the existing
contract. Private library streams may remain opaque when the declared completion
boundary demonstrably covers their work.
Distributed transformations must preserve every participant's collective order
and progress; local readiness alone cannot authorize a different collective.

Keep per-block placement and offload decisions intact when packing storage,
batching tasks or preparing native graphs. Recompute the peak live memory and
release boundaries of a proposed transformation. Holding an entire region's
resources until its final event can exceed the budget or prevent useful overlap.
Retain necessary internal completion boundaries, or prove and account the new
lifetime before admitting the region. A block's placement unit does not require
one stream per block or one native launch per logical task.

CPU initialization and durable checkpoint backing do not require resident state
to travel through CPU on every step. Optimize the placement actually selected,
including mixed placements, rather than introducing a global offload switch.
Temporary offload is not a checkpoint: its ownership and recovery guarantees
remain different. See [CPU offload](../cpu_offload.md) and
[the proposed SSD boundary](../ssd_offload.md).

Stable borrowed buffers still have an owner, a reuse condition and a retirement
fence. Output references, pinned transfer sources, private native work and
logical readers must remain protected until actual completion. When completion
cannot be confirmed, retain the affected resources and semantic leases; keeping
only a tensor reference is insufficient. Native failure after submission must
not trigger an eager retry that repeats state writes or collectives. Preserve
the original failure and report unconfirmed cleanup.

## Benchmark comparison rules

**Benchmarking is opt-in.** Ordinary training, inference, optimizer and
communication paths must pay no per-call cost for benchmark support. This
also applies when the selected production implementation is a numerical
reference. Keep the original factory and call path intact. Do not add a
benchmark flag check, wrapper, hook, counter, clock, synchronization,
collective, allocation or resource probe to those paths.

Only lightweight declarations belong in registration. Load comparison-only
helpers, construct inputs and references, and acquire measurement resources
on explicit demand. The runner owns measurement and cleanup. Check import
isolation and normal execution when extending the benchmark framework.
Bind device and transport operations under the owning package's
[`backends/` directory](../cuda_dependencies.md#backend-ownership-rule).
Keep model-specific shapes, mode selection and reference output slicing
in the component declaration. A runner can validate a declared shape
without knowing which dimensions represent tokens or hidden features.

Callers own experiment settings and the composition of workflows.
The [benchmark examples](../../examples/benchmarking/README.md) demonstrate
the public API. Run `python scripts/benchmark.py list` from the repository root
to find the supplied experiments. Runtime profiling supplies optional diagnostics.

- **Declaration.** Keep benchmark files outside production directories.
  Reuse component registrations, configuration constraints and declared
  effects. For built-in operations, declare the reference, input setup and
  independent equation with the [component](../../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison).
  The [runner](../../tierweave/benchmarking/README.md#compare-registered-modules)
  discovers declarations through a caller-supplied registry. Keep compositions
  such as Transformer blocks or parallel strategies with their callers.
  Put sample settings in [defaults.json](../../examples/benchmarking/defaults.json).
  Give each experiment a name and choose a registered workload. Declare the
  baseline and candidates or vary one setting with its baseline included.
  Keep Python imports, callables and scoring policy out of JSON.
- **Execution.** Supply a workload registry to the [public framework](../../tierweave/benchmarking/README.md).
  The [example catalog](../../examples/benchmarking/catalog.py) shows how to bind names
  to trusted factories. Workloads prepare inputs, reset state, calculate
  references and check results. The framework handles validation, suite
  execution, timing and reports. Production code must not import benchmarking
  or the examples. The framework must also work without any sample workloads.
- **Admission.** Discover candidates through the operation's existing registry
  where available. For GPT, declare the mathematical `operation` on the
  existing `register_component` record. Use `list_components` in the workload
  and check mode, parameter layout, device, precision and any special
  conditions against the same inputs and reference. Prepare the real call
  and give a reason when an implementation cannot run.
- **Reuse.** A new backend for an existing operation joins its case through
  its registration when it meets the case's conditions. Keep one case per
  distinct comparison. For example, eager and SDPA share a full-sequence
  causal training case, while cached decode needs an initial KV history, a
  state reset and a different completion boundary. Add a case when the
  mathematical question, observable state or timing boundary changes. A
  submodule already covered by its parent's workload only needs its own case
  when there is a separate result to check or a cost to measure.
- **Comparison conditions.** Name the reference, the variable under study and
  the conditions held fixed. Use the same logical weights, inputs, initial
  state and cotangents where applicable. Declare how randomness is controlled
  and how sharded or packed values map back to the same logical coordinates.
  Record the actual implementation, device, software versions and workload
  dimensions needed to reproduce the comparison. Separate fresh or reset state
  for each trial when the operation mutates inputs, gradients, weights or a cache.
- **Reference design.** Follow the [numerical reference and timing rules](../benchmarking.md#numerical-references-and-performance-baselines).
  Prioritize correctness across all supported logical layouts and modes.
  A reference can use full tensors and higher precision without implementing
  every low-precision backend. It has no speed target. Include it in timing
  whenever it meets the same measurement conditions as the other implementations.
  Speed rankings require no baseline. An optional speed ratio needs a
  separately selected timing baseline. Only rank eligible timings with
  matching metric definitions. Label performance-only runs as unchecked.
- **Configuration effects.** When a registered control varies, record both
  validated inputs, their declared effects and the actual resolved settings.
  Use [registry comparisons](../public_interfaces.md#compare-declared-effects)
  for the scalar differences. Check inherited defaults, coupled options and
  backend choices at the owner. An unchanged formula can still have different
  floating-point results. A finite comparison establishes neither repeatability
  across environments nor training quality.
- **Numerical evidence.** Before running, define the objects to check and the
  criterion for each. Pure transfers can check exact values and rank order.
  A training component can check outputs, input gradients and parameter
  gradients with separate tolerances and an explicit policy for nonfinite values.
  For quantized implementations, a reference using the same encoding checks
  implementation fidelity. A separate higher-precision reference measures the
  effect of the precision recipe. Label both questions when reporting both.
- **Performance evidence.** Declare the timed region and the event that makes
  its results usable. Measure completed work on equivalent inputs, after
  setup and warmup. Use `PreparedBenchmark.validate_sample` after the timer
  stops to check that the expected work ran before reset discards its
  result. Take a separate observation for numerical comparisons. Keep individual
  timing samples and label each memory peak by resource and scope. Unmeasured
  memory stays unknown. Use the production APIs for stream and distributed
  completion. The workload restores state and releases resources between trials.
- **Interpretation.** Keep reference identity, conditions, measured errors,
  criteria and timings together. Keep measurements from candidates that exceed
  tolerance and mark the mismatch. Record preparation exclusions with their
  reasons. A failure during execution or completion is an error. Rank candidates
  as interchangeable only among those that passed the requested checks.

Maintain the [feature coverage inventory](../benchmarking.md) with the
implementation. For each applicable workload distinguish tests of semantics
and execution paths, completed timings, and resource measurements. Record a
gap when only a bound, estimate or test double is available. For examples,
see [the gradient storage case](../../examples/benchmarking/workloads/gradient_accumulation.py)
and [the explicit KV sharing case](../../examples/benchmarking/workloads/inference.py).

## Performance evidence

Use a comparison that preserves the requested semantics. Record the revision,
local modifications, device/backend and dependency versions, precision, model
scale, batch/microbatch counts, sequence lengths, parallel/placement policies
and thread settings that affect the result. Express parameter counts in M or B;
include exact counts when needed. A temporary reproduction does not need to
become a permanent benchmark artifact.

Keep weights and input traces comparable, and separate setup, compilation,
autotuning, capture and warmup from steady execution. Verify that the intended
path actually ran: an enabled option, a cache hit or an installed library is
not evidence of replay or native execution. Shape misses and ordinary fallback
must be visible in the interpretation of the measurement.

Measure the completed workload: completed training-step time/throughput and
end-to-end inference latency/throughput, with the included boundaries stated.
Report variation over repeated samples. Separate host self-time, inclusive
call time and device/completion waits; a slow `Executor.run()` interval does
not prove that its Python bookkeeping consumed that interval. Kernel timings
and task/event counts help diagnose a result but do not establish end-to-end
speedup. Include additional memory and lost overlap in the tradeoff.

Do not combine speedups from overlapping causes as independent savings. If a
profile suggests a cause, label it as a hypothesis until a controlled comparison
supports it. CPU doubles validate logic, not device capture or distributed GPU
performance. Record unavailable hardware and unverified performance explicitly;
preserve useful negative results rather than weakening correctness checks to
obtain a speedup. Numerical changes need the separate validation described in
the [main guide](README.md#validation).

Use [workflow rules](workflow.md) for test scope, artifact ownership and delivery.

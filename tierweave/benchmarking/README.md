# Benchmarking

Use `run_benchmark` for a single `BenchmarkCase` or `run_manifest` for
a collection of comparisons. Both work with the installed package and the
Python standard library. Callers can supply their own workloads or pass a
component, tensor or group registry to discover built-in comparisons.
The runner imports no model or training code.

| Task | Public entry points | Source |
| --- | --- | --- |
| Read an experiment document | `parse_manifest`, `BenchmarkDefinition` | [schema.py](schema.py) |
| Bind workload IDs and expand sweeps | `BenchmarkRegistry`, `BenchmarkPoint` | [registry.py](registry.py) |
| Discover comparisons | `list_benchmarks`, `get_benchmark`, `register_benchmarks`, `ModuleBenchmark`, `TensorBenchmark`, `GroupBenchmark` | [discovery.py](discovery.py) |
| Measure completed work across group members | `GroupBenchmark.case`, `GroupBenchmark.reference_outputs` | [groups.py](groups.py) |
| Compare named tensor results from the same operands | `tensor_case` | [tensors.py](tensors.py) |
| Prepare local modules with common weights, inputs and gradients | `ModuleSource`, `local_module_case`, `local_contract` | [modules.py](modules.py) |
| Select a module's local coordinates from complete logical tensors | `project_parameters`, `project_reference` | [projection.py](projection.py) |
| Run a file or an in-memory manifest across seeds | `run_manifest`, `BenchmarkSuiteReport` | [suite.py](suite.py) |
| Time an implementation and check its results | `BenchmarkCase`, `PreparedBenchmark`, `run_benchmark` | [runner.py](runner.py) |
| Compare [saved JSON reports](../../docs/benchmarking.md#compare-saved-reports) | `compare_reports`, `HistoryComparison` | [history.py](history.py) |
| Collect [resource observations](../../docs/benchmarking.md#resource-observations) | `Measurement(resources=True)`, `PreparedBenchmark.resource_bytes` | [resources.py](resources.py) |
| Choose a [timing profile](../../docs/benchmarking.md#timing-profiles) | `Measurement` | [measurement.py](measurement.py) |
| Declare and rank [comparable metrics](../../docs/benchmark_metrics.md) | `Metric`, `metric_values`, `rank_metrics` | [metrics.py](metrics.py) |
| Format a single report | `format_report` | [report.py](report.py) |
| Resolve targets, bind device scope and completion, prepare event and allocator probes | `target_device`, `device_metadata` | [backends/torch.py](backends/torch.py) |
| Exclude an unsupported configuration or unavailable dependency during preparation | `BenchmarkNotApplicable`, `BenchmarkUnavailable` | [errors.py](errors.py) |
| Record measured costs and estimate graph execution | `ProfileDatabase`, `simulate` | [database.py](database.py), [simulation.py](simulation.py) |

## Separate accuracy and timing

Pass `mode="accuracy"`, `"performance"` or `"both"` to either runner.
See [execution modes](../../docs/benchmarking.md#execution-modes).
In pure performance mode `run_benchmark` measures exactly the supplied names.
Use `prepare_timing` when preparing the accuracy fixture requires extra work.
It must preserve inputs, state and completion checks. Omitting `mode` with
default measurement settings in the Python API preserves the original
single-pass ordering and `verify_timed` behavior for existing callers. The CLI always selects a mode.

## Run a comparison

This standalone example times two ways of summing integers. Save the
following document as `experiments.json`.

```json
{
  "schema_version": 1,
  "benchmarks": [
    {
      "name": "total",
      "workload": "integer.sum",
      "parameters": {"count": 10000},
      "baseline": "loop",
      "candidates": ["builtin"]
    }
  ]
}
```

Run the following code in the same directory. The case records the CPU,
platform and interpreter so `compare_reports` can check two runs using
only the Python standard library.

```python
from contextlib import nullcontext
import platform

from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkNotApplicable, BenchmarkRegistry, PreparedBenchmark,
    compare_reports, run_manifest,
)

def validate(point):
    params = point.definition.parameters
    if set(params) != {"count"} or type(params["count"]) is not int or params["count"] < 1:
        raise ValueError("Expected a positive integer count")
    if point.definition.variable is not None or point.definition.baseline != "loop":
        raise ValueError("Expected named implementations with a loop baseline")

def factory(point, *, seed, device):
    if device != "cpu":
        raise BenchmarkNotApplicable("The integer sum runs on the CPU")
    n = point.definition.parameters["count"]
    values = range(n)
    metadata = {
        "device": device, "device_name": platform.machine(), "platform": platform.platform(),
        "python_version": platform.python_version(),
        "environment": {"runtime": "python", "implementation": platform.python_implementation()},
    }

    def loop():
        total = 0
        for value in values:
            total += value
        return total

    def prepare(name):
        implementations = {"loop": loop, "builtin": lambda: sum(values)}
        return nullcontext(PreparedBenchmark(run=implementations[name], metadata=metadata))

    def compare(reference, actual):
        valid = reference == actual == n * (n - 1) // 2
        return [AccuracyCheck("total", valid, "exact integer sum", {"total": actual})]

    return BenchmarkCase("sum", "loop", "method", {}, "integer addition", prepare, compare)

registry = BenchmarkRegistry()
registry.register("integer.sum", factory, validate=validate, candidates=["builtin"])

def run():
    return run_manifest("experiments.json", registry=registry, name="total",
                        overrides={"parameters": {"count": 5000}}, seeds=(1, 2))

baseline = run()
result = run()
print(result.format_text())
assert baseline.passed and result.passed
print(compare_reports(baseline.to_dict(), result.to_dict()).format_text())
```

## Compare registered modules

Pass an owner implementing [`ModuleSource`](modules.py) to `list_benchmarks`.
Discovery reads each operation's declaration and groups implementations
by kind and operation. It skips operations without a declaration or a
candidate. No factory, device probe or optional dependency is needed.

To run all comparisons with their owners' defaults, supply the source
explicitly. This example uses the [GPT component registry](../modeling/gpt/components/README.md).

```python
from tierweave.benchmarking import BenchmarkRegistry, register_benchmarks, run_manifest
from tierweave.modeling import gpt

registry = BenchmarkRegistry()
comparisons = register_benchmarks(registry, gpt)
manifest = {"schema_version": 1, "benchmarks": [b.default_experiment() for b in comparisons]}
report = run_manifest(manifest, registry=registry, verify_timed=True)
print(report.format_text())
```

`get_benchmark(source, workload)` returns one comparison. Its `case()`
uses the declared input factory to configure operands and an independent
equation. The shared local module code checks device, schema, layout and
precision, generates canonical operands and compares named outputs and
gradients. The `candidates` tuple lists local and registered modules.
A registered reference appears there and is excluded from the alternatives
automatically. A functional reference is supplied by the operation and runs
as the baseline even when only one module is registered. In both cases the
independent CPU equation checks the baseline when timed verification is on.
Take a new snapshot after registering additional backends.

### Choose how to check and time implementations

See [numerical references and performance baselines](../../docs/benchmarking.md#numerical-references-and-performance-baselines).
Use `case(dtype=..., reference_dtype=..., performance_baseline=...)` or the
same keys in a named module experiment's `parameters`. FP16/BF16 trials
default to FP32 verification. Other trials default to the measured dtype.

- For a shared dtype, the reference is timed and is the default speed
  baseline. Select any measured backend as the basis for speed ratios.
- For a higher-precision reference, the runner checks a separate untimed
  observation, labelled with its precision. Choose a measured implementation
  for ratios. Without that choice the report shows absolute timings.
  A manifest includes the ordinary reference implementation in the timing
  group. In Python include its name in the candidates to time it.
  A backend can decline the measured precision without losing its ability
  to provide the higher-precision reference.

```python
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt

attention = get_benchmark(gpt, "attention.causal.training")
case = attention.case(dtype="bfloat16", reference_dtype="float32", performance_baseline="sdpa")
report = run_benchmark(case, ["eager", "sdpa"], verify_timed=True)
print([(r.candidate, r.status) for r in report.results])
```

### Use complete logical operands

`comparison.reference_outputs(inputs, weights, output_gradient=..., dtype="float32", **options)`
computes a CPU reference with caller-supplied tensors. Pass the matching
family options and a complete module-relative state dictionary. The result
maps `output`, optional `input_gradient` and each `<parameter>_gradient` to
detached tensors. Integer inputs have no gradient. Use FP32 or FP64.
The reference validates logical keys, shapes, index ranges, finite values
and the independent equation.

The module declaration supplies `shape_fields` and supported modes. For
plain tensors the input dimensions define the logical shape. Owners can
validate and prepare mode-specific operands in `module_inputs(shape, mode, options)`
and adapt inputs or select outputs in `logical_reference`. For example, the
[GPT declaration](../modeling/gpt/components/registry.py) selects training
when given an output gradient and prefill otherwise. For supported GPT
`mode="decode"` calls, pass the complete prefix to obtain the final output.
Prepared comparisons can use a sole registered reference even when its
family has no standalone comparison.

For `local_module_case`, `input_shape` and `output_shape` default to the
declared shape. Supply each differing extent in the owner's input factory.
For example, [GPT](../modeling/gpt/components/README.md#declare-a-built-in-comparison)
uses two-dimensional token IDs for lookups and produces three-dimensional activations.

Use `project_parameters(module, weights)` to prepare an individual shard.
Then `project_reference(module, results, tokens=...)` selects local
observables from the complete result. Pass a slice or a tuple of global
sequence indices for the local token order. The module declares parameter
coordinates. The caller completes communication and replica reductions
before comparison. See the [attention example](../modeling/gpt/components/attention/README.md#check-a-parallel-implementation-against-eager).

## Compare named tensor results

Use the same discovery functions with a source exposing
`list_tensor_benchmarks()`. For instance, the [optimizer declarations](../training/optimizers/README.md#built-in-comparisons)
cover gradients, directions, state updates and local summaries.

```python
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.training import optimizers

muon = get_benchmark(optimizers, "optimizer.muon.direction")
case = muon.case(matrices=3, rows=16, columns=32, dtype="bfloat16", performance_baseline="eager")
report = run_benchmark(case, ["functional", "eager", "split", "matrix_batch"], verify_timed=True)
print([(r.candidate, r.status) for r in report.results])
```

`TensorBenchmark` always checks an untimed CPU reference. Its
`reference_dtype` defaults to `"float64"` and also accepts `"float32"`.
A timed copy participates at the declared measurement precision if eligible.
Pass a mapping of complete tensors to `reference_outputs(values, **settings)`
to check a caller's data. Match the declared names, shapes and storage
dtypes. Results are detached CPU copies.

An operation's input factory validates scalar settings without loading
PyTorch. It returns the following setup for [tensor_case](tensors.py).

| Field | Contract |
| --- | --- |
| `input_shapes`, `operands` | A mapping or lazy factory of names to shape and dtype pairs, and a function of Torch and a private CPU generator returning named inputs. |
| `reference`, `formula` | Independent functions of an input mapping and arithmetic dtype. Each returns the same named results. |
| `prepare` | Given a candidate name and private inputs, return a zero-argument calculation, a pair of calculation and reset functions, or a reason for exclusion. |
| `outputs`, optional `observe` | Map each result to its shape. An optional function of the raw candidate result and device can materialize the mapping after timing. |
| `conditions`, `timing_scope`, `rtol`, `atol` | Record resolved settings and completion boundary. Tolerances are scalar or per result. The independent reference check caps them at the reference precision. |

The runner isolates candidate inputs, resets private buffers before each
sample and checks for mutation, dtype, placement and nonfinite outputs.
An operation may explicitly accept nonfinite inputs to evaluate a finite
flag. Its outputs still must be finite.

## Compare process groups

Pass a source implementing `list_group_benchmarks()` to the same discovery
functions. For example, check an asymmetric exchange on CPU without a
distributed runtime, then measure a borrowed group on all participating ranks.

```python
from tierweave import communication
from tierweave.benchmarking import get_benchmark, run_benchmark

exchange = get_benchmark(communication, "communication.differentiable_all_to_all")
settings = dict(rows=1, columns=8, split_mode="variable", seed=42)
expected = exchange.reference_outputs(rank=0, size=3, **settings)
assert set(expected) == {"output", "input_gradient"}

def measure(group):
    case = exchange.case(process_group=group, device="cpu", performance_baseline="functional", **settings)
    return run_benchmark(case, ["functional", *exchange.candidates], verify_timed=True)
```

The caller initializes the group (default WORLD) and maintains its lifetime.
Members call the same cases in the same order. A group has at least two
members. The default CPU reference evaluates one rank at a time, using
`reference_dtype="float64"` or optionally `"float32"` for floating-point
arithmetic. `reference_outputs` takes a group-local `rank` and `size` and
reconstructs the declared generated inputs. No group is needed to check
the equations. See [operation settings](../communication/README.md#built-in-comparisons).

Before execution the group checks the settings, selected implementation
signatures, trial counts and order. Preparation exclusions are collective.
Reset, votes, validation and summary traffic occur outside the timer.
Each duration is the maximum completed time across ranks for that sample.
The report retains one representative output owner's checks, prioritizes
failed checks and lists all failed global ranks. A non-owner or barrier has
only a completion check. An invalid result on any rank prevents ranking.
Diagnostics use bounded JSON packets (64 KiB per rank). The runner never
exchanges Python objects through pickle. A native transport failure propagates.
Configure a finite process-group timeout for peers still inside the operation.

## Binding and configuration

- Each registry belongs to its caller. A document can select only an explicitly
  registered workload. Arbitrary module names and executable expressions have
  no role in resolution. Use trusted Python factories and validators.
- `registry.resolve(path)` expands experiments in declaration order, running
  the optional validator on every point before filtering. Both `resolve`
  and `run_manifest` accept `name` and an optional collection of registered
  workload IDs in `workloads`. Both filters must match. Keep validation
  free of model allocation. A factory receives a point plus
  `seed` and `device` and returns a case or a context manager yielding one.
- A named comparison declares a string baseline and a list of candidates.
  Supply `candidates=` at registration to constrain that list and enable
  `"registered"` discovery. The declared reference implementation must match the baseline.
- A sweep replaces `candidates` with a single `variable`, for example
  `{"depth":[1,2,4]}`, and sets `baseline` to `{"depth":1}`. Use `fixed`
  for the unchanged settings. The factory calls `point.settings()` to get two
  independent dictionaries. Its case uses `case.reference` and `case.variable`
  as the two implementation names. The runner measures a fresh pair per point.
- With a named experiment, `overrides` accepts a mapping or JSON string.
  Preserve existing fields and parameter types. A workload can opt into
  additional override keys with `register(..., optional_parameters=...)`.
  Built-in component, tensor and group comparisons declare two optional strings,
  `reference_dtype` and `performance_baseline`.
  Invalid axes, unknown fields,
  duplicate JSON keys and changes to the workload ID are rejected.
- `result.to_dict()` records parameters, selected implementations or both
  settings, seed and device alongside case conditions. A workload should add
  any additional resolved defaults, precision, environment and timing scope.

## Timing and correctness

`before_each` and synchronization precede timing. The clock stops after
the operation and its completion synchronization. An optional
`validate_sample` checks each timed result before reset. By default the
numerical comparison uses a separate untimed observation. With
`verify_timed=True`, supply both `validate_sample` and `compare_reference`
to check every timed result against an untimed baseline observation.
Use independent formulas when both implementations might share an error.

Use `PreparedBenchmark.timing_context` to enable workload-specific clocks
only for timed samples. The runner enters it after warmup and exits before
untimed observations. Preflight measurements never supply missing samples.

To supply an independent accuracy-only observation, set
`BenchmarkCase.prepare_reference` and give `case.reference` a distinct name.
The runner calls it once, validates its output and invokes
`compare_reference(snapshot, snapshot)` even without timed verification.
The callback must check an independent expected result. A named manifest
can also measure the implementation under `case.timed_reference`.

A failed reference preflight blocks its candidates. Mismatches retain available
timings and have no speedup. Numerical modes require at least one passing
candidate and no mismatches. Pure performance requires at least one completed
measurement from the requested candidates and no validation failures.
Optional exclusions retain their reasons. The median speedup is the
selected performance baseline median divided by the candidate median.
Both must be passing timings from the same case. A passing result establishes
only the declared checks. See the [coverage inventory](../../docs/benchmarking.md).

Raise `BenchmarkUnavailable` or `BenchmarkNotApplicable` with a nonempty reason
during preparation to record an exclusion. If the workload factory or its
context manager signals one before providing a case, `run_manifest` marks the
reference as excluded and all candidates as `not_run`. The suite fails and
continues with later points and seeds. Named comparisons keep the declared
names. Sweeps use `reference` and `candidate` until a case supplies names,
with both settings in `conditions.comparison`. Errors during execution,
comparison or cleanup still propagate.

For a standalone factory, `BenchmarkReport.excluded` builds the same failure
report from the preparation exception, declared case name, reference, variable,
candidates, conditions, warmup and repeat counts. Set `verify_timed` to the
requested mode (default `False`). This report has no samples or speedups.

## Measured costs and simulation

Call `ProfileDatabase.record` with an operation signature, measurement source
and duration in seconds. Include hardware, backend, precision, layout and
parallel configuration when they affect the result. `estimate` retrieves the
statistics for that exact key and source. The database keeps unobserved memory
peaks as `None`. Writes belong on the planner or controller thread.

`attach_estimates` takes an explicit mapping from task IDs to profile keys or
source-specific `ProfileBinding` values. Host-observed intervals include waits
and need explicit opt-in for use as service costs. The returned graph preserves
execution bindings and logical task values. Graphs that require distributed
certification need a fresh certificate after attaching estimates.

`simulate` uses the graph's estimated durations, dependencies, queues and
resource claims. Its makespan depends on the supplied estimates and resource
model. Runtime measurements of a real step can calibrate those estimates.
Host spans and CUDA transfer-lane timings are collected by the execution
backend. [Runtime profiling](../../docs/runtime_profiling.md) ·
[Planning with measured costs](../../docs/planning.md#feeding-measured-costs-into-task-scheduling)

### Prepared module comparisons

`PreparedModuleBenchmark` connects one complete logical reference to a
stateful or parallel execution. A declaration can select local devices or
group backends. Use `case(resources=...)` or pass an explicit workload-to-resource
mapping as `resources` to `register_benchmarks`. The owner supplies setup, reset,
observation and cleanup. Python resources are never loaded from JSON.
The default reference uses FP32, or FP64 for FP64 inputs. The optional Python
`rtol` and `atol` are nonnegative finite values for timed comparisons.
`reference_outputs` checks the logical CPU result without creating a group.

Register composed experiments with `distributed=True` when every participant
must execute the same schedule. Select them with `--distributed` and a manifest.
Unqualified local runs omit distributed and device-incompatible defaults.
Unqualified distributed runs preserve the communication sweep. Name a module
explicitly to supply its required parallel layout.

# Benchmarking

Use `run_benchmark` for a single `BenchmarkCase` or `run_manifest` for
a collection of comparisons. Both work with the installed package and the
Python standard library. Each caller supplies its own workloads, reference
calculations and numerical criteria.

| Task | Public entry points | Source |
| --- | --- | --- |
| Read an experiment document | `parse_manifest`, `BenchmarkDefinition` | [schema.py](schema.py) |
| Bind workload IDs and expand sweeps | `BenchmarkRegistry`, `BenchmarkPoint` | [registry.py](registry.py) |
| Run a file across seeds | `run_manifest`, `BenchmarkSuiteReport` | [suite.py](suite.py) |
| Time an implementation and check its results | `BenchmarkCase`, `PreparedBenchmark`, `run_benchmark` | [runner.py](runner.py) |
| Format a single report | `format_report` | [report.py](report.py) |
| Validate CPU/CUDA targets and record a supplied Torch environment | `target_device`, `device_metadata` | [torch_support.py](torch_support.py) |
| Record measured costs and estimate graph execution | `ProfileDatabase`, `simulate` | [database.py](database.py), [simulation.py](simulation.py) |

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

Run the following code in the same directory.

```python
from contextlib import nullcontext
from tierweave.benchmarking import (
    AccuracyCheck, BenchmarkCase, BenchmarkRegistry, PreparedBenchmark, run_manifest,
)

def validate(point):
    params = point.definition.parameters
    if set(params) != {"count"} or type(params["count"]) is not int or params["count"] < 1:
        raise ValueError("Expected a positive integer count")
    if point.definition.variable is not None or point.definition.baseline != "loop":
        raise ValueError("Expected named implementations with a loop baseline")

def factory(point, *, seed, device):
    n = point.definition.parameters["count"]
    values = range(n)

    def loop():
        total = 0
        for value in values:
            total += value
        return total

    def prepare(name):
        implementations = {"loop": loop, "builtin": lambda: sum(values)}
        return nullcontext(PreparedBenchmark(run=implementations[name]))

    def compare(reference, actual):
        valid = reference == actual == n * (n - 1) // 2
        return [AccuracyCheck("total", valid, "exact integer sum", {"total": actual})]

    return BenchmarkCase("sum", "loop", "method", {}, "integer addition", prepare, compare)

registry = BenchmarkRegistry()
registry.register("integer.sum", factory, validate=validate, candidates=["builtin"])
result = run_manifest("experiments.json", registry=registry, name="total",
                      overrides={"parameters": {"count": 5000}}, seeds=(1, 2))
print(result.format_text())
assert result.passed
```

## Binding and configuration

- Each registry belongs to its caller. A document can select only an explicitly
  registered workload. Arbitrary module names and executable expressions have
  no role in resolution. Use trusted Python factories and validators.
- `registry.resolve(path)` expands experiments in declaration order, running
  the optional validator on every point before selecting by name. Keep the
  validator free of model allocation. A factory receives a point plus
  `seed` and `device` and returns a case or a context manager yielding one.
- A named comparison declares a string baseline and a list of candidates.
  Supply `candidates=` at registration to constrain that list and enable
  `"registered"` discovery. The actual case reference must match the baseline.
- A sweep replaces `candidates` with a single `variable`, for example
  `{"depth":[1,2,4]}`, and sets `baseline` to `{"depth":1}`. Use `fixed`
  for the unchanged settings. The factory calls `point.settings()` to get two
  independent dictionaries. Its case uses `case.reference` and `case.variable`
  as the two implementation names. The runner measures a fresh pair per point.
- With a named experiment, `overrides` accepts a mapping or JSON string.
  Use existing fields and parameter types. Invalid axes, unknown fields,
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

A failed reference blocks its candidates. Mismatches retain timings and have
no speedup. Each point needs at least one passing candidate and no mismatches
to pass. Optional exclusions retain their reasons. The median speedup is the
reference median divided by the candidate median. A passing result establishes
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

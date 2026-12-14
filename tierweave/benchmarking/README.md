# Benchmarking

Use `tierweave.benchmarking` to compare implementations on the same workload,
store measured operation costs, or simulate a graph. Benchmark cases live with
the code that owns the workload. Importing the shared package requires only the
Python standard library and TierWeave core.

| Task | Entry point | Source |
| --- | --- | --- |
| Check results against a reference and measure execution time | `BenchmarkCase`, `PreparedBenchmark`, `run_benchmark` | [runner.py](runner.py) |
| Store observations and attach estimates to tasks | `ProfileKey`, `TensorSignature`, `MeasurementSource`, `ProfileDatabase` | [database.py](database.py) |
| Model lane occupancy, communication queues and shared capacity | `simulate`, `SimulatedSpan`, `Simulation` | [simulation.py](simulation.py) |

## Comparison cases

A case fixes the workload, reference, comparison variable and completion
boundary. For each implementation the runner prepares resources, warms up,
records repeated completed wall times and takes a separate observation for
the case's accuracy checks. `report.to_dict()` includes the individual
durations in seconds, median, p95, numerical checks and implementation status.
An owner can provide a separate memory measurement with a named scope.
The [development handbook](../../docs/development/optimization.md#benchmark-comparison-rules)
defines what each case owns and how to report alignment, applicability and performance.

```python
from tierweave.benchmarking import run_benchmark
from tierweave.modeling.gpt.components.norm.benchmark import rms_norm_case, rms_norm_candidates

case = rms_norm_case(shape=(2, 8, 64), device="cpu", mode="training")
report = run_benchmark(case, rms_norm_candidates(), warmup=2, repeats=5)
for result in report.to_dict()["results"]:
    print(result["candidate"], result["status"], result["median_seconds"])
```

The RMSNorm training comparison checks the output, input gradient and scale
gradient. The attention training case checks eager and SDPA on the same full
causal sequence, including gradients of both projections. Inference has
workload-specific probes for complete decode calls and for the time to the
first and subsequent generated tokens.
[RMSNorm](../modeling/gpt/components/norm/README.md#compare-rmsnorm-implementations) ·
[Attention training](../modeling/gpt/components/attention/README.md#compare-attention-training-implementations) ·
[Inference measurements](../inference/benchmark.py)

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

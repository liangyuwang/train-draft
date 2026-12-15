# Benchmarking

Use `tierweave.benchmarking` to compare implementations on the same workload,
store measured operation costs, or simulate a graph. [Executable cases](../../benchmarks/README.md)
read declarations kept alongside the features they measure. Importing the shared package requires only the
Python standard library and TierWeave core.

| Task | Entry point | Source |
| --- | --- | --- |
| Read versioned, data-only declarations | `parse_manifest`, `BenchmarkDefinition` | [schema.py](schema.py) |
| Format timing and accuracy reports | `format_report` | [report.py](report.py) |
| Check results against a reference and measure execution time | `BenchmarkCase`, `PreparedBenchmark`, `run_benchmark` | [runner.py](runner.py) |
| Validate a requested CPU/CUDA target and record an already loaded Torch environment | `target_device`, `device_metadata` | [torch_support.py](torch_support.py) |
| Store observations and attach estimates to tasks | `ProfileKey`, `TensorSignature`, `MeasurementSource`, `ProfileDatabase` | [database.py](database.py) |
| Model lane occupancy, communication queues and shared capacity | `simulate`, `SimulatedSpan`, `Simulation` | [simulation.py](simulation.py) |

## Run a comparison

Start with `python scripts/benchmark.py list` to discover the declarations.
See the [suite guide](../../benchmarks/README.md) for `run` and `official`.
For an interactive comparison with PyTorch available, choose one case in
[scripts/benchmark.py](../../scripts/benchmark.py). The defaults use CPU,
two warmups and five timed samples per implementation.

```sh
python scripts/benchmark.py rms-norm --mode decode --shape 2 1 64
python scripts/benchmark.py attention-training --shape 2 8 64 --heads 4
python scripts/benchmark.py prefix-reuse --branches 8 --prompt-length 32 --steps 3 --page-size 16
python scripts/benchmark.py gradient-accumulation --elements 4096 --contributions 8
python scripts/benchmark.py training-step --option offload.weight --microbatches 4 --batch-size 8 --width 16
python scripts/benchmark.py training-step --workload gpt --reference '{"offload.weight":true,"engine.prefetch_depth":1}' --candidate '{"offload.weight":true,"engine.prefetch_depth":2}'
```

Each command writes one JSON report to stdout. Use `--device`, `--seed`,
`--warmup`, `--repeats`, `--rtol` and `--atol` to control the comparison.
`conditions` includes the Git revision and dirty flag when Git can read
the checkout. The two component commands discover registered implementations
and take a `--dtype` and `--shape` in batch, query and hidden order.
Their `metadata.tensor_bytes` records logical payload sizes of inputs,
parameters, cotangents and observed results. Aliasing, temporary workspace
and allocator peaks require separate accounting.
The [prefix workload](../inference/README.md#compare-explicit-prefix-reuse)
uses a small FP32 GPT with SDPA and fixed decode inputs.
The [gradient workload](../training/state/README.md#compare-gradient-storage)
checks each storage recipe independently and reports drift from FP32.
The [completed training step](../training/engine/README.md#compare-completed-training-steps)
offers `--workload linear` (the default) and a two-layer `--workload gpt`, both
single-rank FP32 workloads with recomputation and CPU AdamW.
The GPT workload uses sequence length 8 and vocabulary size 32. The `--width`
argument sets its hidden width (a multiple of four) or the linear layer's input/output width.
Choose `--option offload.weight` (the default), `offload.grad`, or
`precision.grad_storage_dtype` to vary one registered setting against `baseline`.
BF16 gradient storage is currently supported only by the linear workload.
For configuration comparisons, use `--candidate` and optionally `--reference`
with JSON objects instead of `--option`. Each side starts from the same defaults.
Repeat shared overrides in both objects. The GPT example holds weight offload
enabled while changing only prefetch depth. Supported settings also include
`engine.optimizer_window` and `engine.grad_transfer_window`.
JSON comparisons use `configuration` as both the variable and candidate name.
See `conditions.configuration.effective_changes` for controls that actually differ.
Each trial times the second update with a warm plan cache through training-state
and weight publication. Setup, state reset, the first update and numerical
checks stay outside that timing.
`--rtol` and `--atol` control only the comparison against the baseline.
Independent checks of each precision recipe still apply.
The report records the configuration change, logical tensor bytes and named
memory scopes. CPU offload comparisons do not establish CUDA transfer performance.

A mismatch or unavailable reference gives a nonzero exit code and preserves
the report. Inapplicable or unavailable optional implementations carry a
reason. Check for a `passed` candidate before interpreting relative timings.
Setup or execution errors fail the command with a diagnostic on stderr.

For a passing candidate, `median_speedup` divides the reference median by
the candidate median. It is null without a valid comparison or positive
medians. A ratio above one means less elapsed time for this case. The optional
`--min-speedup` requires at least one measured candidate and every measured
candidate to pass its checks and meet the requested ratio. The CLI preserves
the report and returns status 1 on failure. Set a threshold only for a
controlled device and workload. See the [coverage inventory](../../docs/benchmarking.md)
for the implemented comparisons and remaining gaps.

## Inspect registered options

The `options` command accepts `training`, `offload` or `precision` and needs
no PyTorch installation. Without a candidate it emits the full option schema.
Supply JSON objects to compare registered values against explicit settings or
the registry defaults.

```sh
python scripts/benchmark.py options training
python scripts/benchmark.py options offload --candidate '{"offload.grad":true}'
python scripts/benchmark.py options precision --reference '{"precision.grad_storage_dtype":"float32"}' --candidate '{"precision.grad_storage_dtype":"bfloat16"}'
```

This is a static [configuration comparison](../configuration/README.md).
Invalid inputs return status 1 with both validation records and null changes.
No timing or numerical conclusion follows from the declarations.

## Comparison cases

A case fixes the workload, reference, comparison variable and completion
boundary. For each implementation the runner prepares resources, warms up,
records repeated completed wall times and takes a separate observation for
the case's accuracy checks. When provided, `validate_sample` runs on each timed
result after synchronization and before reset. With `verify_timed=True`, the
runner also requires `compare_reference` and checks each timed result against
a separate baseline observation. Validation runs outside the measured interval. `report.to_dict()` includes the individual
durations in seconds, median, p95, numerical checks and implementation status.
An owner can provide a separate memory measurement with a named scope.
The [development handbook](../../docs/development/optimization.md#benchmark-comparison-rules)
defines what each case owns and how to report alignment, applicability and performance.

```python
from tierweave.benchmarking import run_benchmark
from benchmarks.workloads.rms_norm import rms_norm_case, rms_norm_candidates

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
[Inference measurements](../../benchmarks/workloads/inference.py)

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

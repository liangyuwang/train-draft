# Benchmark metrics

A workload declares its logical work or an observation in its own input
factory. Only the comparison runner processes these declarations. Ordinary
model forwards, optimizer updates and communication calls collect no metrics.

## Reading a report

Each timed result has a `metrics` list. The report's `metric_rankings` is the
union of the available columns. A column compares only entries with the same
name, unit, direction, kind and definition within that comparison. Missing
observations stay absent. An untimed numerical reference has no metrics.
A failed measurement or numerical mismatch keeps its diagnostic evidence
and receives no rank. In performance-only runs, `measured` means the run
has timing evidence without an accuracy verdict. Equal values share a rank.

- **Measured** latency is the median completed wall time in milliseconds.
  Lower is better. Each distributed sample takes the slowest participant's
  completed time before any statistics are calculated.
- **Derived** fixed-work rates divide the declared `amount` by the median
  duration in seconds. Higher is better. A zero-duration sample prevents
  computing a rate. A metadata-backed metric uses the median of its own
  raw observations. The p95 field uses the nearest rank among the relevant
  observed durations, per-call rates or metadata samples.
- **Estimated** rates use a stated mathematical model of work. They are
  unsuitable for inferring actual instruction counts or physical link usage.

The full timed boundary in `timing_scope` applies even when the work count
excludes overhead. The fixed-work amount uses decimal units, with one GB
equal to 10⁹ bytes and one TFLOP equal to 10¹² floating-point operations.

## Logical work

For a batch of B sequences, T new tokens per sequence, L tokens of prepared
history, hidden width H and intermediate width I, token throughput uses B×T.
Training steps include all microbatches. Parallel workloads count the global
logical input once across ranks and exclude duplicated inputs and padding.
Prefix reuse counts each request's logical prefix and continuation.

Each GPT family defines its forward multiply-add count alongside its equation.
The [shared rate calculation](../tierweave/modeling/gpt/components/declarations.py)
uses two FLOPs per multiply-add.
Training multiplies these counts by three for the forward, input gradient
and weight gradient products. The same effective count applies to quantized,
parallel and floating implementations of a given workload.

| Work | Multiply-adds |
| --- | --- |
| [Attention](../tierweave/modeling/gpt/components/attention/softmax.py) QKV and output projections | 4 × B × T × H² |
| Causal QK and probability-value products | 2 × B × H × (L × T + T × (T + 1) / 2) |
| [Dense FFN](../tierweave/modeling/gpt/components/ffn/dense.py) | B × T × H × I × M, with M = 2 for GELU and 3 for SwiGLU |
| [MoE](../tierweave/modeling/gpt/components/ffn/moe.py) with E experts and K selected experts per token | B × T × H × (E + K × I × M) |
| [Head](../tierweave/modeling/gpt/components/head/linear.py) over V vocabulary entries | B × T × H × V |

MoE reports `logical_expert_load` in metadata. The CPU FP32 router on
the logical fixture gives the assignment count, empty experts, largest
expert load and peak-to-mean ratio before padding. Native low-precision
routing may differ. No kernel instrumentation is required.

A block sums attention and FFN. Full GPT cases include every block and
the vocabulary projection. These counts exclude embedding lookups, scalar
operations, activation functions, softmax, normalization, quantization,
copies, communication, routing overhead, recomputation, loss and optimizer
math. Gated DeltaNet and embedding comparisons report token rates alone
alongside latency.

Optimizer throughput counts parameter elements processed. Accumulation
counts every contribution. Gradient statistics over raw tensors count all
gradient elements. Merging partial summaries counts only the summary bytes.
Logical bandwidth counts the declared input and output tensor bytes once
each, including both reads and writes for in-place optimizer state.
[RMSNorm](../tierweave/modeling/gpt/components/norm/rms.py)
counts activation input, output and scale, plus their gradients during
training. The metric excludes temporary tensors and extra memory passes.

## Communication and serving

[Communication comparisons](../tierweave/communication/comparisons.py) use
the logical payload per rank. All-gather counts the gathered tensor and
reduce-scatter the full input. All-to-all counts the mean outgoing bytes,
including self. Differentiable cases add the adjoint payload. Routed cases
count the expanded activation and gradient without padding, gate or index
bytes. Weight handoff counts one model per receiver in aggregate. A barrier
has no payload rate.

Estimated bus bandwidth multiplies logical GB/s by 2(P−1)/P for all-reduce
and by (P−1)/P for all-gather, reduce-scatter and equal-split all-to-all,
where P is group size. This operation-level normalization also applies to
batches of all-reduces. A provider may implement the same logical operation
using a different physical transfer schedule. Variable splits, rooted calls
and point-to-point operations have no bus estimate.

[Serving](../examples/benchmarking/workloads/online.py) measures TTFT from
burst submission to each request's first token publication and ITL between
successive publications of that request, both in seconds. Lower is better.
Generated tokens per second use the total generated count divided by the
time from burst submission to the last publication. These observations
exclude warmup, scheduler startup and shutdown. Whole-call latency includes
scheduler startup, completion, retirement and shutdown.

## Declaring an additional metric

Use [Metric](../tierweave/core/comparison.py) in a case or in a prepared
trial when a quantity depends on group size or the selected implementation.
A fixed-work rate supplies a positive `amount`. A sampled metric instead
supplies a `source` key naming a list of numeric observations in the
result's metadata. The runner evaluates no manifest expressions.

```python
from tierweave.core.comparison import Metric

metrics = (
    Metric("requests_per_second", "requests/s", "Completed requests in a fixed burst", amount=8),
    Metric("queue_wait", "s", "Time from enqueue to admission", source="wait_seconds",
           direction="lower", kind="measured"),
)
```

The [aggregation functions](../tierweave/benchmarking/metrics.py) operate
on completed samples and JSON-compatible metadata without loading a tensor
backend. See the [regression tests](../tests/test_benchmark_metrics.py).

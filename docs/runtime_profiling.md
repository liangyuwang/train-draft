# Runtime staging and transfer profiling

Detailed measurements are opt-in and use the existing runtime. They do not
install a profiler, synchronize the CUDA device, or change communication order.

```python
from tierweave.runtime import Executor, TorchBackend

with TorchBackend("cuda", cpu_workers=2, profile=True) as backend:
    executor = Executor(backend)
    # Pass executor to TrainingEngine as usual.
    result = executor.run(graph)
    result.write_trace("runtime-trace.json")
    host_intervals = result.runtime_spans
    transfer_lane_durations = result.device_timings
```

For the toy training example, use `--profile-runtime --trace runtime-trace.json`.
For `TrainingEngine.train_step`, the same measurements are available through
`step_result.execution`. `ThreadBackend(profile=True)` records host measurements
without requiring PyTorch. The collector resets at each drained graph execution;
earlier `ExecutionResult` objects retain their own measurements. Disabled
profiling does not create CUDA timing events or read clocks in staging hooks.

## What the measurements mean

`ExecutionResult.spans` retains the existing host-observed submission-to-completion
intervals. These include asynchronous waiting and executor polling latency, so
they are not GPU service times.

Supported `TaskValue` nodes remain in these logical spans and in admission
measurements even though they create no native task, worker Future or CUDA event.
Their spans end when the existing completion prerequisites retire. Consequently,
logical task/span counts do not measure native submission counts, and these
nodes have no separate device timing. Compiler previews report declared value
semantics and candidate eligibility; backend support determines actual inlining.

`runtime_spans` contains synchronous host intervals, attributed to task ID,
lane, and worker thread. The `started` and `completed` times are seconds relative
to this execution's start. The trace puts these intervals on host-thread tracks:

| Category | Meaning |
| --- | --- |
| `lock_wait` | Time spent acquiring the named lock, excluding its critical section. Uncontended acquisitions are also recorded. |
| `cpu_copy` | Synchronous CPU staging copy, with logical payload `bytes` where available. |
| `cpu_accumulate` | CPU gradient accumulation, distinct from receiving the gradient by DMA. |
| `cpu_epoch` | Training-owned gradient arena version check and any required first-contribution clearing. A check does not necessarily clear memory. |
| `admission_wait` | Time from entering the executor ready queue to host submission, including capacity, observed dependency-completion and backend gates. |

An admission interval starts only after all submission prerequisites have been
enqueued. It does **not** measure time spent waiting for prerequisites to be
submitted, CPU worker-queue time, or a precise receive-slot stall. Its metadata
lists all completion dependency IDs and the dependency/resource/backend blockers
actually observed during admission. With profiling enabled, the host-observed
task spans also expose their dependency IDs in the trace. Inspect a
`gradient_reserve` task's previous gradient-release dependency and that release's
CPU accumulation interval to identify window backpressure. Do not label the
whole admission interval as a slot wait or add dependency intervals together.

`device_timings` contains CUDA-event durations for H2D and D2H **lane tasks**.
The start event follows that task's dependency waits; the end event follows its
action. Durations are collected only after the existing completion event is
ready. Timing introduces no extra `synchronize()` call. A task may include
multiple transfers, conversions, and gaps while the host issues work, so this
is not a measurement of each individual DMA kernel. Use a device profiler for
that finer attribution.

CUDA event clocks are not aligned with host monotonic timestamps. Consequently,
`write_trace` writes these durations into the separate JSON `deviceTimings`
array with source `cuda_event_lane`, rather than drawing misleading GPU spans
at host submission timestamps. CUDA-disabled fallback execution has no such
durations.

## Comparing runs

For a CPU training step with identity Transformer blocks, run the
[Python overhead probe](../examples/benchmarking/experiments/python_overhead.py) from the checkout:

```sh
python scripts/benchmark.py python-overhead --device cpu --case training-noop \
    --training-layers 24 --training-microbatches 32 --warmup 3 --samples 13 \
    --iterations 1 --output /tmp/training-noop.json
```

The probe uses a single-rank resident GPT with retained activations. It replaces
the block calculation inside parameter injection. Parameter guards, the original
lease, activation gradients, embedding, head, loss and AdamW all run. The block
weights have no gradient contribution. Divide the drained step wall time by the
logical task count for amortized time per task. The JSON also reports backend
submissions by lane, excluding inlined value nodes. Add `--trace` to measure
the cost of collecting the executor's host completion spans.

Compare the same model, microbatch count, bucket/window settings, rank topology,
thread counts, and CPU memory placement. Inspect per-rank copy and lock intervals
before combining ranks. CPU copy `bytes` is logical payload, not total DRAM bus
traffic: a copy both reads and writes memory. Nested intervals and concurrent
tasks overlap, so summed category durations are not fractions of step wall time.
Profiling itself adds timestamp/recording and CUDA-event overhead; measure final
throughput separately with profiling disabled.

Adapters can add host measurements using public runtime hooks:

```python
from tierweave.runtime import profile_lock, profile_span

with profile_lock(lock, "adapter.buffer"):
    reserve_metadata()
with profile_span("adapter.copy", "cpu_copy", bytes=payload_bytes):
    copy_cpu_payload()
```

Hooks bind automatically to the current backend task, including CPU worker
threads, and become no-ops outside a profiled task. Metadata must be JSON-safe;
do not attach tensors or other objects that retain training storage.

### Optimizer step comparisons

The [optimizer benchmark](../examples/benchmarking/experiments/training_optimizer.py) times
completed single-rank training steps with fixed seeds, FP32 math,
resident weights, CPU master weights and optimizer state.
The `dense` workload runs a four-layer nanoGPT with per-head attention Muon.
By default the `matrices` workload updates 64 independent 32×32 Muon parameters with two
microbatches. `--bucket-matrices` selects how many share a storage bucket.
To compare task scheduling, use the same script, bucket size and matrix
budget on both checkouts. To measure Muon batching, vary only the matrix
budget on a single checkout.

For offloaded AdamW, use `--workload matrices --optimizer adamw --matrix-width 128
--bucket-matrices 8`. Compare each checkout with `--gradient-residency cpu` and
`--gradient-residency device` independently. The diagnostic step counts native
fused AdamW calls. Use `--save-state` to compare published weights, masters,
gradients and moments to floating-point tolerances after the timed steps.

```sh
python scripts/benchmark.py training-optimizer --source-root /path/to/checkout \
    --workload matrices --device cuda --bucket-matrices 4 --matrix-batch-mib 0 \
    --warmup 4 --samples 11 --verify-dispatch --output /tmp/optimizer-step.json
```

Repeat with `--matrix-batch-mib 16` on the same checkout and with
`--workload dense`. Each JSON records elapsed samples, graph counts, the
framework source digest and runtime versions. With `--verify-dispatch`, a
separate fresh step reports the observed native submissions by lane and the
matrix shapes entering Muon's orthogonalization phase. CUDA runs synchronize
at each sample boundary. CPU runs include all training work on the fallback
backend.

The [distributed optimizer benchmark](../examples/benchmarking/experiments/tp_optimizer.py)
runs the complete step with TP2. Four ranks add DP2, with alternating shard
owners across replicas. Each input is projected by independent row-sharded
matrices, and the loss sums squared errors over the resulting output shards.
The whole-matrix workload assembles gradients and returns directions by
all-to-all. `--layout heads` keeps complete four-way head units local. Both
use two microbatches, gradient clipping, device gradients and CPU master and
optimizer state. Each timed sample includes publication and reports the
maximum elapsed time among ranks. Control barriers and the optional dispatch
tracing run outside the timing interval.

```sh
torchrun --standalone --nproc-per-node=4 scripts/benchmark.py tp-optimizer \
    --device cuda --layout whole --group-mib 256 --matrix-batch-mib 16 \
    --verify-dispatch --output /tmp/tp-optimizer.json
```

Compare with `--matrix-batch-mib 0` at the same group target, and repeat
with `--layout heads`. To isolate the transport target, use two ranks,
`--matrices 18 --shape 32 32768 --layout whole --matrix-batch-mib 0`
and compare `--group-mib 64` and `256`. This gives 72 MiB of complete FP32
gradients and changes the number of microgroups. Each JSON includes per-rank
latencies, planned group sizes, host slot bytes and hashes of the final
drained model and optimizer tensors. Dispatch diagnostics record the ordered
all-to-all task IDs and the shapes entering Muon on each rank.

For a compiled comparison, add `--compile-optimizer` to both runs and vary
only `--matrix-batch-mib`. Both scripts use Inductor for optimizer math.
The ordinary matrix benchmark also accepts `--cpu-workers`. Match the
worker count between variants. The JSON records the compiler graph count at
the end of warmup and at the end of timing. Equal counts help verify that
the samples covered warmed execution. On CPU, dispatch diagnostics count
the observable native matrix-product calls during a separate warmed
optimizer step. Other lowerings can implement products inside generated code.
Use `--save-state` to keep final tensors for a numerical comparison across
implementations when their hashes differ.

Use the largest rank time for each step before taking the median and p95.
Compare host slot bytes alongside latency when changing the transport target.
The target describes complete FP32 gradients per microgroup. Several buffers
and overlapping groups can be live together. To measure overlap on NVIDIA,
collect a separate device timeline for the same configuration and inspect DP
reduction, TP exchange and host transfers against the compute streams. Restore
uninstrumented execution for the final step timing.

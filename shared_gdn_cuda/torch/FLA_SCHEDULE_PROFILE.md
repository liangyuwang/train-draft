# Measured traffic for the official-FLA scheduling experiment

`benchmark_fla_schedule.py` supplies unprofiled latency, allocator peaks, and
numerical comparisons. This companion records **actual kernel-attributed DRAM
and L2 counters** for a matching workload; allocation sizes are never substituted
for traffic. Neither script establishes SRAM residency or zero HBM accesses.
Nothing installs packages, builds a native extension, or downloads FLA.

First run the benchmark and check numerical agreement. Match configuration,
seed, source identity, FLA installation, device, checkpoint mode and schedule
before comparing profiles. The profiler does not independently validate
numerical agreement. Both paths use the same official FLA BF16 forward/backward
core, BF16 parameter leaf and FP32 recurrent/convolution cache. Parameter-leaf
gradients retain official autograd semantics; this experiment does not claim the
native backend's FP32 accumulated-parameter-gradient contract.

## Collect one workload

From the repository root on the GPU machine with existing PyTorch, FLA and
Nsight Compute:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.fla_schedule_traffic collect \
  --device-index 0 --output-prefix shared_gdn_cuda/build/fla_schedule_L4_window_bwd \
  -- --schedule window_major --checkpoint module --phase backward \
  --loops 4 --length 8192 --batch-size 1 --window-size 2048 --chunk-size 64 --warmup 3
```

Repeat with `loop_major` and `loop_major_windowed`, identical dimensions/seeds,
then loops `1`, `4`, `16`; repeat for `prefill` and `forward_backward`. Compare
both `--checkpoint none` and `--checkpoint module` in training. Prefill disables
autograd, so its *effective* checkpoint mode is always `none` (also recorded).
`loop_major_windowed` has the same FLA call shapes/checkpoint units as
`window_major`; their difference isolates ordering. `loop_major` changes call
sizes and checkpoint granularity too. Windowed orders preserve state gradients.

Each run produces:

- `.profile.json`: exact workload, schedule/checkpoint/phase, source hashes,
  installed FLA provenance, device, and the unique NVTX range.
- `.ncu-rep` and `.csv`: original Nsight report and raw counter rows in base units.
- `.collection.json`: metric discovery result, ncu version/argv, run identity,
  success status and raw/profile file digests.
- `.traffic.json`: validated per-invocation counters and aggregate measured bytes.

Prefixes must be unique; existing files are not overwritten. Missing dependencies
or profiling permissions fail visibly, without installation or a fabricated
measurement. `collect --emit-only ...` queries the locally available counters and
prints an argument array and shell-quoted command without running a profile.
Use ordinary `collect` to produce the provenance-bound report set.

To revalidate/import the captured CSV and metadata later:

```bash
python3 -m shared_gdn_cuda.torch.fla_schedule_traffic import \
  --manifest shared_gdn_cuda/build/fla_schedule_L4_window_bwd.collection.json \
  --report shared_gdn_cuda/build/fla_schedule_L4_window_bwd.reimported.json
```

The importer rejects changed/stale files, incomplete collections, duplicate
counter rows, missing counters for any invocation, unsupported units and
nonfinite values. `parse_ncu_csv(text)` can inspect a separate raw CSV, but its
result explicitly has `scope_verified=false`; raw CSV alone cannot establish
which workload or NVTX scope produced it. Repeated headers and quoted commas in
kernel names/counter numbers are accepted. SI prefixes use 1000; IEC prefixes use
1024. Scaled exports may already have lost precision: prefer the collector's
`--print-units base` export.

## Collect the benchmark grid with one command

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m shared_gdn_cuda.torch.fla_schedule_traffic collect-sweep \
  --benchmark-report reports/fla_schedule.json \
  --output-dir shared_gdn_cuda/build/fla_schedule_counters \
  --loops 1 4 16 --phases prefill backward forward_backward
```

The sweep takes exact shapes, weights/input seed, device, window/chunk size,
loops, schedule and checkpoint mode from each benchmark row. Only measured rows
that passed schedule-agreement checks are profiled. Filter `--loops`, `--phases`
or `--schedules` to bound Nsight's potentially substantial replay cost. Omitting
filters collects every qualified row. Use a fresh output directory for repeats.

`traffic_summary.json` links each result to the benchmark case/result indexes and
a hash of **source + runtime + complete workload + schedule/checkpoint/phase**.
Current experiment source must match the benchmark before starting; after each
capture, the profiler's full identity (including installed FLA source and GPU)
must match before any measured totals attach to the row. Unavailable, failed and
mismatched captures retain `traffic: null` with a reason. A successful timing row
is never reclassified using fabricated traffic. The summary includes the input
benchmark digest, per-case report links and the actual collector commands.

## Scope and replay

Exactly one warmed sample is enclosed in a unique NVTX push/pop range. Setup and
warmups are outside. For backward-only collection, a fresh forward graph is
prepared and synchronized **before** the range; backward checkpoint replay is
**inside**. `--nvtx-push-pop-scope process` covers CUDA launches from autograd
worker threads, not just the Python thread. Full forward/backward collects both
parts together. Decode is not part of this prefill/training schedule experiment.

The collector discovers these exact metrics using installed `ncu --query-metrics`
and refuses collection if any is unavailable:

| Metric | Report meaning |
| --- | --- |
| `dram__bytes_read.sum` | kernel-attributed device DRAM read bytes |
| `dram__bytes_write.sum` | kernel-attributed device DRAM write bytes |
| `lts__t_sectors_op_read.sum` | requested L2 read sectors |
| `lts__t_sectors_op_write.sum` | requested L2 write sectors |

L2 sector counts are converted at **32 bytes per sector**; these are transaction
volumes, not unique tensor bytes. Read/write sums do not claim to cover every
operation class (such as separate atomic/reduction counters). Standalone copy
engine traffic and work outside the NVTX range are not included. Keep original
per-kernel records to identify changed launch counts or missing work.
[NVIDIA's quantities and memory-table documentation](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#quantities)
defines sectors and the sector-to-byte conversion.

The collection uses application replay with strict kernel matching,
`--cache-control none`, and `--clock-control none`. This avoids deliberately
flushing caches before every profiled kernel and reruns warmup for application
replay. It still **does not recreate uninstrumented execution exactly**: replay,
kernel serialization, allocator reuse, other GPU work and clocks can change
cache contents. Each profile is a separate process with its own warmup, while
the unprofiled benchmark interleaves schedules in randomized order; their cache
histories are not identical even when workload/source identities match. Repeat
profiles, keep the GPU workload controlled, and compare
both counter totals and invocation counts. Do not use replayed kernel durations
as ordinary end-to-end speed measurements. A capture with unmatched kernels is
an error rather than an incomplete aggregate.
[NVIDIA's CLI documentation](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html)
explains metric discovery, NVTX filtering, unit scaling and replay controls;
[the profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#application-replay)
describes application replay's requirements and cache limitations.

Host-only validation, requiring no third-party packages:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 tests/check_fla_schedule_traffic.py
python3 -m shared_gdn_cuda.torch.profile_fla_schedule --help
python3 -m shared_gdn_cuda.torch.fla_schedule_traffic --help
```

Synthetic CSV tests validate parsing/provenance contracts. They are not GPU
measurements; the CUDA/FLA/Nsight paths must still be exercised on the GPU host.

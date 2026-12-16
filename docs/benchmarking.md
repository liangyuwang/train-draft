# Benchmark coverage

This inventory connects implemented features to their current comparison evidence.
It does not expand backend support or turn correctness tests into performance claims.
Use the [benchmark API](../tierweave/benchmarking/README.md),
[comparison rules](development/optimization.md#benchmark-comparison-rules) and
[validation record](validation.md) for execution, methodology and recorded environments.

## Execution isolation

Only an explicit benchmark invocation may prepare comparison state or
collect measurements. Normal model, optimizer and communication calls
keep their original implementation, including when used as a reference.
Keep timing, validation, profiling and resource probes in the benchmark
execution path. See the [development contract](development/optimization.md#benchmark-comparison-rules).

## Execution modes

The CLI defaults to `both`. It checks the reference and candidates before
opening fresh timing contexts. Manifest runs also check each timed output
after completion by default. Use `--no-verify-timed` to keep only the
preflight and structural sample checks. Interactive cases can opt in with
`--verify-timed`. For the RMSNorm command use `--bench-mode` because
`--mode` already selects a model stage.

```sh
python scripts/benchmark.py run --builtin --name causal_attention_training --mode accuracy
python scripts/benchmark.py run --builtin --name causal_attention_training --mode performance --implementation sdpa
```

Accuracy runs one observation per implementation without clocks or warmups.
Performance skips the numerical oracle and reports `measured` with
`accuracy_requested=false`. A successful exit indicates completed measurement
only. Repeat `--implementation` for any subset of a named experiment, including
its ordinary reference implementation. With no selection, named comparisons
measure the declared candidates and any requested speed baseline. Sweeps
measure both configurations. An automatically added speed baseline alone
cannot satisfy a request if all candidates are excluded. For interactive commands combining
`--implementation` with `--min-speedup`, include the speed baseline and
at least one alternative. Failed checks disqualify timings from ranking.

For each implementation, declare fixed options in `metadata.settings` and
runtime capabilities in `metadata.environment`. Keep observed counts and
latencies separate. The runner checks the same [execution fields](../tierweave/benchmarking/evidence.py)
across accuracy and timing passes and between rounds. A change on any rank
disqualifies the implementation. Rates shared by the accuracy and timing
passes must count the same work per call. Timing can add metrics. The report
keeps earlier consistent samples and excludes the changed round. For group
trials, `checked_rank` identifies the source of the retained numerical checks
and `failed_ranks` identifies the participants reporting failures.

Local module fixtures check operand identity and PyTorch version counters
outside the timer, including tensor arguments in mappings, lists and tuples.
A modified operand invalidates the sample. Attempting to reuse the changed
fixture raises before the next call. Writes through raw storage or `.data`
can bypass version checks. Use a prepared trial with explicit reset for
workloads that intentionally mutate state.

## Timing profiles

`quick` keeps the default two warmups and five completed samples. For longer
comparisons request `stable` and a minimum total duration per implementation.

```sh
python scripts/benchmark.py run --builtin --name causal_attention_training --mode performance --implementation eager --implementation sdpa --profile stable --rounds 4 --min-seconds 1 --format text
```

Stable defaults to four rounds with alternating candidate order and at least
0.2 seconds of completed work per implementation across all rounds. Each round
opens a fresh context. After the requested warmup count, the last five calls
must lie within 10% of their median. Warmup stops after the larger of 20 and
the requested count. The report records convergence for each round. Each
round then requires at least `repeats` calls and its share of the duration.
The larger of 10,000 and `repeats` bounds each round. An unmet minimum fails
the measurement. Distributed runs use the maximum completed wall time across
participants for all adaptive decisions, outside the timed interval.

Reports preserve raw seconds, round counts, median, p95 and sample standard
deviation divided by the mean (CV). The conservative 95% median interval uses
order statistics with a two-sided Hoeffding bound and assumes independent,
identically distributed calls. Fewer than eight samples yield no interval.
Correlated calls, changing clocks and load can invalidate that assumption.
Inspect the raw data before interpreting small differences.

On CUDA, `--cuda-events` adds elapsed time on the selected device's current
stream and incurs event recording overhead. Other streams and host work
may fall outside that span. Completed wall time still determines ranking.
Compare runs with identical settings. Python callers can pass
`measurement=Measurement("stable", rounds=4, min_seconds=1)` to either runner.

## Resource observations

Use `--resources` or `Measurement(resources=True)` to open one fresh fixture
per eligible timed implementation after all timing rounds. The extra call
uses the same preparation factory, reset, work, completion and structural
checks as the timing pass. Changes in fixed execution settings invalidate
the resource observation. It contributes
no timing samples. Distributed reports keep each rank's observations.
The existing owner-provided `peak_bytes` fields retain their original scopes.

| Source | Examples |
| --- | --- |
| `observed` | Tensor payloads, allocated KV pool, native PyTorch allocator peak deltas and staging peaks |
| `declared` | Planned engine capacity and workspace with a known bound |
| `estimated` | Logical upper bounds on call payloads |

Allocator observations include allocated and reserved bytes after setup,
then peak increases through completion. They exclude numerical validation.
**Use an isolated process and device.** This option resets the process-wide
native PyTorch CUDA peak counters on that device. Other allocators report
an unavailable scope. External allocations need their own owner evidence.
A missing scope means unknown. Tensor extents, arena capacity and allocation
peaks overlap. Keep them separate. Communication inputs and logical outputs
describe local payloads and exclude wire protocol overhead.

## Compare saved reports

Save the same command's JSON output at each revision in the same environment.
The optional limit applies separately to each implementation. A workload
does not need to select a performance baseline.

```sh
python scripts/benchmark.py run --builtin --name causal_attention_training --mode performance --implementation sdpa --profile stable > before.json
# Run the same command on the next revision, saving to after.json.
python scripts/benchmark.py compare before.json after.json
python scripts/benchmark.py compare before.json after.json --max-regression-percent 5 --format json
```

The command accepts a single report or a suite. It reads data only and works
without PyTorch. It matches workload, label, seed and implementation, checks
recorded execution conditions, device, software, precision, group layout,
completion scope and sampling policy, and allows revision and dirty state to
differ. A report without explicit mode or profile uses the original `both`
and `quick` defaults. Missing timing evidence, different eligibility, duplicate
points and failed checks prevent comparison. An untimed reference or an
implementation excluded on both sides appears in the exclusion list.
When both reports declare a fixed amount of work under the same metric
name, unit and definition, the amounts must match.

Workloads can declare implementation options in `metadata.settings` and
runtime capabilities in `metadata.environment`. Both objects must match
across runs. Keep observations such as cache hits and latency samples outside
these objects. The comparison accepts older AdamW reports with flat
`foreach`, `fused` and `fused_cpu_kernel_available` fields and rejects
conflicting flat and nested values.

For a [pure Python CPU workload](../tierweave/benchmarking/README.md#run-a-comparison),
set `metadata.environment.runtime` to `"python"` and record `python_version`,
`platform`, `device_name` and `device="cpu"`. Keep Torch-specific fields out
of this declaration. The comparison checks interpreter and host identity and
rejects mixed runtimes. Use distinct seeds within a suite so each timing has
a unique comparison key. Use repeats or rounds for more samples of one seed.

For each row, change is `100 × (current median − previous median) / previous median`.
Medians come from completed raw wall times. Positive values indicate a slowdown.
The command exits with a failure for an incompatible report or an increase
strictly above the chosen limit. Without a limit the comparison is descriptive.
Pure performance reports remain unchecked for numerical accuracy. A warmup
warning means at least one round reached its cap before stabilizing.
A threshold does not establish statistical significance. Host load, clock
settings and runtime conditions absent from the reports still require control.

## Numerical references and performance baselines

**A reference defines the expected mathematical result. It has no speed
target.** Cover each supported logical configuration of the operation,
including the layouts used by parallel callers. A straightforward reference
may use more memory, reconstruct complete tensors or replay a full prefix.
It need not implement a candidate's low-precision kernel, communication
schedule, cache layout or packing scheme. Document any limits on the
reference's arithmetic and supported state.

| Question | What to hold fixed | What to compare |
| --- | --- | --- |
| Is the result correct? | Logical inputs, parameters, token order, initial state, randomness and upstream gradients | Each implementation's outputs and named gradients against the same reference in logical coordinates |
| Which implementation is faster? | Workload, precision, shape, device, parallel configuration, initial state and completion boundary | Completed timings of eligible implementations and [like-for-like metrics](benchmark_metrics.md) |

The reference implementation can enter the timing comparison under exactly
the same conditions as the other implementations. It can also be the
performance baseline. Any other eligible implementation can fill that role.
One measured implementation still provides useful timing and accuracy evidence.
A speedup requires two valid timings. Metric rankings require no baseline.

For example, check BF16 eager attention, SDPA and applicable FlashAttention
kernels against FP32 eager attention. Time the BF16 calls together and choose
SDPA as the performance baseline. The FP32 observation has no timing in
this comparison. Run an FP32 timing comparison to measure FP32 eager itself.

```sh
python scripts/benchmark.py run --builtin --name causal_attention_training \
  --override '{"parameters":{"dtype":"bfloat16","reference_dtype":"float32","performance_baseline":"sdpa"}}' \
  --format text
```

The example can report a gradient mismatch and return exit code 1.
See the [CPU findings](validation.md#logical-references-and-mixed-precision)
for the observed BF16 differences and how to interpret the timing rows.

For the [built-in module comparisons](../tierweave/benchmarking/README.md#compare-registered-modules),
`dtype` selects the measured precision. FP16 and BF16 default to an FP32
reference. FP32 and FP64 use their own precision by default. Choose FP64
explicitly where supported or set `reference_dtype` equal to `dtype` for
a same-precision comparison. Declared internal arithmetic still applies.
For example, eager QK scores, RMSNorm reduction and MoE router softmax use
FP32 even at an FP64 module boundary.

The runner generates the measured operands once and promotes those exact
values for a higher-precision reference. This isolates arithmetic differences
after input rounding. It checks the reference against an independent CPU
equation and compares candidates without rounding the reference result back
to the measured dtype. Reports preserve both dtypes, error counts and raw
timings. A mismatch disqualifies that row from ranking. A failed numerical
reference blocks comparisons. A failed speed baseline leaves other valid
measurements available without speed ratios.

### Checking parallel and cached components

Select `parallel_attention`, `parallel_dense_gelu`, `parallel_dense_swiglu`,
`parallel_moe_gelu` or `parallel_moe_swiglu` with `--builtin --distributed --name`.
Each compares the completed module on its actual group, including backward
and required gradient reductions in training. The timed functional path
reconstructs partitioned values across ranks. An independent, untimed
logical evaluation checks each local result. The default distributed sweep
runs communication primitives only. For example,

```sh
torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run --builtin --distributed --name parallel_attention --override '{"parameters":{"sequence_parallel":true}}' --format text
```

To separate network skew from expert imbalance, choose `split_mode` on
[All-to-All](../tierweave/communication/README.md#built-in-comparisons)
(`skewed`, `empty_source` or `empty_destination`). For a full MoE call, use
`--name parallel_moe_gelu --override '{"parameters":{"routing":"spread"}}'`
for idle experts across active ranks or `routing="hot"` for a shared hot set.

For a custom layout, use [`reference_outputs`](../tierweave/benchmarking/discovery.py) with the
complete logical input and named weights. Pass the complete output gradient
for training. The operation owner supplies the equation and parameter
schema. The caller supplies the parallel layout, process groups and any
replica reductions. The [projection helpers](../tierweave/benchmarking/projection.py)
select local coordinates without launching collectives.

- [Causal attention](../tierweave/modeling/gpt/components/attention/README.md#check-a-parallel-implementation-against-eager)
  applies one global causal mask before dividing tokens for CP and SP or
  selecting TP parameter shards. A decode check can replay all preceding
  tokens and return just the last query's result.
- [Dense FFN and MoE](../tierweave/modeling/gpt/components/ffn/README.md#check-a-parallel-ffn-against-the-full-reference)
  use declared TP row and column ranges or globally numbered experts.
  Compare the replicated router gradient after reduction.
- For [learned embeddings](../tierweave/modeling/gpt/components/embedding/README.md#compare-learned-embeddings),
  preserve absolute positions across sequence partitions and check both tables.

Keep reconstruction, reference evaluation and projection outside candidate
timing. A correct projected result alone provides no distributed timing or
cache-lifecycle evidence. The surrounding workload owns those measurements.

## Reading the evidence

- **Case** means a reusable `BenchmarkCase` run by `run_benchmark`, with reference checks and repeated completed wall times.
- **Script** means a maintained workload with its own declared timing boundary. It may require a separate numerical comparison.
- **Test** means regression coverage, including numerical references and failure/lifetime checks. No reusable timing result is implied.
- **Record** means a documented run on a named environment, not a promise that another backend or configuration was measured.
- **Estimate** means declared bytes, admission capacity, profiled cost lookup or simulated duration. It does not measure allocator peak or throughput.

The tables describe representative evidence and tools for reproducing comparisons.
Tests using a substitute kernel leave native GPU execution unverified.
The [CLI](../scripts/benchmark.py) lists and runs the
[example experiments](../examples/benchmarking/defaults.json). The
[workload guides](#workload-guides) describe their checks and timing boundaries.
For a custom suite, supply your own registry to the
[public framework](../tierweave/benchmarking/README.md).
Unavailable references fail, optional exclusions retain reasons, and mismatches retain timings.
The [suite tests](../tests/test_benchmark_registry.py) cover exclusions before a case
opens and verify that later points and seeds still run.
The [single-case CLI](../tests/test_benchmark_cli.py) and
[manifest CLI](../tests/test_benchmark_suite_cli.py) retain the report and
return a failing exit status when the requested device or runtime is unavailable.

## Computation and training

| Surface and entry | Controls and actual effect declarations | Correctness and alignment | Time evidence | Resource evidence | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| RMSNorm through [`norm.rms`](../tierweave/modeling/gpt/components/norm/rms.py) | Registry operation, mode, shape, dtype, epsilon. Numerical equivalence requires the same operation/weights. | [Test](../tests/test_rms_norm_benchmark.py). Output, input and scale gradients. Gradient-only mismatch and exclusion checks. | **Case** measuring completed local forward or forward/backward. CPU [Record](validation.md#framework-benchmarking-2026-12-13). | Logical tensor payloads recorded. Allocator peak unmeasured. | Native Liger/CUDA timings and memory across supported shapes/dtypes. |
| Attention training through [`attention.causal.training`](../tierweave/modeling/gpt/components/attention/softmax.py) | Registry operation. Heads, bias, dtype. Fixed causal full sequences, zero dropout, canonical QKV/projection layout. | [Test](../tests/test_attention_benchmark.py). Same inputs, weights and cotangents. Output and every gradient. | **Case** measuring eager versus admitted implementations. CPU [Record](validation.md#local-attention-training-benchmark). | Logical tensor payloads recorded. Allocator peak unmeasured. | Packed workloads and native GPU measurements. |
| [Learned embedding](../tierweave/modeling/gpt/components/embedding/learned.py) and [LM head](../tierweave/modeling/gpt/components/head/linear.py) | Vocabulary size, mode, shape and dtype. Embeddings also select index dtype. | [Embedding](../tests/test_embedding_benchmark.py) and [head](../tests/test_lm_head_benchmark.py) tests cover repeated indices, table gradients and full-width logits. | Two [local cases](#compare-embedding-dense-ffn-and-lm-head) against functional PyTorch. | Operand and result bytes. | Tied weight updates, prepared projections and allocator peaks. |
| [Dense FFN](../tierweave/modeling/gpt/components/ffn/dense.py) | Fixed activation, gating, width and bias within each comparison. | [Test](../tests/test_dense_ffn_benchmark.py) checks every enabled projection and rejects incorrect gate gradients. | Separate GELU and SwiGLU cases. | Operand and result bytes. | Native Liger and accelerator measurements. |
| [Local MoE](../tierweave/modeling/gpt/components/ffn/moe.py) | Fixed expert count, top-k, activation, bias and routing rule. | [Test](../tests/test_moe_benchmark.py) checks outputs, input, router and all expert gradients including unused experts. | [GELU and SwiGLU cases](#compare-local-moe-and-gated-deltanet) include routing and standalone packing. | Logical tensor bytes. | Native GPU measurements and allocator peaks. |
| [Gated DeltaNet](../tierweave/modeling/gpt/components/attention/gated_delta.py) | Full sequence, fixed head geometry and zero initial state. | [Test](../tests/test_gated_delta_benchmark.py) checks outputs and gradients against an independent recurrence. | [Local training or prefill](#compare-local-moe-and-gated-deltanet). | Logical tensor bytes. | Native FLA, cached state and allocator peaks. |
| [Parallel Attention, dense FFN and MoE](#checking-parallel-and-cached-components) | Global shapes, sharding, routing and caller-owned groups. | [Tests](../tests/test_parallel_component_comparisons.py) check local output and gradient projections against global equations. | **Cases** include communication and replica gradient sums. | Logical shard shapes. | Native GPU backends, distributed peak memory and scaling. |
| [FP8 and NVFP4 components](#compare-low-precision-components) | Same logical weights for floating and prequantized candidates. | [CPU tests](../tests/test_low_precision_comparisons.py) exercise reference equations and backend bindings with substitutes. | **Cases** include activation quantization after weight preparation. | Physical parameter bytes. | GPU kernel accuracy, speed and workspace peaks. |
| Packed computation parameters through [`ParameterLayoutContract`](parameter_layouts.md) | Physical packing/permutation preserves declared logical coordinates, not arbitrary shape equivalence. | [Test](../tests/test_component_parameter_layout.py). Output/gradient layouts. [distributed Test](../tests/test_parameter_layout_distributed.py). | No isolated packing-versus-direct Case. | Planned arenas/views are Estimates. | Completed packing, compute and transfer costs with logical gradient alignment. |
| [Transformer block](../examples/benchmarking/workloads/transformer_block.py) | Change the local causal attention implementation while holding normalization and FFN fixed. | [Block test](../tests/test_transformer_block_benchmark.py) checks both residuals, output and all gradients. | [Complete block case](#compare-a-transformer-block) with a [CPU record](validation.md#local-component-and-block-comparisons). | Operand and result bytes. | Cached execution and distributed blocks. |
| Block execution through [`FunctionalBlock`](../tierweave/training/adapters/functional.py) | `activation_policy`, compile options and [native recipes](native_graphs.md). | [Step tests](../tests/test_training_step_configuration.py) check backward readers, staging and updates. [Compile](../tests/test_block_compile.py) and [graph](../tests/test_training_cuda_graph.py) tests cover separate execution paths. | [Completed GPT step](#compare-completed-training-steps) varies retain/recompute. | Staging lease peaks. | Retained activations and allocator peaks, isolated replay costs and GPU measurements. |
| Model through [`build_gpt`, `GPTBuilder`](../tierweave/modeling/gpt/README.md) | Components, depth/width, head and execution boundaries. Architecture changes are not interchangeable implementations. | [Composition Test](../tests/test_gpt_composition.py), [GPT Test](../tests/test_gpt.py). The [step Case](../tierweave/training/engine/README.md#compare-completed-training-steps) checks next-token loss and gradients against an unsplit GPT. | Two-layer GPT [CPU Record](validation.md#local-gpt-scheduling-windows). Dense workloads also exist in training/decode Scripts. | Step Case records tensor and arena bytes and staging lease peaks. Total model peak remains unmeasured. | Extend matched-state comparisons to additional model compositions. |
| [nanoGPT training](#compare-attention-in-nanogpt) | Eager versus SDPA in the same two-layer model and synthetic batch. | Checks FP32 logits, mean next-token loss and all distinct parameter gradients. | [Case](../examples/benchmarking/workloads/nanogpt.py) covers a forward and backward pass. | No allocator peak measurement. | No optimizer update, distributed execution or convergence claim. |
| Optimizer math and matrix batching through [`OptimizerConfig`](optimizers.md), `optimizer_matrix_batch_bytes` | Complete units, gradient storage, initial state and update count. Muon batching can change rounding. | [Direction and state checks](../tests/test_optimizer_direction_benchmark.py), [CPU writes](../tests/test_adamw_apply_benchmark.py) and [gradient statistics](../tests/test_optimizer_statistics_benchmark.py). | [Local calculations](#compare-local-optimizer-calculations), [CPU AdamW group](#compare-a-cpu-adamw-update) and [completed steps](../examples/benchmarking/experiments/training_optimizer.py). | Group shape and declared batch budget. | Device update evidence and allocator peaks. |
| Distributed optimizer through [`OptimizerUnitLayout`, task plans](optimizers.md#tp-task-execution) | TP microgroup bytes, matrix batch bytes, ownership. Per-head versus whole-matrix Muon changes the algorithm. | [Task Test](../tests/test_optimizer_task_graph.py), [distributed Test](../tests/test_optimizer_runtime_distributed.py). Align complete logical units. | [TP Script](../examples/benchmarking/experiments/tp_optimizer.py). Maximum completed step time across ranks. Optional final tensors. | Planned group/host-slot bytes. Actual network traffic and device peak unmeasured. | Real multi-GPU scaling. Compare group/batch changes at fixed mathematical units. |
| Optimizer compilation/artifacts through [`optimizer_compile_options`](optimizers.md#optional-optimizer-computation-compilation) | Compiler choices, dynamic scalars and replica artifact agreement. No change to acceptance/publication ownership. | [Math Test](../tests/test_optimizer_compiled_math.py), [artifact Test](../tests/test_optimizer_artifact_preparation.py). | Optimizer Scripts record warmed compiler graph counts. Setup/artifact costs are separate. | Candidate workspace declarations. Native compiler pools unmeasured. | Native artifact distribution cost and repeated-state numerical/peak-memory comparisons. |
| Training precision through [`apply_block_config`, `PrecisionPolicy`](precision.md) | [Declared effects](public_interfaces.md#per-block-precision-controls) for weight, gradient and Muon dtypes. | [Policy Test](../tests/test_block_precision_config.py), [precision Test](../tests/test_optimizer_precision.py) and [gradient Test](../tests/test_gradient_accumulation_benchmark.py). Independent checks of each storage recipe and FP32 drift. | [Gradient Case](../examples/benchmarking/workloads/gradient_accumulation.py) isolates accumulation. The step below includes an AdamW update. | Observed persistent gradient payload. Allocator peak unmeasured. | Weight and Muon precision in full updates, distributed reductions and convergence. |
| Local AdamW step through [`training_step_case`](../tierweave/training/engine/README.md#compare-completed-training-steps) | Compare two configurations on Linear or two-layer GPT with planned buckets. Placement applies uniformly. Both models support BF16 device gradients. | [Tests](../tests/test_training_step_benchmark.py) check eager derivatives, rounding, moments, masters, versioned publication and completed task counts. [GPT tests](../tests/test_training_step_configuration.py) inject shared faults. | **Case** times the second step after a fixed first update. [Linear Record](validation.md#completed-training-step-comparisons) and [GPT Record](validation.md#local-gpt-scheduling-windows). | Tensor payloads, arena bytes and peak staging leases. | Per-layer mixed placement, physical transfer costs and whole-process peaks. |
| Step scheduling through [`TrainingEngine.train_step`](integrated_training.md) | Prefetch/optimizer/gradient windows, clipping and finite rejection have [EffectSpec](../tierweave/training/policy/options.py) declarations. | [Step behavior Test](../tests/test_step_behavior_engine.py), [cache Test](../tests/test_training_plan_cache.py), [cleanup Test](../tests/test_training_cleanup.py), [optimizer controls](../tests/test_nanogpt_training.py), [value lifetime](../tests/test_executor.py), [window Test](../tests/test_training_step_configuration.py). | Local step Case compares all three windows and checks plan reuse. Scripts cover selected optimizer and dispatch workloads. | [Recipe counts](validation.md#step-controls-task-lifetimes-and-serving). Nonempty slot capacities and dependency changes are distinct from measured lease peaks and completed durations. | Nonfinite/no-update behavior, clipping and phase comparisons. No portable speed threshold. |
| CPU offload and hierarchy through [`OffloadPolicy`, `ResourceTopology`](cpu_offload.md) | Weight/master/gradient/state placement and reduction device. Mathematical equivalence has same-dtype/formula/lifecycle conditions. | [Effects Test](../tests/test_offload_configuration.py), [hybrid Test](../tests/test_hybrid_updates.py), [hierarchy Test](../tests/test_cpu_hierarchy.py). | Local step Case and optimizer Scripts cover selected placement paths. | Arena/slot Estimates and local staging lease peaks. Actual shared-memory residency and DMA bandwidth need measurement. | Matched placement combinations with completed transfers, CPU/device peaks and rounding evidence. SSD remains unimplemented. |
| DP/TP/CP/SP/EP/PP/VPP through [training layouts](module_parallelism.md), [pipeline](pipeline.md) | Explicit groups, replica normalization, optimizer units and schedule boundaries. Supported combinations are owner-defined. | [Training Test](../tests/test_nanogpt_training_parallel.py), [TP/EP Test](../tests/test_tp_ep_training.py), [VPP Test](../tests/test_vpp_engine.py). Reconstruct logical gradients/weights. | [Parallel training Case](../examples/benchmarking/README.md#compare-training-configurations) for DP, TP, CP, SP, EP and optimizer sharding. PP and VPP retain separate tests. | Planner capacity/liveness Estimates, not physical peaks. | Strong/weak scaling with fixed global work. Real NCCL overlap and partition/RNG alignment. |
| [Training plan scale](#measure-training-plan-scale) | Logical DP, block sizes, PP and expert groups, preview budgets. | [Structural controls](../tests/test_training_scale.py) for owners, peers, validation and skipped cases. | [Single-process CPU record](validation.md#stage-0-training-baseline) for cold previews, layouts and manifest validation. | Serialized plans, process RSS and field bytes. Shard cuts and exposed waits are estimates. | Distributed certification, warm hit cost and hardware scaling. |
| [Named optimizer policy](optimizers.md#select-optimizers-by-logical-name) | Logical paths, tied aliases, units and per-group rate schedules. | [Resolver](../tests/test_optimizer_policy.py), [dense updates](../tests/test_nanogpt_training.py), [parallel updates](../tests/test_nanogpt_training_parallel.py) and [resume](../tests/test_nanogpt_checkpoint.py). | [CPU correctness record](validation.md#stage-1-optimizer-selection). | Tests check state and plan reuse. | Setup overhead and memory at large model and rank counts. |
| [Field maps](bucket_layout.md#inspect-field-coordinates) and [shard collectives](communication_operations.md#equal-size-shard-collectives) | Existing layout, explicit group bindings and equal leading-axis splits. | [Coordinates](../tests/test_training_field_map.py) and [two-rank Gloo](../tests/test_shard_collectives_gloo.py). | [CPU correctness record](validation.md#stage-2-field-maps-and-shard-collectives). | Gloo RS reserves an input-sized clone. | Measure completion, peak memory and overlap on GPUs and larger groups. |
| [Whole-owner transfer](training_sharding.md#whole-owner-transfer) | Internal single-stage FP32 AdamW with one equal-size bucket per rank. | [Plan](../tests/test_whole_owner_transfer.py) and [Gloo updates](../tests/test_whole_owner_transfer_gloo.py). | [CPU comparison](validation.md#stage-3a-whole-owner-transfer) against per-bucket communication and a global AdamW reference. | Count RS packing and clone, then AG receive storage through final copies. | Compare completed steps, peak memory and time waiting for the last producer across group sizes. |
| [Sharded weight windows](training_sharding.md#unequal-blocks-and-scheduling-costs) | Reuse cuts and compare serial gathers to one-use-ahead prefetch with declared durations. | [Window estimates](../tests/test_sharded_windows.py) and [Gloo admission](../tests/test_fsdp_gloo.py). | [CPU and metadata record](validation.md#stage-6-unequal-blocks). | Separate valid shards, padded full views and transfer inputs. | Measure completed gathers, contention and peak device allocation before enabling overlap. |
| [Sliced AdamW](training_sharding.md#sliced-adamw) | Valid per-key intervals including empty owners. | [Field comparison](../tests/test_parallel_training_observer.py) checks coverage separately from observed tensors. | [CPU/Gloo results](validation.md#stage-3b-sliced-adamw) and allocation-free embedding preview. | Report full gradients, slices, wire padding and transient buffers separately. | Measure completed training steps and device peaks. |

## Inference and online workflows

| Surface and entry | Controls and actual effect declarations | Correctness and alignment | Time evidence | Resource evidence | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| [Local attention inference](#compare-attention-inference) | Query length, history length, page size, mode, dtype and head geometry. | [Test](../tests/test_attention_inference_benchmark.py) checks query outputs and logical K/V against full-history eager. | **Case** includes both projections and any KV writes. | KV storage and prepared backend bytes. | Native GPU timings and allocator peaks. |
| [Prefill, decode and KV paging](../examples/benchmarking/workloads/inference_stages.py) | Fixed FP32 model and token order. Vary chunking, cached attention or page size separately. | [Stage tests](../tests/test_inference_stages_benchmark.py) check all measured logits against uncached eager, committed lengths, pages and cleanup. | [Three cases](#measure-prefill-decode-and-kv-paging) time through CPU logits. [Trace helper](../examples/benchmarking/workloads/inference.py) also exposes per-step times. | Observed live pages and allocated KV pool bytes. | Native GPU timing, allocator peaks and distributed replicas. |
| Full/token scoring through [`score_full`, `ScoreSelection`](../tierweave/inference/README.md#scoring-token-positions) | Positions, temperature, token IDs/top-k. Full-vocabulary normalization. `num_pages=0` removes persistent KV. | [Engine Test](../tests/test_inference_engine.py). Selected outputs versus full logits, zero-page and live-cache isolation. | [Scoring Case](../examples/benchmarking/workloads/online.py) compares host selection and selection within the engine, including download. | Zero KV allocation is structural. Forward/selected-output workspace peak unmeasured. | GPU transfer and workspace measurements at matched positions. |
| Prefix sharing through [`prefix_reuse_case`](../examples/benchmarking/workloads/inference.py) | Branch count, prompt/decode lengths and page size. Explicit fork within one weight version. | [Prefix reuse](../tests/test_prefix_reuse_benchmark.py) and [FlashInfer CPU doubles](../tests/test_inference_flashinfer_graph.py) check logits, shared pages, partial-page copies and cleanup. | **Case** measuring independent prefill versus fork. CPU [Record](validation.md#explicit-prefix-reuse-benchmark). | Observed live-page counts, fixed KV-pool bytes and [logical reference budgets](../tests/test_inference_memory_declarations.py). | Native GPU timings/allocator peaks. Serving cache-hit search and KV offload are unimplemented. |
| Native decode graphs through [`gpt_adapter(..., decode_graph_batch_sizes=...)`](native_graphs.md) | Explicit admitted native recipe, batch/history capacity and replay policy. Actual replay must be observed. | [Benchmark Test](../tests/test_decode_graph_benchmark.py), [native graph Tests](../tests/test_inference_flashinfer_graph.py). CPU doubles are not native evidence. | [Decode Script](../examples/benchmarking/experiments/decode_graph.py). Eager/graph decode plus serving. Unavailable CUDA/FlashInfer is `not_run`. | Script records CUDA allocated peak. Known graph payloads differ from unknown native pools. | Real supported GPU accuracy/speedup and capacity sweeps. Setup/capture excluded from steady timings. |
| Serving, sessions, DP routing through [`InferenceServing`, `InferenceRouter`](../tierweave/inference/serving/README.md) | Batching, token budget, retained history and replica ownership. No implicit session migration. | [Sampling](../tests/test_inference_serving.py), [sessions](../tests/test_inference_sessions.py), [routing](../tests/test_inference_routing.py), [connection](../tests/test_inference_serving_connection.py) and [transport](../tests/test_inference_serving_transport.py) Tests. | [Mixed serving Case](../examples/benchmarking/README.md#score-full-contexts-and-replay-mixed-serving-requests) measures burst TTFT, inter-token latency and throughput with serial and batched admission. | Queue/page limits are capacities. Retained-session and transport peaks unmeasured. | Fixed-arrival throughput/tail latency, cancellation and tool-wait occupancy across replicas. |
| GRPO [recipe](../examples/grpo/README.md) | Sync/semi-async/async, epochs and staleness alter admitted policy versions. Trajectories keep immutable weights. | [Objective](../tests/test_nanogpt_grpo_objective.py), [async](../tests/test_nanogpt_grpo_async.py), [semi-async](../tests/test_nanogpt_grpo_phased.py) Tests. [rollout](../tests/test_nanogpt_grpo_rollout.py) checks behavior probabilities. | CPU/Gloo [Records](validation.md#grpo-scheduling-modes-2026-12-13). No repeated schedule-throughput Case. | One in-flight task per replica and KV admission bounds. Utilization/peak unmeasured. | Fixed workload/RNG and reported version lag/discards. Scheduling modes are not promised identical trajectories or learning outcomes. |
| OPD [recipe](../examples/opd/README.md) | Synchronous current-student sampling, frozen teacher, temperature and separate role layouts. One update per batch. | [Dense-reference Test](../tests/test_nanogpt_opd.py), [parallel Test](../tests/test_nanogpt_opd_parallel.py). Action scores, loss and every updated student weight. | CPU/Gloo [Records](validation.md#token-scoring-and-on-policy-distillation). No end-to-end timing Case. | Teacher has zero persistent KV. Student pages bounded. Role/workspace peaks unmeasured. | Separate sample/score/update/handoff timings on GPU. Different tokenizer semantics or asynchronous OPD are not implemented comparisons. |

## Transport, persistence and measurement

| Surface and entry | Controls and actual effect declarations | Correctness and alignment | Time evidence | Resource evidence | Remaining gap |
| --- | --- | --- | --- | --- | --- |
| Communication implementations through [`bind_communication`](communication_operations.md) | Operation identity, reduction, rank order, dtype, splits and completion are correlated registry conditions. | [Group and subgroup results](../tests/test_communication_benchmark.py), [exchange adjoints](../tests/test_communication_exchange_comparisons.py), [expanded routing](../tests/test_communication_routing_comparisons.py). | [Completed group comparisons](#compare-communication-primitives) measure per-sample maxima across ranks. | Payload declarations. Wire traffic and library peaks unmeasured. | Native NCCL and DeepEP measurements, real multi-host bandwidth and overlap. |
| Queues/coalescing/fused work through [concurrency](communication_concurrency.md), [coalescing](collective_coalescing.md) | Queue capacities/batch limits change scheduling. Semantic/fused completion contracts must remain fixed. | [Queue Test](../tests/test_communication_queue_runtime.py), [NCCL Test](../tests/test_nccl_coalescing.py), [fused Test](../tests/test_fused_runtime.py). | [Ordered batch](../tierweave/communication/collectives/coalesced.py) compares aggregate completion to separate calls. [Schedule Case](../examples/benchmarking/README.md#compare-communication-and-compute-schedules) varies projection dependencies and queue concurrency. | Admission capacities and payload bytes. | Real NCCL completion and queue overlap under contention, simultaneous native memory and network traffic. |
| Resharding/loading through [`plan_reshard`](../tierweave/resharding/README.md), `load_weights` | Logical IDs/coordinates and explicit dtype conversions. Planner itself only maps rectangular copies. | [Planner Test](../tests/test_resharding.py), [checkpoint IO Test](../tests/test_checkpoint_reshard_io.py), [inference weights Test](../tests/test_inference_weights.py). | Tests/CPU Records. No planner-plus-transfer benchmark Case. | Copy geometry and target allocations are Estimates. | Report metadata planning separately from completed IO/copies, with exact coordinate reconstruction and staging peaks. |
| Weight publication/handoff through [`weight_handoff.bind`](../tierweave/orchestration/README.md) | Source/target layouts, committed version and staging budget. Blocking publish creates independent target stores. | [Distributed Test](../tests/test_weight_handoff_distributed.py). Different shard axes, retry, old-generation inference. [device publication Test](../tests/test_device_publication.py). | [Handoff Case](../examples/benchmarking/README.md#publish-weights-across-roles) compares full and bounded staging through publication on all recipients. | Allocated wire scratch reported. Destination/mirror/library bytes are separate. | Completed bandwidth/latency and peak overlap at fixed version/layout. No in-trajectory hot weight switching. |
| Checkpoint save/restore through [`CheckpointManager`](checkpointing.md) | Sync/async persistence, snapshot budget and explicit restore layout. Live state must be drained before snapshot. | [Async Test](../tests/test_checkpoint_async.py), [reshard Test](../tests/test_checkpoint_reshard_distributed.py). Named states/RNG/version and resumed updates. | Handles expose staging/backpressure/wait intervals. No standard persistence comparison Case. | Estimated/actual staged tensor bytes. Filesystem cache and process peak unmeasured. | Same durable storage and state, end-to-end save/restore throughput plus recovery correctness. |
| [Executor admission](../tierweave/runtime/README.md#resource-admission) | Resource amounts, priority, critical paths, in-flight limits and backend gates. | [Ready queue Test](../tests/test_executor_ready_queue.py) covers mixed claims, changing bottlenecks, progress, order and completion failure. | [Mixed contention](validation.md#mixed-resource-contention) compares CPU scheduler and tensor work. [Earlier CPU record](validation.md#executor-resource-contention) includes completed training and cached inference. | Heap operations, traced Python allocations, staging leases and KV pages. | Many simultaneously affordable amounts, large-model throughput and CUDA/NCCL overlap. |
| Runtime/cost planning through [`ProfileDatabase`, `simulate`](../tierweave/benchmarking/README.md#measured-costs-and-simulation) | Exact signature/source matching. Estimates depend on supplied costs and resource model. | [Profiling Test](../tests/test_runtime_profiling.py), [database Test](../tests/test_profiling.py), [simulation Test](../tests/test_executor.py). | Measured host spans/CUDA transfer-lane intervals. Simulated makespan is an **Estimate**. | Named observed peaks remain distinct from declarations. Missing peaks stay unknown. | Calibrate prediction against completed real workloads. Host waits are not pure device service cost. |

## Priorities from the gaps

1. Run admitted GPU comparisons on their actual backends. Collect device
   traces and physical memory peaks for placement, cache and concurrency decisions.
2. Measure scaling and contention on the intended topology with fixed global
   work. Include multi-host handoff, serving replica routing and pipeline schedules.
3. Measure GRPO and OPD stages separately when making scheduling decisions.
   Report trajectory versions and staleness alongside throughput.
4. Add resharding and checkpoint I/O costs before using estimates to predict
   deployment transitions.

## Benchmark Native development plan

Today the runner checks [execution settings and completed samples](#execution-modes),
opens fresh fixtures for [timing rounds](#timing-profiles) and can
[compare saved reports](#compare-saved-reports). A fresh fixture can still
share a process, allocator and compiled artifacts with an earlier trial.
The following steps propose an independent evaluation workflow for changes
by contributors or agents. They add no requirements to ordinary execution.

### Build and verify the evaluation workflow

1. **Freeze the comparison.** Before tuning, have the evaluator record the
   numerical reference, speed baseline, workload, precision, resource limits,
   checks, tolerances and acceptance criteria. Keep the evaluator, baseline
   and raw baseline report read-only for candidates. For a claim about
   generalization, split inputs by source identity before deriving samples.
   Keep all windows from a session or document on one side. Keep the holdout
   inaccessible to the search. Test that overlapping source IDs, relabeled
   duplicate inputs and changed baseline artifacts fail validation. A fixed
   microbenchmark can support a claim limited to its declared cases.
2. **Explore on warm workers.** Use the [change impact analysis](development/change_impact.md)
   to select local checks and affected callers. Reuse prepared state only
   where reset and completion are verified. Record each trial's parent,
   change, workload and outcome, including regressions and failed attempts.
   Warm results guide the next experiment. Freeze a finalist before independent
   evaluation. Further tuning after holdout disclosure requires a fresh holdout.
3. **Rebuild in independent processes.** Pin source contents including local
   edits, dependency locks, build artifacts, effective settings, resolved
   backends, topology, hardware, input and checkpoint hashes, and RNG state.
   Give the evaluator a read-only candidate archive. Start the frozen baseline
   and candidate separately on equivalent resources. Verify their identities,
   restore the declared starting state and check the first call before warmup.
   Measure startup separately from completed steady work. A candidate that
   relies on a populated cache or silently falls back must fail the relevant
   execution check even when its outputs agree.
4. **Keep an evaluation history.** Link each decision to the frozen comparison,
   candidate and parent identities, evaluator revision, cold runs, raw samples,
   resource scopes and rejection reasons. Replay the decision from those
   records. Missing required evidence, changed inputs or an unavailable target
   leave the claim unverified. Preserve the previous accepted baseline until
   the candidate passes the declared checks on the evaluation workload.

### Check the claim at the affected boundary

Start with the smallest affected operation and repeat the check at the
boundary named in the performance claim. Extend the existing cases below
with the proposed independent checks.

| Scope and starting point | Acceptance example |
| --- | --- |
| [Operator](#compare-attention-training-implementations) | Compare attention outputs and named gradients against a logical reference. Verify that ignoring the causal mask fails the check. Confirm the requested kernel ran on held-out shapes and measure its caller at the same precision. |
| [Collective](#compare-communication-primitives) | Reconstruct each participant's expected output from rank-distinct inputs. Test an incorrect split or rank order. Time the slowest completed participant and recheck the dependent computation under contention. |
| [Completed training step](#compare-completed-training-steps) | Restore weights, moments, counters and batches. Check reduced gradients, clipping, publication and the next update after checkpoint restore. Time through completion on the slowest rank and account for staging peaks. |
| [Inference](#compare-explicit-prefix-reuse) | Replay fixed arrivals and token IDs. Check cached decode against full-prefix replay, inspect actual cache hits and graph replays, and report throughput with tail latency under the same memory budget. |
| [Online rollout](../examples/grpo/README.md#scheduling) | Fix prompts, sampling policy and RNG streams. Check complete groups, behavior log-probabilities and one weight version per trajectory. Report accepted groups per second through the trainer update alongside lag and discards. Different schedules can produce different trajectories. |

### Test the evaluator

- Run a candidate that reads a buffer populated only by an earlier trial.
  Verify that the first call in a fresh process exposes the missing
  initialization, even if repeated warm calls agree with the reference.
- Give tuning and evaluation two different windows from the same session.
  Change their sample IDs and shuffle the order. The evaluator must detect
  the shared source and reject the split before scoring. Save the split
  manifest with the decision so the check can be repeated.

## Maintenance

Update a row when its owner adds a case, changes a comparison boundary or records new backend evidence.
Keep results and hardware/version details in [validation](validation.md).
Use [EffectSpec](../tierweave/configuration/models.py) and owner registries for parameter impact/applicability.
Missing domains remain `unknown`. Example `TrainConfig`/`ParallelConfig` do not yet provide a unified effect catalogue.
Mathematical equivalence, tolerance-based tensor agreement, bitwise identity and training quality are different claims.

## Workload guides

The [runner](../tierweave/benchmarking/README.md#compare-registered-modules)
discovers the [GPT component comparisons](../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison),
four [optimizer comparisons](#compare-local-optimizer-calculations) and fourteen
[communication comparisons](#compare-communication-primitives).
Use `python scripts/benchmark.py list --builtin` to show each reference and
its candidates. Run the single-process defaults with
`python scripts/benchmark.py run --builtin --format text`. Both commands
work without a manifest file. From Python, pass the registry and a workload
ID to `get_benchmark`, for example `get_benchmark(gpt, "ffn.moe.swiglu")`.
See the [prepared component and example results](validation.md#prepared-components-and-composed-benchmark-workloads)
and earlier [migration checks](validation.md#built-in-gpt-comparisons) for CPU
results and BF16 differences. The [example catalog](../examples/benchmarking/catalog.py)
combines the same declarations with composed workloads for the [CLI](../scripts/benchmark.py).

### Compare communication primitives

List all group comparisons without loading PyTorch. Run the CPU/Gloo
defaults on two ranks or select a single experiment by name.

```sh
python scripts/benchmark.py list --builtin --distributed
torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run --builtin --distributed --format text
torchrun --standalone --nproc-per-node=3 scripts/benchmark.py run --builtin --distributed \
  --name differentiable_all_to_all \
  --override '{"parameters":{"rows":1,"split_mode":"variable","performance_baseline":"functional"}}'
```

The CLI requires `--distributed` for group measurements. An unnamed
distributed built-in run selects communication primitives with an implementation for the device
backend that need no external buffer. Use `--device cuda` for NCCL with
one GPU per local rank. The CLI sets the local CUDA device from `LOCAL_RANK`
and runs the [NCCL setup hook](communication_concurrency.md#initialization-and-automatic-fallback)
before creating an NCCL world. New groups have a 120-second timeout.
The CLI destroys only a world it created.
Only global rank zero prints the report. A named run retains ineligible
candidates and their reasons. A passing timed reference alone cannot make
an excluded candidate pass. Custom manifests use `communication.<operation>`
with the declared parameters and `functional` baseline.

When accuracy is requested, each rank first checks its untimed logical
reference on CPU. In performance-only runs the framework checks floating
outputs for finiteness on their device and reads the flags together. Full
CPU copies are reserved for numerical snapshots and owner resource callbacks.
The timed
`functional` path uses actual communication. The runner records the maximum
completed time across ranks for each sample, including every required Work
wait, backward communication and device completion. Configure a timed
`performance_baseline` independently. To supply a subgroup or a borrowed
DeepEP buffer, use the [Python API](../tierweave/benchmarking/README.md#compare-process-groups).
See [payload and transport settings](../tierweave/communication/README.md#payload-and-transport-settings)
and [CPU validation](validation.md#built-in-communication-comparisons).

### Compare attention in nanoGPT

The [nanoGPT comparison](../examples/benchmarking/workloads/nanogpt.py) uses
the [smoke model configuration](../examples/model/nanogpt/configs/smoke.json),
[synthetic training batches](../examples/training/data.py) and the
[training loss](../examples/training/session.py). Both attention backends
start from the same weights and use the same input and target tokens.
Change the batch size for this run while keeping the shared model dimensions.

```sh
python scripts/benchmark.py run --name nanogpt_training --override '{"parameters":{"batch_size":2}}' --format text
```

The measurement covers a forward pass, mean next-token cross entropy and
backward. Compare logits, loss and every unique parameter gradient. The
token embedding and output head share one gradient. For optimizer state,
weight publication or scheduling controls, use the completed-step case below.

### Measure training plan scale

Run one [training-scale experiment](../examples/benchmarking/experiments/training_scale.py)
per fresh process. The command writes one JSON object and needs only the
standard library. All ranks are logical. No training step or network exchange runs.

```sh
python -B -S scripts/benchmark.py training-scale --dp 8 --blocks 32
python -B -S scripts/benchmark.py training-scale --case uneven --dp 64 --blocks 3 --compute-ms 1 --gather-ms 4
python -B -S scripts/benchmark.py training-scale --case pipeline --dp 8 --blocks 32
python -B -S scripts/benchmark.py training-scale --case capacity --dp 1024
python -B -S scripts/benchmark.py training-scale --case manifest --dp 1024
```

`--dp` counts dense replicas per stage (1–1,024, default 8). Model cases use
`--blocks` across all stages (1–128, default 32). Each FP32 matrix gets its
own AdamW bucket with device placement. Choose the measurement with `--case`.

| Case | What runs |
| --- | --- |
| `dense` (default) | Compile and validate a one-microbatch preview with a 1 GiB matrix per Block. |
| `uneven` | Cycle through 128, 1,024 and 256 MiB matrices. Report the first two full views and [hypothetical cuts](training_sharding.md#unequal-blocks-and-scheduling-costs). Requires at least two Blocks. |
| `pipeline` | Split Blocks across two stages. Each Block has one 64 MiB expert on each of two lanes. Requires even DP and at least two Blocks. Exercises sparse stage transfers and expert ownership. Token routing is outside this case. |
| `capacity` | Plan dense whole buckets for a single group. Compare the actual FP32 master loads with arithmetic cuts inside each matrix for every divisor of DP, including per-copy padding. |
| `manifest` | Validate one group with 100 all-reduces per rank. Rank lists share immutable calls. Omit `--blocks`. |

For `uneven`, optional `--compute-ms` and `--gather-ms` are finite nonnegative
assumptions. The wait lower bound is `max(0, gather − compute)` if gathering
the second matrix starts with the first computation. Missing inputs leave it
`null`. These values have no effect on the plan.

In full previews, `fields_by_rank` includes the planned CPU weight mirror
even with device placement. These byte counts describe model storage.
The preview process allocates only metadata. AdamW elements count work
assigned to each owner. Missing optimizer durations remain unknown.

Full previews check two positive integer budgets before constructing the mesh.
`--max-preview-ranks` defaults to 64 physical positions including PP.
`--max-rank-blocks` defaults to 2,048 for DP times total Blocks. Exceeding
either returns `status=skipped` with a reason. These bounds limit case size.
Check available memory before increasing them. Capacity and manifest cases
avoid full graph expansion and use their own timing fields.

`planning_seconds` includes model description and cold compilation through
validation and plan identity. `plan_json_bytes` measures a separate compact
UTF-8 export. `peak_process_rss_bytes` includes imports and export on macOS
and Linux and is `null` elsewhere. `baseline_pair_scan` derives the original
loop's work for one pass from each group and its actual rank-list lengths.
`manifest_index.call_list_visits` counts one indexed entry per top-level
call, with the P2P subset in `manifest_index.p2p_entries`. One atomic batch
counts as one entry. `p2p_peers` counts the distinct unordered peer pairs
visited per group. These are structural counts for the indexing and matching
pass. They exclude collective signature comparisons, split checks and
dependency validation. See the [original baseline](validation.md#stage-0-training-baseline)
and [indexed comparison](validation.md#local-validation-at-scale).

### Compare local optimizer calculations

Use `--builtin` with `adamw_direction`, `muon_direction`, `adamw_apply` or
`gradient_statistics`. For example, compare Muon implementations from
the same BF16 gradient storage and FP32 momentum, using eager execution as
the timing baseline. The second command opts into native compilation.

```sh
python scripts/benchmark.py run --builtin --name muon_direction \
  --override '{"parameters":{"dtype":"bfloat16","performance_baseline":"eager"}}' --format text
python scripts/benchmark.py run --builtin --name adamw_direction \
  --override '{"parameters":{"compile_backend":"inductor","performance_baseline":"eager"}}' --format text
```

The accuracy reference promotes the exact gradient and starting state to
FP64 by default. Its independent equation is checked before timing. Each
direction comparison includes gradient scaling, the complete phase sequence
and all candidate states. Muon preserves the last two dimensions of each
matrix, including when grouping several updates. A split calculation times
both halves on the same device. There is no transfer or global acceptance.
For `adamw_apply`, both the master and moments are written to private
buffers and reset outside timing. Use the [store-level case](#compare-a-cpu-adamw-update)
to include version and step writes.

See the [settings and backend requirements](../tierweave/training/optimizers/README.md#built-in-comparisons),
[named tensor API](../tierweave/benchmarking/README.md#compare-named-tensor-results)
and [CPU validation](validation.md#built-in-optimizer-comparisons).

### Compare a CPU AdamW update

`adamw_update` compares one local [TierWeave AdamW group](../examples/benchmarking/workloads/optimizer.py)
with `torch.optim.AdamW` using `foreach=False` and `fused=False`. Choose positive
integers for `matrices`, `rows` and `columns`. Each matrix has its own FP32
master weight, gradient and two moments. A seeded first update supplies
nonzero history. Each trial restores and checks that state before timing.

Time the synchronous second update through the master, moment and counter
writes. Setup, restoration, gradient generation, weight publication and
verification are outside timing. The independent formula uses FP64 and
rounds to FP32 after each step. Reports compare both paths with that formula
and with each other at relative tolerance 1e-6. Absolute tolerances are
1e-7 for the master, 2e-8 for the first moment and 1e-12 for the second.
Each timed update must leave finite masters and moments, even when the
caller requests a separate numerical observation with `verify_timed=False`.

### Compare completed training steps

Choose `weight_prefetch` in the [example defaults](../examples/benchmarking/defaults.json).

```sh
python scripts/benchmark.py run --name weight_prefetch
```

This compares prefetch depths 2 and 4 separately against depth 1, with
weight offload enabled throughout. To compare just depths 1 and 2, call
the [training step workload](../examples/benchmarking/workloads/training_step.py)
directly.

```python
from examples.benchmarking.workloads.training_step import training_step_case
from tierweave.benchmarking import run_benchmark

case = training_step_case(
    workload="gpt", microbatches=4, batch_size=8, width=16,
    reference={"offload.weight": True, "engine.prefetch_depth": 1},
    candidate={"offload.weight": True, "engine.prefetch_depth": 2},
)
report = run_benchmark(case, [case.variable], warmup=2, repeats=5)
```

The [configuration helper](../examples/benchmarking/workloads/_training_config.py)
accepts mappings or JSON objects for `reference` and `candidate`. It resolves
each side independently against the [registered defaults](public_interfaces.md).
Repeat shared overrides on both sides. Omit `reference` for the defaults.
Alternatively pass only `option` to enable one of the first three controls
below against its baseline. With no configuration arguments the shortcut
is `offload.weight`. Read `conditions.configuration.changes` for scalar
differences and their declared effects. `effective_changes` lists names
after resolving inherited FP32 storage. Identical effective settings,
unsupported controls and invalid joint precision/placement choices fail
before model allocation. A combined change measures its joint effect.

| Control | Workload behavior |
| --- | --- |
| `offload.weight` | Stream compute weights from CPU for forward and recompute. |
| `offload.grad` | Transfer each block's contributions and accumulate on CPU in FP32. |
| `precision.grad_storage_dtype` | Use FP32 or BF16 for device gradients. CPU accumulation requires FP32. |
| `offload.master_weight` | GPT keeps FP32 master weights on CPU by default. A device master requires resident compute weights. |
| `offload.optim_state` | GPT keeps FP32 AdamW moments on CPU by default. Select device storage independently of the master. |
| `precision.weight_dtype` | GPT uses FP32 (default) or BF16 for compute weights and backing. Cross entropy uses FP32 logits. |
| `engine.prefetch_depth` | Bound in-flight weight operations. Resident weights can still have release dependencies. |
| `engine.optimizer_window` | Bound concurrent update and publication slots. One bucket can change capacity without changing dependencies. |
| `engine.grad_transfer_window` | Bound pending gradient transfers. Changing this requires CPU gradient accumulation on at least one side. |
| `block.activation_policy` | Example option passed to every invocation. Choose `retain` or `recompute` (default). |

The default `linear` workload uses a square FP32 layer with bias. Its first
step produces gradients of 1/128 for the weights and 1/16 for the bias, exactly
representable in both storage formats. The next step measures mean squared
error on uniform inputs and targets in [-1, 1]. The `gpt` workload uses four
heads, SDPA, zero dropout and next-token cross entropy on two distinct seeded
batches of length eight. Choose a width divisible by four and a positive
`num_layers` (default 2). GPT initialization requires the default PyTorch
dtype to be `torch.float32`.

Both use one rank and default to FP32 compute weights and CPU AdamW masters
and moments. The optional [heterogeneous training manifest](../examples/benchmarking/heterogeneous.json)
compares master and moment placements, streamed weights and gradient storage.
A CPU run exercises logical placements and the update schedule on host memory.

```bash
python scripts/benchmark.py run examples/benchmarking/heterogeneous.json --format text
python scripts/benchmark.py training-step --workload gpt --candidate '{"precision.weight_dtype":"bfloat16"}'
```

The second command is a [cross-precision drift probe](validation.md#cross-precision-training-diagnostic).
It can fail the comparison even when both independent checks pass.
GPT uses a zero-gradient first step when switching precision or crossing
between CPU AdamW and the device component update path. This runs the
complete backward and weight decay while keeping the measured step's
starting FP32 state identical. Otherwise both steps use token cross entropy.
The report records `conditions.priming_loss` and counts completed per-bucket
device component updates under `metadata.component_updates`.

`activation_recomputation` holds placement and scheduling fixed while changing
the GPT invocation policy from `retain` to `recompute`. Retained backwards
reuse the forward weight readers. Recomputed blocks acquire one new reader
per invocation and microbatch. The case checks those counts in the completed
trace. With weight offload, retaining stages a single step cache while
recomputation stages weights separately for forward and backward.
The case builds invocation and layout declarations, applies
block policies, then uses [bucket planning](../tierweave/training/planning/README.md) and
`ParameterStore.from_plan`. Each sample starts with a drained restore and a
fresh engine. The first update primes the plan. The measured second
`train_step` includes trace collection, transfers, forward, backward, update
and publication through completion. Each runner warmup repeats the same pair.
After the timer stops, each sample must show a complete task trace, a finite
loss, the expected storage and scheduling choices, plan reuse and version 2
with all weight leases retired.

The untimed observation checks each implementation against an unsplit model
using [PyTorch autograd and unfused CPU AdamW](../examples/benchmarking/references/adamw.py).
This reference shares model kernels with training and checks the training
integration. Checks cover starting master weights, loss, gradients, moments
and updated master weights. The first update has its own independent check.
The reference evaluates the second update from the observed starting masters
and moments, avoiding propagation of first-step rounding through the next
forward pass. BF16 gradients must match the per-addition recipe exactly.
Each versioned export must exactly equal its FP32 master cast to the selected
compute dtype. Version and optimizer counters must reach two.
Completed task records check that streaming and CPU accumulation ran when
requested. Both paths must start the measured step with identical master weights
and moments. With `verify_timed=True`, every timed baseline and candidate must
match the untimed baseline's starting masters and both AdamW moments exactly.
This check runs after timing and supplements the independent AdamW checks.
Only the `drift.*` comparisons of final values across policies use the caller's
tolerances. Defaults are relative 1e-5 and absolute 1e-7, or relative zero
and absolute 0.001 when changing gradient or compute weight dtype. The BF16
default is a diagnostic budget for this small workload.
Changing precision, shape or seed can exceed that budget even when both
independent checks pass. Inspect the reported drift separately from the per-policy checks.

The executor records whether the two submitted steps reused their immutable
execution plan. For window-only changes, `window_effect` compares the actual
completion and launch dependencies and the nonempty slots in `staging_slots`.
It reports a mismatch and withholds speedup if neither changed. A changed
dependency or capacity alone does not demonstrate increased overlap.

`metadata.tensor_bytes` and `tensor_devices` describe the live persistent
tensors by role. `arena_bytes` counts the underlying arenas by physical
device including any padding. Their views are already included, so do not
add these totals together. `peak_bytes.host_staging` and `peak_bytes.device_staging`
are high-water marks of simultaneously leased bytes in the two staging pools
over that implementation's trials, including preparation steps. They exclude
unleased capacity and do not measure total allocator peaks. On CPU both
pools use host memory. A CPU run exercises the scheduling paths without
measuring a GPU link. This case excludes distributed reduction, handoff to
inference, and convergence.

### Compare gradient storage

Run the [gradient accumulation workload](../examples/benchmarking/workloads/gradient_accumulation.py)
on identical inputs.

```python
from examples.benchmarking.workloads.gradient_accumulation import gradient_accumulation_case
from tierweave.benchmarking import run_benchmark

case = gradient_accumulation_case(elements=4096, contributions=8, seed=2026)
report = run_benchmark(case, ["bfloat16"], warmup=2, repeats=5)
```

Each trial resets one device-resident accumulator with `begin_step(0)`.
The CPU backend also uses this local path. Timing covers ordered
`ParameterStore.accumulate` calls through completion. The case excludes
input transfer, reset, DP reduction and optimizer work. It records actual
gradient tensor bytes in `metadata.gradient_bytes`. Total peak memory stays
unknown. The [precision registry](../tierweave/training/policy/precision.py) supplies
`conditions.configuration` with the changed option, effects and warnings.

For N contributions the fixture draws independent FP32 values uniformly
between -1/N and 1/N. After each timed sample the workload checks the
accumulator's identity, dtype, device and mutation count. Each final
gradient must match an independent CPU calculation exactly in its storage
dtype, including rounding after every addition. A separate
`drift_vs_float32` check compares the results in FP32.
The default absolute tolerance of 0.01 is 1% of the fixture's unit bound
on the exact sum, with zero relative tolerance. Adjust these limits to
the desired drift budget. They never relax the storage checks or establish
training convergence.

### Compare RMSNorm implementations

Run the [RMSNorm workload](../tierweave/modeling/gpt/components/norm/rms.py)
on identical inputs.

```python
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt

norm = get_benchmark(gpt, "norm.rms")
case = norm.case(shape=(2, 16, 128), eps=1e-5, dtype="float32", device="cpu", mode="training")
report = run_benchmark(case, norm.candidates, warmup=2, repeats=5, verify_timed=True)
for result in report.results:
    print(result.candidate, result.status, result.seconds, result.checks)
```

The case discovers registrations declaring `rms_norm.v1`. Each implementation
must accept the same scale-vector schema and declare a matching local precision
contract for the selected mode and device. All candidates get copies of the same
seeded input and scale. Training also uses a shared upstream gradient and checks
the output, input gradient and scale gradient against `rms_norm`. Its reference
reduction follows the implementation's FP32 convention. Override `rtol` and
`atol` to set experiment-specific acceptance bounds.

Training samples cover one forward and the two first-order gradients.
`prefill` and `decode` measure a single module forward with gradients disabled.
Shapes are `(batch, query, hidden)`, with query length one for decode. CUDA
samples synchronize the selected device at the timing boundaries. Run on an
idle target to limit interference. CPU-only runs report CUDA-only registrations
as inapplicable. The report includes the actual precision contract, device and
dependency versions. Peak allocator usage is unmeasured in this case.

### Compare attention training implementations

The [attention workload](../tierweave/modeling/gpt/components/attention/softmax.py)
compares full-sequence forward and backward calls.

```python
import torch
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.modeling import gpt

torch.set_num_threads(1)
attention = get_benchmark(gpt, "attention.causal.training")
case = attention.case(shape=(2, 64, 128), num_heads=4, bias=True,
                      dtype="float32", device="cpu", seed=2026)
report = run_benchmark(case, attention.candidates, warmup=10, repeats=40, verify_timed=True)
for result in report.to_dict()["results"]:
    print(result["candidate"], result["status"], result["median_seconds"], result["p95_seconds"])
    for check in result["checks"]:
        print(check["name"], check["passed"], check["metrics"]["max_abs_error"])
```

Eager, SDPA and the local FlashAttention 2 and 4 wrappers register
`causal_softmax_attention.v1`. The FlashAttention wrappers require
compatible NVIDIA hardware, FP16/BF16 and supported head widths.
Their full-sequence calls are excluded from cached decode. This case admits
implementations with the direct QKV and output projection layout and a matching
local training precision contract. Each receives the same full sequence,
projection parameters and upstream gradient. The causal mask, head count, bias selection
and zero dropout are fixed. Each sample includes both projections, causal
attention and first-order gradients for the input and every enabled parameter.
Numerical checks run outside the timed region and use eager as the reference.
The report gives each tensor's maximum absolute error and count of elements
outside the chosen `rtol` and `atol`.
See the [validation record](validation.md#local-attention-training-benchmark)
for a measured CPU comparison.

### Compare low-precision components

The [five FP8 and NVFP4 comparisons](../tierweave/modeling/gpt/components/README.md#prepared-fp8-and-nvfp4-inference)
measure whole local components, including activation quantization. The
reference uses the same inputs and logical weights before packing.
For example, on a compatible device, run
`python scripts/benchmark.py run --builtin --name attention_low_precision --device cuda --format text`.
This uses SDPA with low-precision projections. The paged FlashInfer attention
kernel is covered separately below.

### Compare attention inference

The built-in `causal_attention_inference` measures one module call, including
QKV projection, causal attention, any cache writes and output projection.
The default runs uncached prefill. Use `cache=true` for paged prefill,
add `history_length` to append to a prefix and select `mode="decode"`
with `sequence_length=1` for single-token decode. All rows share the same
prefix length. The following call crosses a page boundary.

```sh
python scripts/benchmark.py run --builtin --name causal_attention_inference \
  --override '{"parameters":{"cache":true,"history_length":8,"sequence_length":1,"mode":"decode"}}' \
  --format text
```

The CLI supplies the cache factory. In Python, pass it explicitly for cached calls.

```python
from tierweave.benchmarking import get_benchmark, run_benchmark
from tierweave.inference import prepare_attention_cache
from tierweave.modeling import gpt

attention = get_benchmark(gpt, "attention.causal.inference")
case = attention.case(cache=True, history_length=7, sequence_length=4,
                      resources=prepare_attention_cache, performance_baseline="sdpa")
report = run_benchmark(case, ["eager", "sdpa"], verify_timed=True)
```

Eager and SDPA support all three calls. FlashAttention 2 and 4 require
uncached prefill. For `flashinfer`, select cached execution on compatible
NVIDIA hardware with FP16 or BF16. Each implementation builds its own
prefix. Cache allocation, prefix computation, reservation, planning and
observation occur outside the timed call. Each sample writes fresh slots
at the same absolute positions. The untimed CPU reference replays the
complete history without a cache. Checks cover the requested suffix
and, for cached calls, all logical K/V entries. Recorded storage covers
KV pages and declared backend buffers, excluding private native scratch.

### Compare embedding, dense FFN and LM head

The [embedding](../tierweave/modeling/gpt/components/embedding/learned.py),
[dense FFN](../tierweave/modeling/gpt/components/ffn/dense.py) and
[head](../tierweave/modeling/gpt/components/head/linear.py) declarations
each measure a `functional` PyTorch baseline and registered modules on the same target. The baseline includes
the functional calls and the candidate includes its module calls. Their ratio
describes this complete local boundary, including Python dispatch.

| Experiment | Measured baseline | Independent CPU check |
| --- | --- | --- |
| `embedding_training` | Index the token table and add the position rows starting at zero. | Two embedding lookups. Training differentiates both tables, including repeated token IDs. Integer inputs have no gradient. |
| `dense_ffn_gelu` | Up projection, GELU, down projection. | Explicit affine maps and the error function. |
| `dense_ffn_swiglu` | SiLU gate multiplied by the up projection, then a down projection. | Explicit affine maps and the sigmoid gating formula. |
| `lm_head_training` | Multiply by the transpose of an independent weight matrix. | Bias-free linear projection to the full vocabulary. Loss and sampling are outside this case. |

Set positive integer `batch_size`, `sequence_length` and `hidden_size`.
The embedding and head require a positive `vocab_size`. Token indices use
`int64` by default or `int32` via `index_dtype`. The FFNs take a positive
`intermediate_size` and boolean `bias`. The local cases use zero dropout.
`training` includes first-order gradients for every parameter and floating
input with the same upstream gradient. `prefill` and `decode` time only
forward execution. Decode uses one token per row without a KV cache.

The default manifest uses `float32`. Selecting `float64`, `float16` or
`bfloat16` requires a compatible device and precision contract. The local
comparison also requires the same direct parameter layout. Tensor-parallel,
prequantized and adapter-prepared implementations need separate setup and
completion boundaries. Each result records logical tensor sizes in bytes.
These counts exclude temporary allocations and allocator overhead.

### Compare local MoE and Gated DeltaNet

`moe_gelu` and `moe_swiglu` measure the same [routing rule](../tierweave/modeling/gpt/components/ffn/moe.py)
with different expert families. Set `num_experts` to a positive integer and
choose `top_k` from 1 through that count. Each token takes the top-k logits
and applies softmax only to that selection. There is no auxiliary loss or
token dropping. A single selected expert gives zero router gradient.

The measured `all_experts` baseline computes every expert and gathers the
selected outputs. Its intermediate storage scales with tokens times experts
times hidden width. The `routed` candidate uses [the local MoE factory](../tierweave/modeling/gpt/components/ffn/moe.py)
shared with [nanoGPT](../examples/model/nanogpt/README.md#architecture) to
dispatch selected rows to registered dense modules. The independent CPU formula uses a dense gate
matrix. Training checks every named gradient, including zeros for unused
experts. Registry candidates include ScatterMoE for GELU and SonicMoE for
SwiGLU. Their standalone calls include packing of the same logical expert
parameters. This comparison uses no process group or expert-parallel traffic.

`gated_delta_training` starts [Gated DeltaNet](../tierweave/modeling/gpt/components/attention/gated_delta.py)
from zero state on every call. Choose a positive `num_heads` dividing
`hidden_size`. The comparison includes Q/K normalization, decay, the gated
delta update, per-head RMS normalization and output projection. The CPU
formula updates transposed state matrices. Use `training` for all gradients
or `prefill` for full-sequence forward only. Cached recurrence is outside
this case. The optional FLA candidate requires compatible CUDA hardware,
head width and FP16 or BF16.

Both families use the local shape, bias, precision and tolerance settings
described here. Each registered implementation must satisfy the selected
operation, parameter schema, layout and precision contract. The
[CPU record](validation.md#local-routing-recurrence-training-and-inference)
lists the exercised configurations.

### Compare a Transformer block

`transformer_block_training` measures a full local GPT block from hidden
states through both residual additions and backward. It varies the registered
causal attention implementation against eager. Set `num_heads` to a positive
divisor of `hidden_size`. Both sides use the same RMSNorm layers, FFN
(`activation` is `gelu` or `swiglu`), intermediate width, projection bias
setting, zero dropout and full unpadded sequences. The independent formula
composes the normalization, causal attention and FFN calculations with both
residual paths. Embedding, language modeling head, optimizer and cache are
outside the block.

The manifest runner enables `verify_timed`. It checks the untimed baseline
and each timed baseline against the CPU formula, then compares every timed
candidate to the same untimed baseline. Formula evaluation, tensor copies
for inspection and comparisons run outside timing. Direct callers can enable
the same checks with `run_benchmark(..., verify_timed=True)`. The shared
defaults are `rtol=3e-4`, `atol=3e-5` for FP32/FP64 and `0.03` for both
in FP16/BF16. Low-precision gradients can exceed these limits even with
matching mathematical operations. A mismatch keeps timings and withholds
speedup. See the [CPU observations](validation.md#local-component-and-block-comparisons).

### Comparing inference implementations

#### Measure prefill, decode and KV paging

The [three experiments](../examples/benchmarking/workloads/inference_stages.py)
use the nanoGPT smoke model with a context limit of `prompt_length + steps`.
Each trial starts with fresh sequences and uses the same batched tokens.
Timings run through completed FP32 logits on CPU. Creating and releasing
sequences, assembling the collected logits and checking results are outside
timing. Each measured position is checked against a separate uncached eager
forward with relative and absolute tolerances of 1e-5.

| Experiment | Timed calls | Comparison |
| --- | --- | --- |
| `prefill` | All prompt appends from empty history | One SDPA call versus chunks of `chunk_size` tokens, including any shorter tail. Require `0 < chunk_size < prompt_length`. |
| `decode` | A fixed number of one-token decode calls | Eager versus registered attention with direct KV access. Each backend prefills the same prompt before timing. |
| `kv_cache` | Full SDPA prefill followed by all decode calls | Vary `reference_page_size` and `candidate_page_size` with identical tokens and batch order. Choose distinct positive sizes. |

Batch size, prompt length and page size are positive integers. Decode and
paging require positive `steps`. Each engine allocates enough whole pages for
each sequence independently. The report records initial and final lengths,
live pages and allocated KV pool bytes. Page rounding can change pool bytes
at fixed logical work. These counts exclude other allocations and workspaces.
A registered attention implementation without an explicit KV cache interface
is marked `not_applicable` before timing. Other candidates still run.

#### Run custom inference traces

Import the [inference workload helpers](../examples/benchmarking/workloads/inference.py)
from `examples.benchmarking.workloads.inference`. Prepare the
reference and candidate engines with the same weights, batch order and cache
histories. On each engine, create one sequence per prompt and pass the same
CPU int64 tensors to `run_decode_trace(engine, sequence_ids, prompts, continuation,
warmup=..., prefill_chunk_size=...)`. It appends to those sequences and returns
timings in seconds plus completed CPU logits for every continuation step.
Prefill and warmup have separate timings. The caller owns sequence release.
Use `compare_decode_logits(reference, actual, rtol=..., atol=...)` to obtain
one accuracy check per step, including warmup. Each comparable pair records
the maximum absolute error and the number of changed argmax tokens.

`run_greedy_serving(engine, prompts, steps=..., warmup=..., prefill_chunk_size=...)`
borrows a local engine for a burst of prompt rows. Start with sufficient free
KV pages and sequence IDs available for the workload. It measures time from
burst submission to each request's first token publication and records
`steps` publication intervals per request after warmup. Compare the returned
token sequences with `compare_greedy_sequences` for exact generated-token
agreement. The [eager and CUDA graph benchmark](../examples/benchmarking/experiments/decode_graph.py)
applies both workloads to identical fixtures and separately probes native replay.
Its JSON report retains the measured times when an accuracy check fails.
`accuracy_failures` identifies the zero-based repeat and step or request,
the acceptance criterion and the observed metrics. A case-wide logit maximum
or argmax count is `null` if any step lacks that measurement. A completed run
that misses either the accuracy or speedup criterion exits with status 1.

#### Compare explicit prefix reuse

The `shared_prefix` comparison uses [nanoGPT](../examples/model/nanogpt/README.md)
and the [generation example's engine](../examples/inference/generate.py).
It sets the context limit to the prompt length plus the number of decode steps.
Earlier timings for the smaller GPT fixture used different model dimensions.

Use the [comparison CLI](../scripts/benchmark.py) or
borrow an idle local engine with an empty KV pool. Supply a CPU int64 prompt
of shape `[1, P]` and a fixed CPU int64 continuation of shape `[B, D]` for
at least two branches. Allow one full `B * P` prefill and enough pages for
`B` independent sequences of length `P + D`.

```python
from examples.benchmarking.workloads.inference import prefix_reuse_case
from tierweave.benchmarking import run_benchmark

case = prefix_reuse_case(engine, prompt, continuation)
report = run_benchmark(case, ["fork"], warmup=2, repeats=5)
```

The reference prefills all copies of the prompt in one batch. The candidate
prefills one sequence, keeps it as the first branch and forks the remaining
branches. Both replay the same decode tokens. Each sample starts with sequence
creation, includes prefill and any fork, and ends after the requested steps
return completed last-position logits on CPU. Set `D=0` to stop after branch
creation. The case releases its sequences outside timing. The caller owns
the engine and must keep it exclusively available throughout the comparison.

After the timer stops, the workload checks each sample's CPU logits for
shape, dtype and finite values, then checks committed lengths and page use.
By default, a separate observation checks the last prompt logits and every
decode step within tolerance. With `verify_timed=True`, both strategies also
compare each timed result to a full-context eager forward using the engine's
weights. For nanoGPT this forward uses the engine's output vocabulary, which
can be smaller than the padded model vocabulary. The report records the
expected width in `conditions.output_vocab_size` and counts different argmax
decisions.
An additional untimed prefix-only observation checks the committed prefill
token count and physical pages before and after fork. This catches a fork
that duplicates KV even when its logits match, including short prefixes whose
tail pages become private during decode. Both the independent reference and
the candidate must match their expected page counts and committed lengths.
Failed path checks retain the timing samples and report a mismatch.
`metadata.prefill_tokens` counts committed tokens in the initial prefill.
Work hidden inside a backend is outside this measurement.
`metadata.prefill_pages` and `metadata.fork_pages` record prefix-only occupancy.
`metadata.kv_pages` counts occupied physical pages after the last commit,
before release. Both strategies reserve the same `conditions.kv_pool_bytes`.
The pool must fit the independent workload before either strategy starts.
All state and page inspections, including the extra prefix observation, run
outside the timed region. Cleanup releases only successfully created sequences
and attempts every owned branch even if one release fails.
These measurements describe explicit sharing within one group. Automatic
prefix lookup across requests and serving latency are outside this case.

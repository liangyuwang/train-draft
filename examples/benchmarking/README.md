# Benchmark components and nanoGPT

## Run the built-in comparisons

From the repository root, list or run all configured built-in comparisons.
Listing works without PyTorch. Measurement uses PyTorch on CPU by default.

```sh
python scripts/benchmark.py list --builtin
python scripts/benchmark.py run --builtin --format text
python scripts/benchmark.py run --builtin --name adamw_direction --format text
python scripts/benchmark.py run --builtin --name adamw_apply --format text
python scripts/benchmark.py run --builtin --name muon_direction --override '{"parameters":{"dtype":"bfloat16","performance_baseline":"eager"}}' --format text
python scripts/benchmark.py run --builtin --name gradient_statistics --override '{"parameters":{"mode":"merge_sum"}}' --format text
python scripts/benchmark.py run --builtin --name moe_swiglu --override '{"parameters":{"num_experts":8,"top_k":2}}' --format text
python scripts/benchmark.py run --builtin --name rms_norm_training --override '{"parameters":{"mode":"decode","sequence_length":1}}' --format text
python scripts/benchmark.py run --builtin --name causal_attention_training --override '{"parameters":{"dtype":"bfloat16","reference_dtype":"float32","performance_baseline":"sdpa"}}' --format text
```

With no file, `list --builtin` discovers four [optimizer comparisons](../../tierweave/training/optimizers/README.md#built-in-comparisons),
the [GPT component comparisons](../../tierweave/modeling/gpt/components/README.md#declare-a-built-in-comparison)
and fourteen [communication comparisons](../../tierweave/communication/README.md#built-in-comparisons).
The single-process defaults select local GPT and optimizer comparisons for
the requested device. Select a [parallel component](../../docs/benchmarking.md#checking-parallel-and-cached-components)
explicitly with `--distributed --builtin --name parallel_attention` under torchrun.
Launch the [communication cases](../../docs/benchmarking.md#compare-communication-primitives)
on two CPU ranks with `torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run --builtin --distributed --format text`.
The optimizer calculations cover directions, candidate states, private CPU
AdamW writes and local gradient statistics. The separate `adamw_update`
example includes store versions and step counters.
The GPT operations cover learned embeddings, causal
attention, Gated DeltaNet, GELU and SwiGLU in dense and routed FFNs,
RMSNorm and the vocabulary head. Adding a declared operation and a candidate
requires no catalog or JSON changes. With a file, `--builtin` validates the
entire manifest before selecting its built-in entries. The baseline must match
the declaration. The mixed [default suite](defaults.json) retains its editable
sample settings for the GPT comparisons and the store-level AdamW example.
The [Transformer block](workloads/transformer_block.py) composes several
operations here and runs with `--name transformer_block_training`.

The last command checks each BF16 implementation against an untimed FP32
eager result, then compares passing BF16 timings against SDPA. Eager itself
also participates in the BF16 timing group. See the
[comparison rules](../../docs/benchmarking.md#numerical-references-and-performance-baselines)
for default precision, ranking and parallel references. This is an accuracy
check and can exit with a mismatch, as in the
[BF16 CPU record](../../docs/validation.md#logical-references-and-mixed-precision).

## Run nanoGPT experiments

Start with the same [nanoGPT model](../model/nanogpt/README.md) used by
[training](../training/README.md) and [generation](../inference/README.md).
Use Python 3.10+ from the repository root. Listing works without PyTorch.
Running the bundled workloads requires PyTorch.

```sh
python scripts/benchmark.py list
python scripts/benchmark.py run --name nanogpt_training --format text
python scripts/benchmark.py run --name shared_prefix --format text
```

| Experiment | Measured work | What stays fixed |
| --- | --- | --- |
| `nanogpt_training` | Compare eager and SDPA attention through one forward pass, mean next-token cross entropy and backward | [Smoke configuration](../model/nanogpt/configs/smoke.json), initial state, tied token and output weights, [synthetic microbatch](../training/data.py) and [loss](../training/session.py) |
| `prefill` | Append the full prompt at once or in chunks, including the final short chunk | SDPA, empty sequences, prompt tokens and page size |
| `decode` | Compare eager and registered cached attention backends over fixed one-token appends | Prompt history restored before each sample, continuation tokens and page size |
| `kv_cache` | Compare two KV page sizes through prefill and decode | SDPA and identical logical work. Each pool has the minimum whole pages required. |
| `shared_prefix` | Compare a batch of independent prefills with one prefill plus explicit KV forks, followed by fixed decode steps | Same model family, [generation engine](../inference/generate.py), prompt, continuations and page budget. The context length equals prompt length plus decode steps. |

The [nanoGPT workload](workloads/nanogpt.py) uses random initialization and
synthetic tokens. No checkpoint or tokenizer is required. It checks logits,
loss and every unique parameter gradient for training. The [inference stages](workloads/inference_stages.py)
and [prefix workload](workloads/inference.py) check full-context eager logits and physical KV page counts. These
measurements exclude the optimizer update and the HTTP serving layer.

## Edit one experiment

[defaults.json](defaults.json) contains 22 experiments. Omit `--name`
to run all 23 comparisons on CPU. Use `--override` to change fields of one experiment
without editing the file. An override replaces a sweep's value list in full.

```sh
python scripts/benchmark.py run --name nanogpt_training --override '{"parameters":{"batch_size":2}}' --format text
python scripts/benchmark.py run --name weight_prefetch --override '{"variable":{"engine.prefetch_depth":[1,3]}}' --format text
python scripts/benchmark.py run --name shared_prefix --override '{"parameters":{"prompt_length":31}}' --format text
python scripts/benchmark.py run --name dense_ffn_swiglu --override '{"parameters":{"intermediate_size":192,"bias":false}}' --format text
python scripts/benchmark.py run --name lm_head_training --override '{"parameters":{"mode":"decode","sequence_length":1,"vocab_size":257}}' --format text
python scripts/benchmark.py run --name transformer_block_training --override '{"parameters":{"activation":"swiglu"}}' --format text
python scripts/benchmark.py run --name moe_swiglu --override '{"parameters":{"num_experts":8,"top_k":2}}' --format text
python scripts/benchmark.py run --name gated_delta_training --override '{"parameters":{"mode":"prefill","sequence_length":16}}' --format text
python scripts/benchmark.py run --name decode --override '{"parameters":{"prompt_length":31,"steps":4}}' --format text
python scripts/benchmark.py run --name kv_cache --override '{"parameters":{"reference_page_size":8,"candidate_page_size":16}}' --format text
```

Previously, individual experiments lived under the production package.
Keep the experiment name when migrating an old command. For instance,
`python scripts/benchmark.py run --name weight_prefetch` uses the new defaults.
The old `official --target` command has been retired. Teams that maintain
an evaluation policy can pin their own manifest, registry, seeds and checks
outside this project.

To try several edits together, copy the defaults and pass your file to
`list` or `run` as a positional argument. Both commands check the entire
file. The JSON report records the selected configuration, environment,
individual timings and diagnostics. Each comparison gets a fresh baseline.
Use the same hardware and software stack when interpreting speedups.

## Understand the smaller workloads

| Experiments | What they isolate |
| --- | --- |
| `rms_norm_training`, `causal_attention_training` | Individual operations from the model, including backpropagation against independent formulas |
| `gated_delta_training` | Full-sequence Gated DeltaNet from a fresh zero state, including projections, gates and recurrent updates |
| `embedding_training` | Token and learned position lookup, including both table gradients |
| `dense_ffn_gelu`, `dense_ffn_swiglu` | Local projections and activation, comparing implementations of each FFN separately |
| `moe_gelu`, `moe_swiglu` | All-expert evaluation versus sparse dispatch using the same top-k router, expert weights and activation |
| `lm_head_training` | Untied, bias-free projection to the full vocabulary before loss or sampling |
| `transformer_block_training` | Eager versus eligible local attention kernels in one complete pre-norm block with a fixed FFN and both residual paths |
| `gradient_storage` | FP32 and BF16 gradient accumulation and rounding |
| `adamw_update` | One CPU AdamW group update from nonzero moments, compared with unfused PyTorch |
| `activation_recomputation` | A complete GPT AdamW step with retained activations versus recomputation |
| `weight_prefetch`, `gradient_transfer`, `optimizer_window` | Scheduling in a small untied GPT with an AdamW update. Prefetch compares depths 2 and 4 separately with depth 1. |
| `linear_weights` | Weight offload in a single linear layer with an AdamW update |

The embedding, dense FFN and head experiments time a functional PyTorch
baseline and discover registered implementations of the same operation.
Set `mode` to `training` for forward and backward, or to `prefill` or
`decode` for forward only. The same modes apply to local MoE. Decode requires
`sequence_length` of 1. Gated DeltaNet accepts `training` and `prefill`.
These local operations use no KV history. For cached execution, select the
separate `decode` experiment. Optional CUDA implementations appear in reports
with their admission results. The standalone `adamw_update` requires CPU.
The [workload guides](../../docs/benchmarking.md#workload-guides) cover each
timing boundary. CPU offload measurements cannot predict device transfer times.

## Use the public framework

```python
from examples.benchmarking.catalog import DEFAULTS, build_registry
from tierweave.benchmarking import run_manifest

result = run_manifest(DEFAULTS, registry=build_registry(), name="nanogpt_training",
                      overrides={"parameters": {"batch_size": 2}},
                      seeds=(2026, 1729), verify_timed=True)
print(result.format_text())
```

The [catalog](catalog.py) supplies the example bindings and discovers
implementations through the component registry. The training cases use
registered option constraints and effect descriptions. To run a different
suite, [build a registry](../../tierweave/benchmarking/README.md) in your own
project. Neither the package nor the examples impose an official scoring policy.

## Standalone experiments

Use the same [CLI](../../scripts/benchmark.py) for experiments
with dedicated timing boundaries and report formats. The previous script
paths have been retired. Append `--help` to inspect each command.

| Command after `python scripts/benchmark.py` | Experiment |
| --- | --- |
| `training-optimizer` | [Complete single-rank training steps](experiments/training_optimizer.py) and native optimizer dispatch |
| `training-scale` | [Training plans, owner loads and manifest validation](experiments/training_scale.py) with logical ranks and no tensor allocation |
| `tp-optimizer` | [Tensor-parallel training steps](experiments/tp_optimizer.py) under torchrun with two or four ranks |
| `decode-graph` | [Eager and graph decode](experiments/decode_graph.py), replay and streaming latency |
| `python-overhead` | [Execution overhead](experiments/python_overhead.py) and optional cProfile output |

For [training scale](../../docs/benchmarking.md#measure-training-plan-scale), use
the current checkout. Start with `python scripts/benchmark.py training-scale --dp 8`.
Use `--case capacity` or `--case manifest` to inspect larger groups independently.

For experiments offering cross-checkout runs, select a trusted framework checkout with
`--source-root` in a fresh process. The experiment code stays with the CLI.
See [profiling](../../docs/runtime_profiling.md) and [decode graphs](../../docs/native_graphs.md)
for complete commands and hardware requirements.

## Compare training configurations

```sh
python scripts/benchmark.py run examples/benchmarking/heterogeneous.json --format text
torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run examples/benchmarking/parallel_training.json --distributed --format text
```

[Heterogeneous steps](heterogeneous.json) vary a single placement or precision
setting. A CPU run checks policy, tensor contents and placement decisions.
Physical transfer costs require GPU execution. For comparisons that switch
precision or AdamW update paths a zero-gradient first step keeps the measured
step's starting master weights and moments identical.

[Parallel training](workloads/parallel_training.py) times the second FP32
nanoGPT update after a fresh first update on each sample. Global tokens,
initial weights and microbatch count match an unsharded PyTorch baseline
on each participant. The baseline is a single-device cost. The distributed
time includes the global loss reduction and uses the slowest rank. Each
rank checks published weights and its owned AdamW masters and moments in
global coordinates. The [two-rank cases](parallel_training.json) cover DP,
TP with and without SP, CP, DP with EP, and replicated versus sharded AdamW
ownership. For four ranks, try the following joint TP and CP case.

```sh
torchrun --standalone --nproc-per-node=4 scripts/benchmark.py run examples/benchmarking/parallel_training.json \
  --distributed --name training_tp_sp --override '{"parameters":{"cp":2}}' --format text
```

The product of DP, TP and CP must equal the group size. EP partitions
independent token lanes. `optimizer_shard_size=0` uses the full replica
group and `1` keeps a complete optimizer copy per replica.

## Score full contexts and replay mixed serving requests

Run the optional [online manifest](online.json) on CPU.

```sh
python scripts/benchmark.py run examples/benchmarking/online.json --format text
```

The [workloads](workloads/online.py) use identical FP32 weights in a two-layer
GPT with SDPA and in an uncached CPU eager model. The scoring experiments
compare selection after downloading complete logits with `score_full`
returning just the requested positions, token log probabilities or top-k
log probabilities and IDs. Positions include repeated and reversed entries.
Both paths use zero KV pages.

`serving_mixed` submits a single burst with two prompt lengths and two greedy
generation limits. It changes concurrent admission from one to `batch_size`.
The timer includes scheduler startup and shutdown, request completion and
retirement. Every published token must match the final result and the full
sequence must match eager generation. Result metadata records time to first
token and inter-token intervals in seconds at the publishing queue. Output
tokens per second use the interval from submission to the last token
publication. Only timed bursts contribute to these metrics.

## Publish weights across roles

Run the [handoff manifest](handoff.json) with at least two participating ranks.

```sh
torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run examples/benchmarking/handoff.json --distributed --format text
```

The [handoff workload](workloads/handoff.py) maps group rank zero to a
training store and every other rank to an independent inference replica.
Both budgets transfer the same FP32 GPT weights. `full` allows the whole
outgoing payload at once. `bounded` caps staging at `max_staging_bytes`
per rank. This cap excludes model storage and transport internals.

Preparation binds the transfer plan, publishes version zero and commits
version one locally. Each measurement republishes version one into fresh
inference stores through the final collective commit. The report uses
the maximum duration across ranks. Checks outside timing verify reader
retirement, preserved version-zero contents and every version-one tensor
against independent local loading.

## Compare communication and compute schedules

```sh
torchrun --standalone --nproc-per-node=2 scripts/benchmark.py run examples/benchmarking/overlap.json --distributed --format text
```

The [schedule comparison](workloads/overlap.py) runs the same two independent
FP32 all-reduce sums and matrix product under three dependency policies.
`serial` completes both reductions before the projection. `overlap` lets the
projection run independently while keeping the reductions serialized.
`multi_queue` also enables concurrent queues when the runtime admits them.
CPU/Gloo excludes the third policy. Every rank checks both reduced buffers
and the projection against FP64 results. Groups and input restoration are
outside the timed region. Compare completed graph durations. Confirm actual
kernel overlap with a device trace before attributing any timing difference
to concurrency.

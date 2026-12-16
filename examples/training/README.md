# nanoGPT training

This directory owns training configuration, data preparation and sampling,
model adaptation, optimizer policy, launch and checkpoint cadence for the shared
[nanoGPT model](../model/nanogpt/model.py). The framework owns execution, state storage and
checkpoint persistence. See the [model guide](../model/nanogpt/README.md) for architecture,
the [inference guide](../inference/README.md) for generation, and the
[framework training source map](../../tierweave/training/README.md) for shared
implementation owners.

## Source map

| File | Responsibility |
| --- | --- |
| [__init__.py](__init__.py) | Package description |
| [config.py](config.py) | Validated training settings, JSON loading, LR schedule and resume compatibility |
| [train.py](train.py) | CLI overrides, distributed setup, run directory checks, training/evaluation loop and checkpoint cadence |
| [distribution.py](distribution.py) | Data, tensor, sequence, context and expert layouts, gradient ownership and optimizer groups |
| [pipeline.py](pipeline.py) | Stage-local training and evaluation for PP and virtual chunks |
| [optimizer.py](optimizer.py) | Canonical parameter names, tied aliases, optimizer defaults, named overrides and Muon units |
| [session.py](session.py) | TierWeave block adapter, optimizer task bindings, parameter ownership and evaluation |
| [data.py](data.py) | Read-only token files and repeatable synthetic token batches |
| [prepare.py](prepare.py) | Convert local UTF-8 text into character tokens and vocabulary metadata |
| [launch.sh](launch.sh) | `torchrun` launcher for one or more CPU/GPU workers |
| [configs/](configs/README.md) | Versioned optimizer and run settings |
| [../model/nanogpt/configs/](../model/nanogpt/configs/README.md) | Shared model configurations |

Commands below run from the repository root in an existing Python 3.10+,
PyTorch 2.5+ environment; distributed object collectives also require NumPy.
Optional attention kernels need their own existing installations, described in
the [backend guide](../../docs/component_backends.md). These entry points do
not install libraries or download datasets.

## Optimization

`--model-config` selects a flat model JSON file, read through
`NanoGPTConfig.from_json()` in the shared [model.py](../model/nanogpt/model.py).
`--config` selects training settings, either directly or in the `training` section of a shared role configuration. Both configuration paths default to their respective `smoke.json`. Individual CLI flags override file values.

AdamW is the default optimizer, with warmup followed by cosine LR decay. When
warmup is enabled, the first update uses `learning_rate / warmup_steps`.
Weight decay applies to matrix parameters. Normalization scales and biases have
no decay. CLI flags override the selected JSON settings. Run
`python -m examples.training.train --help` to list all options.

Selecting `--optimizer muon` uses Muon for internal attention/MLP matrices
including a two-dimensional MoE router, while
embeddings, the output head, normalization scales and biases continue to use
AdamW. Q/K/V rows and output-projection columns default to independent head
units. MLP matrices retain whole-matrix Muon. `--muon-unit whole` selects whole
attention matrices too. Head units preserve their mathematical boundaries when
batched; they are a different update policy from whole-matrix Muon.

To override the defaults, supply [optimizer rules and learning-rate groups](configs/README.md#optimizer-rules-and-learning-rate-groups)
in training JSON. The [recipe](optimizer.py) resolves global names before
partitioning, including both names of a tied embedding and head. Inspect
`session.optimizer_policy.to_dict()` on any rank. The training CLI also saves
the result in `config.json` when rules are present. A rule that matches no
global key appears in `unmatched` and changes no weights.

All training ranks compare a digest of the policy, schedules and parallel
layout at setup. A stage without a local match still joins the exchange.
For distributed sessions, pass a Gloo `control_group` covering the trainers.
If omitted, setup uses the communicator's Gloo parent when available,
otherwise the default world group must use Gloo and cover exactly the trainers.
Direct updates stay on the current store. Independent heads and split Muon
matrices use the [optimizer task planner](../../docs/optimizers.md#tp-task-execution).

Use `--gradient-reduction-device cpu` to reduce device-accumulated gradients on the CPU.
The example places master weights and optimizer state on CPU and defaults to device gradient reduction.

The gradient bucket target defaults to 256 MiB. Use `--bucket-target-bytes`
to override it. For example, `--bucket-target-bytes 4194304` reproduces the
previous 4 MiB target when resuming an older layout. Larger realized buckets
can require larger pinned staging slots. See the [bucket layout guide](../../docs/bucket_layout.md).

The TP optimizer microgroup also targets 256 MiB of FP32 gradients.
`--optimizer-group-bytes 67108864` selects the previous 64 MiB target.
Larger microgroups can reduce all-to-all calls and increase live buffer sizes.
For checkpoint resume, reproduce the saved layout if either target changes
the bucket boundaries, optimizer task hosts or transport groups.

For Muon, `--optimizer-matrix-batch-bytes 16777216` gives each eligible
calculation a 16 MiB tensor workspace budget for batching same-shape matrices
on its compute device, including complete matrices hosted together in one TP
optimizer microgroup. The default is zero. A resumed run can select a new
budget. Keep the budget fixed when comparing numerical reproducibility.
It also applies with `--compile-optimizer`. See the [batching rules](../../docs/optimizers.md#muon-matrix-batching).

By default Muon and AdamW share the selected LR schedule. Warmup and cosine
decay are the default. `--lr-schedule constant` is also available.
The schedule supplies the `optimizer.lr` step control as a float, including
when the JSON file uses an integer such as `"min_lr": 0`. The original values
remain in the resume metadata. Before creating training subgroups, all workers
compare the resume contract, current settings and resolved paths using the
checkpoint metadata digest. Object key order can differ. Use the same JSON
number representation on every worker, since `0` and `0.0` have different
digests. Parameters with the same optimizer, decay
and LR binding share an immutable `RuntimeOptimizerConfig` within a session. Each
step resolves the current rate while retaining task layouts, state allocations
and training graphs. Resume continues the schedule at the restored training step.
See the [runtime optimizer contract](../../docs/optimizers.md#runtime-hyperparameters)
for other adjustable hyperparameters and parameter-group bindings.

## Optional block compilation

`--compile-blocks` selects `torch.compile` for each declared execution block,
including the embedding and output head. The default remains eager execution;
`--no-compile-blocks` overrides an enabled JSON setting. The existing training
adapter injects the current leased weights before the compiled call and owns
retain/recompute, gradients and cleanup afterward. Tied embedding/head weights
still share one store key; compilation does not change optimizer ownership or
checkpoint tensor names.

```sh
TORCH_LOGS=graph_breaks,recompiles python -m examples.training.train \
  --device cuda --dtype bfloat16 --compile-blocks \
  --out-dir runs/nanogpt-compiled
```

The default `--compile-backend inductor` requires an existing working compiler
toolchain. `--compile-backend aot_eager` is useful for capture/autograd correctness
checks; it is not an optimized-kernel benchmark. Each block requires full-graph
capture, so unsupported operations or selected kernels raise instead of silently
selecting partial compilation. Optional Attention implementations must support
the installed Torch/compiler version. The framework's
[training adapter guide](../../tierweave/training/adapters/README.md) describes
the compile boundary and backend restrictions.

Compilation is lazy: initial forward and gradient-enabled replay calls may each
compile a specialization. Measure warmed steps separately, and use
`TORCH_LOGS=graph_breaks,recompiles` to inspect capture and guard failures. The
example keeps evaluation eager. Compiled artifacts are process-local, are not
checkpoint state, and are rebuilt after resume. Repeat the compile settings when
resuming a run. No automatic block merging or inference compilation is enabled.

## Optional optimizer compilation

`--compile-optimizer` selects `torch.compile` for optimizer mathematics and is
independent of `--compile-blocks`. Both default to disabled;
`--no-compile-optimizer` overrides an enabled JSON setting. The implementation
groups compatible calculations within each existing bucket. With a positive
matrix budget it can also compile the batched products for complete matrices
on one host of a TP optimizer microgroup.
It preserves independent Muon matrix units, parameter ownership and per-block
offload; it does not merge buckets or wait for unrelated blocks to become ready.
Scheduling, transfers, candidate commit and weight publication remain outside
the compiled computation. See the [optimizer contract](../../docs/optimizers.md).

```sh
TORCH_LOGS=graph_breaks,recompiles python -m examples.training.train \
  --device cuda --dtype bfloat16 --optimizer muon --compile-optimizer \
  --optimizer-matrix-batch-bytes 16777216 \
  --out-dir runs/nanogpt-compiled-optimizer
```

The default `--optimizer-compile-backend inductor` uses full-graph capture and
requires an existing working compiler toolchain. `aot_eager` is useful for
correctness checks. Compilation is lazy, and learning rates and update counters
remain current on subsequent calls. Measure warmed steps on the target device;
compilation does not promise one fused kernel or a particular speedup. Compiled
artifacts are process-local and are not checkpoint state. Repeat the compile
settings on resume; saved parameter and optimizer-state names stay unchanged.

## CPU smoke run

```sh
python -m examples.training.train \
  --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The default [model configuration](../model/nanogpt/configs/smoke.json) uses two layers, four heads,
embedding width 64, sequence length 32 and vocabulary size 128, with separate
[smoke training settings](configs/smoke.json). With no
`--data-dir`, batches are sampled from a synthetic cyclic token sequence.
Synthetic losses exercise the training path; they do not measure language-model
quality. The run emits JSON setup/train/eval and checkpoint progress records,
writes resolved settings to `config.json`, and completes a checkpoint at the final
step before exiting.

Use a separate output directory for a fresh run. To exercise the other update
policy:

```sh
python -m examples.training.train \
  --device cpu --optimizer muon --steps 2 --out-dir runs/nanogpt-muon
```

## Preparing local data

Prepare an existing UTF-8 text file with a character vocabulary:

```sh
python -m examples.training.prepare \
  --input /path/to/input.txt --output-dir data/local-text
```

The preparer keeps source order, uses the first 90% for training and the last 10%
for validation, and builds one vocabulary across both splits. It writes
little-endian `uint16` `train.bin`/`val.bin` and `meta.json`, including the sorted
character vocabulary. `--val-fraction` changes the split; `--overwrite` explicitly
replaces existing prepared files. Each split must contain at least
`block_size + 1` tokens for training.

Training reads vocabulary size from `meta.json` unless an explicit
`--vocab-size` is supplied. A small CPU run can use the default smoke settings
with a longer context:

```sh
python -m examples.training.train \
  --data-dir data/local-text --device cpu --dtype float32 \
  --n-layer 2 --n-head 4 --n-embd 64 --block-size 64 \
  --batch-size 2 --microbatches 2 --steps 20 \
  --eval-interval 10 --eval-batches 2 --out-dir runs/nanogpt-text
```

Already tokenized nanoGPT-style `train.bin`/`val.bin` files are also accepted when
they contain little-endian `uint16` IDs. Without `meta.json`, provide the vocabulary
size explicitly; pickle metadata is not loaded. For a matching GPT-2-tokenized
corpus, select both the model and its training settings:

```sh
python -m examples.training.train \
  --model-config examples/model/nanogpt/configs/gpt2.json \
  --config examples/training/configs/gpt2.json \
  --data-dir /path/to/tokens --vocab-size 50257 --max-pinned-mib 3072 \
  --device cuda --out-dir runs/nanogpt-gpt2
```

With the 256 MiB bucket target, this single-rank BF16 AdamW layout requires
about 3025 MiB of host staging slots, covered by the 3072 MiB budget above.
The GPT-2 model configuration otherwise uses a
padded vocabulary size of 50304. Every ID must be below the selected vocabulary
size; an explicit size must agree with `meta.json` if it declares one. Tokenization
and acquiring the corpus remain outside this example.

## Launching workers

The launcher uses `PYTHON` (default `python`) from an existing environment and
changes to the repository root before forwarding arguments. Therefore relative
config/data/output paths passed to it are relative to the repository root.
`NPROC_PER_NODE` defaults to one. `--device` defaults to CPU; CUDA must be selected
explicitly.

Two local CPU workers:

```sh
NPROC_PER_NODE=2 bash examples/training/launch.sh \
  --device cpu --steps 2 --out-dir runs/nanogpt-dp-smoke
```

Four local GPU workers on prepared text:

```sh
PYTHON=/path/to/python NPROC_PER_NODE=4 bash examples/training/launch.sh \
  --device cuda --dtype bfloat16 \
  --data-dir data/local-text --out-dir runs/nanogpt-text-gpu
```

Without a parallel configuration the launcher uses every worker for dense data
parallelism. With explicit degrees, launch `dp * tp * cp * pp` workers. The
global optimizer batch contains `dp * batch_size * microbatches * block_size`
tokens. Members of each model-parallel replica process the same sampled sequence.

| Layout | Input, parameters and restrictions |
| --- | --- |
| DP | Each data replica samples independent batches. The default assigns a whole bucket's optimizer state to one owner across its replica group. `--optimizer-shard-size 1` replicates this state on each rank. Larger subgroup sizes must divide the parameter replica group when they partition it. |
| TP | `--tp 2` shards QKV rows, attention output columns and dense FFN matrices. Each lane receives the same tokens. One lane contributes gradients of already-replicated parameters. The head count must divide evenly across TP ranks. Native TP uses SDPA with zero dropout. |
| TP with SP | Add `--sequence-parallel`. Every lane receives an equal contiguous token interval with its global position offset. Attention gathers sequence shards before QKV and reduce-scatters projection outputs. The ordinary dense FFN operates on local tokens with replicated weights. |
| CP | `--cp 2` partitions each sequence into contiguous intervals. Native SDPA exchanges K/V and computes the causal result for each local query interval. Use zero dropout and a block size divisible by CP. |
| Joint TP × CP | `--tp 4 --cp 2` runs a single attention layer on eight ranks. Each group of four owns half the sequence and splits its heads four ways. Ranks with the same heads exchange K/V across the two halves. Each TP shard sums gradients across its CP and DP replicas. Adding `--sequence-parallel` splits each local context across TP lanes as well and requires a block size divisible by TP × CP. |
| EP | Select a MoE model, e.g. `--num-experts 4 --top-k 2 --dp 2 --ep 2`. EP groups partition existing independent token lanes. Each expert rank owns complete experts, and only copies of an identical expert reduce their gradients. The expert count and worker count must divide evenly by EP. TP together with EP requires SP. |
| PP / interleaved PP | `--pp 2 --no-tie-weights` partitions complete blocks across stages. DP may replicate whole pipelines. Each logical stage needs a block. `--virtual-chunks 2` places multiple stages on each physical rank and requires a microbatch count divisible by PP. Each pipeline stage uses the same TP, CP and EP component/replica rules as a single-stage run. Data replicas process independent batches. |

These launches use the small model and synthetic tokens.

```sh
NPROC_PER_NODE=4 bash examples/training/launch.sh --dp 2 --tp 2 --steps 2 --out-dir runs/train-dp2-tp2

NPROC_PER_NODE=8 bash examples/training/launch.sh --tp 4 --cp 2 --steps 2 --out-dir runs/train-tp4-cp2

NPROC_PER_NODE=4 bash examples/training/launch.sh --dp 2 --tp 2 --sequence-parallel \
  --ep 4 --num-experts 4 --top-k 2 --steps 2 --out-dir runs/train-tp2-ep4
```

Model-parallel workers initialize from a common seeded full CPU model and retain
only their local parameter slices in the training store. This requires host
memory for a full initialization model on each worker.

`training.offload` selects a complete list of components for CPU placement.
`master_weight` and `optim_state` place authoritative owner state on CPU.
`weight` streams compute weights and requires `master_weight`. `grad` accumulates
FP32 gradients on CPU and performs CPU reduction. With device accumulation,
`gradient_reduction_device: "cpu"` instead stages each completed gradient bucket
for CPU reduction, requiring CPU master and optimizer state. An empty list keeps
all four components on the compute device. `block_offload` overrides a complete
selection for `embedding`, `blocks.N` or `head`. Tied parameters require matching
placement on all their uses. The activation setting independently selects
`retain` or `recompute`.

```json
{
  "training": {
    "parallel": {"dp": 2, "tp": 2},
    "offload": ["master_weight", "optim_state"],
    "block_offload": {"blocks.0": ["weight", "master_weight", "optim_state"]},
    "activation_policy": "recompute"
  }
}
```

For multiple hosts, run the launcher on every host with identical arguments and
`NNODES`, a distinct `NODE_RANK`, and common `MASTER_ADDR`/`MASTER_PORT` (default
29500). `NPROC_PER_NODE` selects workers per host. All workers must see the same
prepared data and a shared output/checkpoint directory. Single-host runs use
`torchrun --standalone`.

## Sharded training sessions

The Python [session builder](session.py) accepts `weight_partition="sharded"`
and a positive `communication_temporary_bytes` scratch budget. Set
`offload=()` explicitly, use FP32 eager AdamW and register both shard
collectives for every multi-rank weight replica group. Native EP gives
each expert its own copy group. Single-owner experts use local compute
and gradient buffers. The [model-parallel test](../../tests/test_fsdp_model_parallel.py)
shows a four-rank Gloo configuration. The example initializes from complete
CPU inputs. For bounded initialization use the [owned store input](../../docs/training_sharding.md#single-stage-fsdp).
The training CLI and its full-weight evaluation helper retain the replicated
default. Use [live handoff](../../tierweave/orchestration/README.md) to
publish sharded weights to a separate inference store.

## Evaluation and checkpoint resume

`--eval-interval` controls no-grad train/validation estimates; zero disables them.
`--eval-batches` selects batches per split and worker. Evaluation uses a separate
sampler RNG and restores training mode afterward. `--save-interval` adds periodic
checkpoints; a successful final training step always saves one.

`--checkpoint-mode async` is the default. Each save first copies an independent
CPU snapshot and validates its state on the training thread. PyTorch then writes
the snapshot in the background while subsequent training steps run. Snapshot
capture, including device-to-host copies, still pauses training. Select
`--checkpoint-mode sync` to wait for the entire save at each checkpoint boundary.
Both modes use the same format and can be changed on resume.

Only one checkpoint is in flight. A later save waits for the preceding generation
before allocating another snapshot, and exit waits for the final generation before
destroying any process groups. Async submission logs `checkpoint_queued` with
`staging_seconds`, `staging_bytes` and `backpressure_seconds`. Staging time includes
capture and validation; backpressure measures the wait for the previous save.
The existing `checkpoint` event denotes completed publication and is logged on
the training thread when the preceding save is joined. Queuing alone does not
update `latest.json`. There is no local completion polling that could send ranks
into different training branches.

Use `--checkpoint-staging-mib N` for an optional per-worker snapshot tensor budget;
zero, the default, means no explicit limit. The framework checks estimates before
copying, then verifies actual tensor bytes. This is not a total host-memory limit:
metadata, DCP buffers, provider temporary allocations and allocator overhead are
additional. Background storage traffic and checksum reads also share CPU and
memory/network bandwidth with training. Choose cadence using the staging and
backpressure measurements on the target system; async does not guarantee zero
training overhead. For example:

```sh
python -m examples.training.train \
  --device cpu --steps 10 --save-interval 5 \
  --checkpoint-mode async --checkpoint-staging-mib 256 \
  --out-dir runs/nanogpt-async
```

Checkpoints use the shared `tierweave.training.checkpointing` module backed by
PyTorch Distributed Checkpoint (DCP). The recipe registers named providers for
parameter/optimizer state, CPU/CUDA/Python and
data-sampler RNG, and training progress (completed steps and global token count).
The LR schedule is deterministic from the saved recipe and restored step. The
framework stores logical state descriptions separately from physical layout
constraints, loads into independent CPU staging, and validates every provider
on every rank before applying state. DCP writes the tensor data; the framework
publishes its checksummed files through a completion manifest and `latest.json`.
To continue in place, pass the run directory or the explicit step named by
its current `latest.json` to `--resume`.

```sh
python -m examples.training.train \
  --device cpu --resume runs/nanogpt-smoke \
  --steps 4 --out-dir runs/nanogpt-smoke
```

Here `--steps 4` means four total completed updates. To branch from an older
step, give the new run its own output directory. For example, after the
two-step smoke run and the continuation above, fork from step two with

```sh
python -m examples.training.train \
  --device cpu --resume runs/nanogpt-smoke/step_00000002 \
  --steps 4 --out-dir runs/nanogpt-branch
```

Use one writer per run directory. Before replacing `config.json` or training,
rank zero checks the restored run and step against the output's publication
pointer and shares any failure with all ranks. An alias for the same run
directory is allowed. A different run at the same step cannot reuse the
directory. Choose a new output directory if the pointer is missing or damaged
but previous settings or checkpoint directories remain. The CLI refuses to
replace linked run metadata and reserves step directory names regardless of
case, including future steps. The [path checks](../outputs.py) also protect
these steps during OPD and GRPO exports. Training replaces `config.json`
atomically after the checks pass.

Repeat the original model/training configs, dataset and CLI overrides when resuming. The
same model, optimizer policy, data contents, worker topology and device type are
required; stopping step, logging/checkpoint cadence, persistence mode and staging
budget may change. Existing
published step directories are not overwritten. All model initialization and
seeding precede state restoration; the engine is constructed afterward using
the store's restored version. Saves use a shared filesystem and require the same
state layout. Changing topology during restore is not implemented. The separate
[RMSNorm weight importer](../inference/README.md#cached-text-generation) does not
load these DCP checkpoints or restore optimizer/training state. The
[checkpointing guide](../../docs/checkpointing.md#asynchronous-persistence-and-staging)
describes the common API, completion/error handling and scaling boundaries.

See [validation boundaries](../../docs/validation.md) for recorded tests.
CUDA/NCCL execution, NVIDIA GPU throughput and convergence need measurements on the
target setup.

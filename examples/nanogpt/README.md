# nanoGPT with RMSNorm

This example trains and runs a decoder-only language model through TierWeave. It follows
[nanoGPT's architecture](https://github.com/karpathy/nanoGPT/blob/master/model.py): learned positions, causal multi-head attention and dense GELU blocks,
with **RMSNorm replacing LayerNorm**. It includes a strict importer for the
RMSNorm recipe in a `model`/`model_args` checkpoint. This does not
import ordinary LayerNorm nanoGPT models or restore TierWeave training checkpoints.
No upstream repository or dependency source is copied into this directory.

## Source map

| File | Responsibility |
| --- | --- |
| [model.py](model.py) | Model dimensions, component composition, tied embeddings and initialization |
| [config.py](config.py) | Validated training settings, JSON recipes, LR schedule and resume compatibility |
| [train.py](train.py) | CLI overrides, distributed setup, training/evaluation loop and checkpoint cadence |
| [training.py](training.py) | TierWeave block adapter, optimizer policy, parameter ownership and evaluation |
| [data.py](data.py) | Read-only token files and repeatable synthetic token batches |
| [prepare.py](prepare.py) | Convert a local UTF-8 text file into character tokens and vocabulary metadata |
| [inference/](inference/README.md) | Checkpoint interpretation, cached generation/continuation and a local text-only Chat Completions bridge |
| [training/checkpointing](../../tierweave/training/checkpointing/README.md) | Framework checkpoint publication, validation and same-layout restore |
| [launch.sh](launch.sh) | `torchrun` launcher for one or more CPU/GPU workers |
| [configs/smoke.json](configs/smoke.json) | Small CPU-friendly model with synthetic-token defaults |
| [configs/shakespeare.json](configs/shakespeare.json) | Character-model recipe for locally prepared text |
| [configs/gpt2.json](configs/gpt2.json) | GPT-2-sized geometry for already tokenized data |

Use an existing Python 3.10+ environment with PyTorch 2.5+; distributed object
collectives also require NumPy. Optional attention kernels need their own existing
installations, described in the [backend guide](../../docs/component_backends.md).
The example does not install libraries or download datasets. GPT-2 text generation
optionally uses external `tiktoken`, whose first vocabulary lookup may download
tokenizer data. Commands below run from the repository root.

## Model and optimization

The model is learned token plus absolute-position embeddings, followed by
`n_layer` pre-norm residual blocks and a final RMSNorm/vocabulary projection.
Each block contains causal multi-head attention and a `4 * n_embd` GELU MLP.
Embedding, attention and residual dropout use the configured dropout probability;
projection biases are optional. The token table and vocabulary projection share
one parameter by default, including one accumulated gradient and optimizer state.
Use `--no-tie-weights` for a separate output table.

Linear/embedding weights start with standard deviation `0.02`. Attention output
and MLP down-projection weights use `0.02 / sqrt(2 * n_layer)`; linear biases start
at zero and RMSNorm scales at one. The supplied recipes disable projection biases.
RMSNorm and these selected settings mean this is not mathematically identical to
the original LayerNorm-based nanoGPT model. Adding explicit positions and cache
views has not changed the default training computation or tied-weight behavior.

AdamW is the default optimizer, with warmup followed by cosine LR decay. The
first warmup update has a positive LR. Weight decay applies to matrix parameters;
normalization scales and biases have no decay. CLI flags override the selected
JSON recipe; `python -m examples.nanogpt.train --help` lists all options.

Selecting `--optimizer muon` uses Muon for internal attention/MLP matrices, while
embeddings, the output head, normalization scales and biases continue to use
AdamW. Q/K/V rows and output-projection columns default to independent head
units. MLP matrices retain whole-matrix Muon. `--muon-unit whole` selects whole
attention matrices too. Head units preserve their mathematical boundaries when
batched; they are a different update policy from whole-matrix Muon.

Both Muon and its accompanying AdamW parameters use the selected LR schedule;
warmup and cosine decay are the default. `--lr-schedule constant` is also available.
The schedule supplies the `optimizer.lr` step control through
`RuntimeOptimizerConfig`; task layouts, state allocations and training graphs
remain reusable. Resume continues the schedule at the restored training step.
See the [runtime optimizer contract](../../docs/optimizers.md#runtime-hyperparameters)
for other adjustable hyperparameters and parameter-group bindings.

## CPU smoke run

```sh
python -m examples.nanogpt.train \
  --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The default [smoke recipe](configs/smoke.json) uses two layers, four heads,
embedding width 64, sequence length 32 and vocabulary size 128. With no
`--data-dir`, batches are sampled from a synthetic cyclic token sequence.
Synthetic losses exercise the training path; they do not measure language-model
quality. The run emits JSON setup/train/eval and checkpoint progress records,
writes resolved settings to `config.json`, and completes a checkpoint at the final
step before exiting.

Use a separate output directory for a fresh run. To exercise the other update
policy:

```sh
python -m examples.nanogpt.train \
  --device cpu --optimizer muon --steps 2 --out-dir runs/nanogpt-muon
```

## Preparing local data

Prepare an existing UTF-8 text file with a character vocabulary:

```sh
python -m examples.nanogpt.prepare \
  --input /path/to/input.txt --output-dir data/shakespeare
```

The preparer keeps source order, uses the first 90% for training and the last 10%
for validation, and builds one vocabulary across both splits. It writes
little-endian `uint16` `train.bin`/`val.bin` and `meta.json`, including the sorted
character vocabulary. `--val-fraction` changes the split; `--overwrite` explicitly
replaces existing prepared files. Each split must contain at least
`block_size + 1` tokens for training.

The [character recipe](configs/shakespeare.json) reads vocabulary size from
`meta.json`. A small CPU run on those files can override the recipe's model and
precision:

```sh
python -m examples.nanogpt.train \
  --config examples/nanogpt/configs/shakespeare.json \
  --data-dir data/shakespeare --device cpu --dtype float32 \
  --n-layer 2 --n-head 4 --n-embd 64 --block-size 64 \
  --batch-size 2 --microbatches 2 --steps 20 \
  --eval-interval 10 --eval-batches 2 --out-dir runs/nanogpt-text
```

Already tokenized nanoGPT-style `train.bin`/`val.bin` files are also accepted when
they contain little-endian `uint16` IDs. Without `meta.json`, provide the vocabulary
size explicitly; pickle metadata is not loaded. For example, use
`--config examples/nanogpt/configs/gpt2.json --data-dir /path/to/tokens --vocab-size 50257`
for a matching GPT-2-tokenized corpus. The GPT-2 geometry recipe otherwise uses a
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
NPROC_PER_NODE=2 bash examples/nanogpt/launch.sh \
  --device cpu --steps 2 --out-dir runs/nanogpt-dp-smoke
```

Four local GPU workers on prepared text:

```sh
PYTHON=/path/to/python NPROC_PER_NODE=4 bash examples/nanogpt/launch.sh \
  --device cuda --dtype bfloat16 \
  --config examples/nanogpt/configs/shakespeare.json \
  --data-dir data/shakespeare --out-dir runs/nanogpt-text-gpu
```

These workers use dense data parallelism, with TierWeave's planned optimizer
owners, gradient reduction and parameter publication. This recipe does not enable
TP, PP or EP. Each worker samples independent batches; `--microbatches` controls
gradient accumulation before one optimizer update. Tokens per global update are:

```text
world_size * batch_size * microbatches * block_size
```

Loss and gradients are normalized over that global token count. Choose
`--residency resident|streamed` and `--activation-policy retain|recompute` for weight
and activation placement. GPU/BF16 execution requires compatible hardware and
runtime support; the launch command itself is not a performance claim.

For multiple hosts, run the launcher on every host with identical arguments and
`NNODES`, a distinct `NODE_RANK`, and common `MASTER_ADDR`/`MASTER_PORT` (default
29500). `NPROC_PER_NODE` selects workers per host. All workers must see the same
prepared data and a shared output/checkpoint directory. Single-host runs use
`torchrun --standalone`.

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
python -m examples.nanogpt.train \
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
Resume from either the output directory or an explicit `step_XXXXXXXX` directory:

```sh
python -m examples.nanogpt.train \
  --device cpu --resume runs/nanogpt-smoke \
  --steps 4 --out-dir runs/nanogpt-smoke
```

Here `--steps 4` means four total completed updates, not four additional updates.
Repeat the original config, dataset and training overrides when resuming. The
same model, optimizer policy, data contents, worker topology and device type are
required; stopping step, logging/checkpoint cadence, persistence mode and staging
budget may change. Existing
published step directories are not overwritten. All model initialization and
seeding precede state restoration; the engine is constructed afterward using
the store's restored version. Saves use a shared filesystem and require the same
state layout. Changing topology during restore is not implemented. The separate
[RMSNorm weight importer](inference/README.md#cached-text-generation) does not
load these DCP checkpoints or restore optimizer/training state. The
[checkpointing guide](../../docs/checkpointing.md#asynchronous-persistence-and-staging)
describes the common API, completion/error handling and scaling boundaries.

## Inference

Use the [inference guide](inference/README.md) for known RMSNorm checkpoint
loading, cached generation with retained-session continuation, and a loopback
Chat Completions/SSE bridge. These entry points reuse this directory's model
and the framework's inference/runtime implementations.

See [validation boundaries](../../docs/validation.md) for recorded tests. CUDA/NCCL
execution, NVIDIA GPU throughput and convergence need measurements on the target setup.

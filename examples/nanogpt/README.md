# nanoGPT with RMSNorm

This example trains and runs a decoder-only language model through TierWeave.
It follows [nanoGPT's architecture](https://github.com/karpathy/nanoGPT/blob/master/model.py),
with **RMSNorm replacing LayerNorm**. Training and inference adapt the same model;
each owns its workflow. No upstream repository or dependency source is copied
into this directory.

## Source map

| File or directory | Responsibility |
| --- | --- |
| [model.py](model.py) | Shared model dimensions, component composition, tied embeddings and initialization |
| [configs/](configs/README.md) | Pure model configuration shared by training and inference |
| [training/](training/README.md) | Training recipes, data preparation, optimizer policy, worker launch and checkpoint resume |
| [inference/](inference/README.md) | Checkpoint interpretation, cached generation/continuation and a local text-only Chat Completions bridge |

The framework owns [model components](../../tierweave/modeling/README.md),
[training state and execution](../../tierweave/training/README.md), and
[inference storage and scheduling](../../tierweave/inference/README.md).
Use an existing Python 3.10+ environment with PyTorch 2.5+. Optional attention
kernels need their own installations; see the
[backend guide](../../docs/component_backends.md).

## Model

The model is learned token plus absolute-position embeddings, followed by
`n_layer` pre-norm residual blocks and a final RMSNorm/vocabulary projection.
Each block contains causal multi-head attention and a `4 * n_embd` GELU MLP.
Embedding, attention and residual dropout use the configured dropout probability;
projection biases are optional. The token table and vocabulary projection share
one parameter by default, including one accumulated gradient and optimizer state.
The training CLI accepts `--no-tie-weights` for a separate output table.

Linear/embedding weights start with standard deviation `0.02`. Attention output
and MLP down-projection weights use `0.02 / sqrt(2 * n_layer)`; linear biases start
at zero and RMSNorm scales at one. The supplied recipes disable projection biases.
RMSNorm and these selected settings mean this is not mathematically identical to
the original LayerNorm-based nanoGPT model. Adding explicit positions and cache
views has not changed the default training computation or tied-weight behavior.

## Training

Start with the CPU smoke run from the repository root:

```sh
python -m examples.nanogpt.training.train \
  --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The [training guide](training/README.md) covers local data preparation, AdamW/Muon,
CPU/GPU workers, evaluation and checkpoint resume. Shared
[model configurations](configs/README.md) live alongside the model;
[training settings](training/configs/README.md) stay under `training/`.
Both are hand-written, versioned templates. Training selects them independently
with `--model-config` and `--config`; individual CLI flags override their values.
Prepared data belongs in the ignored repository-root `data/` directory; resolved
run configurations and checkpoints belong in ignored `runs/` directories.

## Inference

Use the [inference guide](inference/README.md) for known RMSNorm checkpoint
loading, cached generation with retained-session continuation, and a loopback
Chat Completions/SSE bridge. The strict `model`/`model_args` importer accepts the
RMSNorm recipe; it does not import ordinary LayerNorm nanoGPT models or restore
TierWeave training checkpoints. GPT-2 tokenization optionally uses `tiktoken`,
whose first vocabulary lookup may download tokenizer data.

Training and inference use the same `NanoGPTConfig` definition and JSON parser.
Inference normally obtains model configuration from the checkpoint. An optional
`--model-config` supplies a shared model JSON file that must agree with the
checkpoint; it does not override the checkpoint's architecture.

See [validation boundaries](../../docs/validation.md) for recorded tests. CUDA/NCCL
execution, NVIDIA GPU throughput and convergence need measurements on the target setup.

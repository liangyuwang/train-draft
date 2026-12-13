# Model examples

Each directory is a complete model recipe: architecture, configuration, data
preparation, training, inference, launch scripts and checkpoints live together. Start with
the model's README; its opening source map identifies the files to read or change.

Framework implementation maps: [modeling](../tierweave/modeling/README.md),
[training](../tierweave/training/README.md) and
[inference](../tierweave/inference/README.md).

| Model | Directory | Included workflow |
| --- | --- | --- |
| nanoGPT with RMSNorm | [nanogpt](nanogpt/README.md) | Single-worker/dense-DP training, AdamW/Muon, evaluation/resume, checkpoint import, cached generation, text-only Chat Completions and [online GRPO with separate training and rollout workers](nanogpt/README.md#online-grpo) |

Run from the repository root in an existing PyTorch environment:

```sh
python -m examples.nanogpt.training.train --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The default smoke recipe uses synthetic tokens and requires no dataset download.
See [nanoGPT's launch guide](nanogpt/training/README.md#launching-workers) for CPU/GPU workers
and [inference guide](nanogpt/inference/README.md) for generation, continuation
and the local HTTP interface. GPT-2 text generation optionally uses
`tiktoken`; its first vocabulary lookup may download tokenizer data. Inference
has been checked on CPU; MPS is unsupported. See
[validation boundaries](../docs/validation.md) for measured coverage.

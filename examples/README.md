# Model examples

Each directory is a complete model recipe: architecture, configuration, data
preparation, training, launch scripts and checkpoints live together. Start with
the model's README; its opening source map identifies the files to read or change.

Framework implementation maps: [modeling](../tierweave/modeling/README.md) and
[training](../tierweave/training/README.md).

| Model | Directory | Included workflow |
| --- | --- | --- |
| nanoGPT with RMSNorm | [nanogpt](nanogpt/README.md) | Synthetic smoke run, local character data, single-worker or dense-DP training, AdamW/Muon, evaluation and resume |

Run from the repository root in an existing PyTorch environment:

```sh
python -m examples.nanogpt.train --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The default smoke recipe uses synthetic tokens and requires no dataset download.
See [nanoGPT's launch guide](nanogpt/README.md#launching-workers) for CPU/GPU workers
and [validation boundaries](../docs/validation.md) for measured coverage.

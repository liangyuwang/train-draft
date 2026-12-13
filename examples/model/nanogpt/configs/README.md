# nanoGPT model configurations

These hand-written JSON templates live alongside the shared [model.py](../model.py)
and are versioned with the example. Each is a flat object containing only
`NanoGPTConfig` fields, such as vocabulary size, layer dimensions, context length
and normalization settings. `NanoGPTConfig.from_json()` provides the shared parser
and validation; omitted fields use the model configuration's defaults.

| Configuration | Purpose |
| --- | --- |
| [smoke.json](smoke.json) | Small model used by the default CPU smoke run |
| [gpt2.json](gpt2.json) | GPT-2-sized geometry; the model still uses RMSNorm |
| [gpt2-moe.json](gpt2-moe.json) | Same geometry as `gpt2.json`, with four GELU experts per layer and top-2 routing |

Run one GPT-2 MoE training step on synthetic tokens with two GPUs. Each rank
owns two of the four experts in each layer.

```sh
torchrun --standalone --nproc-per-node=2 -m examples.training.train \
  --model-config examples/model/nanogpt/configs/gpt2-moe.json --device cuda \
  --dp 2 --ep 2 --batch-size 1 --microbatches 1 --steps 1 --out-dir runs/gpt2-moe-ep2
```

Training reads a model configuration with `--model-config` and selects separate
[training settings](../../../training/configs/README.md) with `--config`. Inference uses
checkpoint configuration by default; its optional `--model-config` must match
that configuration after defaults are resolved. Neither path accepts the former
combined `model`/`training` JSON envelope as a model configuration.

Keep these templates in Git. Store local prepared tokens and metadata under the
ignored repository-root `data/` directory, and generated `config.json`, logs and
checkpoints under ignored `runs/` directories. Local benchmark outputs and
downloaded model weights are not recipe templates.

See the [training guide](../../../training/README.md) for overrides, data preparation, launching
workers and checkpoint resume, and the [model guide](../README.md) for shared
architecture.

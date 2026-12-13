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

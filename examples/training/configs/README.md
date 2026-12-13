# nanoGPT training settings

The versioned templates set the optimizer, batch size, learning-rate schedule and checkpoint cadence. Training settings also accept a `parallel` object, an `offload` component list, and per-block `block_offload` overrides.
Configuration validation lives in [config.py](../config.py) and CLI overrides are applied in [train.py](../train.py). Model dimensions belong in the shared
[model configurations](../../model/nanogpt/configs/README.md).

| Configuration | Purpose |
| --- | --- |
| [smoke.json](smoke.json) | Default short CPU run using synthetic tokens |
| [gpt2.json](gpt2.json) | Longer training schedule for GPT-2-sized geometry and prepared tokens |

Select training settings with `--config` and model settings independently with
`--model-config`. Both default to `smoke.json` in their own directory. A shared run configuration places training settings under the `training` key alongside the other role settings.

Keep these reusable templates in Git. Generated resolved configurations, logs and
checkpoints belong under ignored `runs/` directories; prepared tokens belong in
the ignored repository-root `data/` directory.

See the [training guide](../README.md) for commands, overrides and checkpoint
resume, and the [model guide](../../model/nanogpt/README.md) for architecture.

# nanoGPT training settings

These versioned JSON templates contain only flat `TrainConfig` fields, such as
optimizer settings, batch sizes, learning-rate schedule and checkpoint cadence.
[config.py](../config.py) validates them; [train.py](../train.py) applies individual
CLI overrides. Model dimensions belong in the shared
[model configurations](../../model/nanogpt/configs/README.md).

| Configuration | Purpose |
| --- | --- |
| [smoke.json](smoke.json) | Default short CPU run using synthetic tokens |
| [gpt2.json](gpt2.json) | Longer training schedule for GPT-2-sized geometry and prepared tokens |

Select training settings with `--config` and model settings independently with
`--model-config`. Both default to `smoke.json` in their own directory. No file-name
matching or combined model/training envelope is used.

Keep these reusable templates in Git. Generated resolved configurations, logs and
checkpoints belong under ignored `runs/` directories; prepared tokens belong in
the ignored repository-root `data/` directory.

See the [training guide](../README.md) for commands, overrides and checkpoint
resume, and the [model guide](../../model/nanogpt/README.md) for architecture.

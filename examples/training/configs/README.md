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

## Optimizer rules and learning-rate groups

Pass these structured fields in JSON with `--config`. For the two-layer smoke
model this example trains the first QKV matrix with AdamW at the main rate and
the second with head-wise Muon on its own schedule.

```json
{
  "training": {
    "optimizer_rules": [
      {"pattern": "blocks.*.attention.qkv.weight", "optimizer": "muon", "muon_unit": "head", "lr_group": "qkv"},
      {"pattern": "blocks.0.attention.qkv.weight", "optimizer": "adamw", "weight_decay": 0}
    ],
    "lr_groups": {
      "qkv": {"learning_rate": 0.002, "lr_schedule": "cosine", "warmup_steps": 2, "decay_steps": 10}
    }
  }
}
```

Use logical parameter paths before partitioning. An exact path wins, followed
by the first matching pattern in list order. Each `*` matches one path component.
Only the winning rule contributes overrides. Omitted fields inherit the
[model recipe](../optimizer.py). Tied aliases must agree. For runs with rules,
inspect `optimizer_policy` in the training run's `config.json` for each winning
rule, shadowed matches, control bindings and unmatched patterns.

An override can select `adamw` or `muon`, set a finite nonnegative
`weight_decay`, choose a `muon_unit` or bind an `lr_group`. Muon requires
a matrix in this recipe. Use `whole` for a complete matrix or `head` for
attention QKV rows and output projection columns. A rule cannot assign
a Muon unit to an AdamW parameter.

Give each group an ASCII identifier and a required `learning_rate`. Every
referenced group must exist and every declared group needs a rule. Group
defaults are `lr_schedule="constant"`, `min_lr=0`, `warmup_steps=0` and
`decay_steps=1000`. For cosine decay, `decay_steps` must exceed `warmup_steps`.
The main rate uses `optimizer.lr` and each group uses `optimizer.<name>.lr`.
`--learning-rate` changes only the main rate. Training, GRPO and OPD evaluate
all schedules at the same zero-based optimizer update index, including each
GRPO policy epoch. Keep the ordered rules and schedule settings on resume.

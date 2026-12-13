# Online GRPO

Train a policy to repeat the final prompt token. Rank 0 owns the dense nanoGPT
and its AdamW optimizer. The other ranks jointly generate answers. With the
built-in two-head model, use two processes for dense rollout or three for TP2
rollout. TP splits the attention and MLP matrices across workers. Pass a model
JSON with `--model-config` to override the built-in dimensions.

```sh
torchrun --standalone --nproc-per-node=3 -m examples.grpo.train \
  --device cpu --rounds 20 --policy-epochs 2 --save-weights runs/nanogpt-grpo/weights.pt
```

Use `--device cuda` for one GPU per process and `--residency streamed` to keep
the trainer's compute-weight backing on the CPU. The default recipe starts from
random weights. Each round of [sampling](rollout.py) draws eight responses
per prompt from the full vocabulary and records each sampled token's behavior
log-probability. A correct copy earns 1. Other tokens earn partial credit based
on their distance around the eight-token vocabulary. `copy_accuracy` counts
exact token matches.

The [objective](objective.py) normalizes rewards within each prompt group
and averages token losses within each response. Two optimizer steps reuse
those behavior log-probabilities and advantages. The clipped surrogate uses
a default probability-ratio interval of [0.8, 1.2] and a sampled KL penalty
against the frozen initial policy.
Sampling and training take turns. The trainer waits for the entire rollout
batch, completes all policy epochs on it, then publishes the updated weights.
The rollout workers wait for that version before sampling the next batch.
With two epochs, the rollout versions are 0, 2, 4 and so on. Each publication
uses [`weight_handoff`](../../tierweave/orchestration/README.md). The algorithm
follows outcome-supervised GRPO in [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300#S4.SS1).

The trainer prints JSON for every round and evaluates the initial and final
policy with the same prompts and sampling seed. `--save-weights` optionally
exports the final canonical tensors. To use them with the same model config,
pass the file to [`inference.load_weights`](../../tierweave/inference/README.md)
with `rollout_adapter(config)`.

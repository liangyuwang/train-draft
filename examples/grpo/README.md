# Online GRPO

Train a policy to repeat the final prompt token. Rank 0 owns the dense nanoGPT
and its AdamW optimizer. The other ranks form rollout replicas. Set
`--rollout-tp-size` to the number of ranks per replica. By default, all
rollout ranks form one replica. A TP2 replica splits the attention and MLP
weights over two ranks. Pass a model JSON with `--model-config` to change
the built-in two-head geometry.

## Scheduling

Choose a mode with `--mode`. A prompt group contains all sampled answers
for one prompt. Each update consumes exactly `--num-prompts` complete groups.

| Mode | When can training start? | Who waits for publication? |
| --- | --- | --- |
| `sync` (default) | After every group for the current round has returned. | All replicas enter the next rollout phase with the updated weights. |
| `semi-async` | Once a batch is ready, one extra group from the current sampling phase may finish during training. It enters the next batch. | The job drains that tail and refreshes the replicas before starting the next phase. |
| `async` | As soon as any replica returns a fresh-enough batch. Other replicas can keep generating through multiple updates. | The trainer publishes to the individual replica it is about to reuse. Only that replica's TP ranks participate. |

Run a trainer and two independent, single-rank replicas:

```sh
torchrun --standalone --nproc-per-node=3 -m examples.grpo.train \
  --mode async --rollout-tp-size 1 --max-staleness 2 --policy-epochs 2 --rounds 20
```

Use the same command with `--mode sync` or `--mode semi-async` to compare
waiting scopes on the same layout. For two TP2 replicas, use five processes
and `--rollout-tp-size 2`. Each replica has at most one outstanding sampling
task. The trainer receives CPU trajectories directly from the ready replica's
leader. Weight publication uses the [handoff API](../../tierweave/orchestration/README.md)
and blocks the trainer and that replica until the transfer completes. Other
replicas can continue sampling in async mode. Shutdown drains outstanding results.

**Freshness.** `--max-staleness` bounds the difference between the trainer's
optimizer-step version at batch admission and each group's behavior version.
It defaults to `--policy-epochs`. Async discards an expired batch, refreshes
that replica and dispatches new samples. Semi-async carries a tail only when
the bound permits an entire update and there are at least two prompts in the
batch. With a bound of zero, all admitted groups start training on their
sampling version. The subsequent policy epochs still reuse those actions.

**Trajectory ownership.** All three modes keep each complete prompt group on
one replica and one immutable weight version through its final token. A
replica receives new weights between sampling tasks. This also keeps its KV
cache and the recorded behavior log-probabilities consistent.

## Task and objective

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
against the frozen initial policy. The algorithm
follows outcome-supervised GRPO in [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300#S4.SS1).

The trainer prints its starting `trainer_version`, each prompt group's
`behavior_versions`, and the largest `policy_lag` per round.
`--rounds` counts accepted training batches. Rejected async results are
logged as `async_discard`. Which replica finishes first can vary between runs.
The initial and final evaluations use the same replica and seed.
`--save-weights` optionally
exports the final canonical tensors. To use them with the same model config,
pass the file to [`inference.load_weights`](../../tierweave/inference/README.md)
with `rollout_adapter(config)`.

## How the reports inform this example

MiniMax M4 keeps a job-wide phase transition and dedicates a small share of
capacity to stragglers during training. The example borrows the phase boundary
and uses one trailing prompt group on its separate rollout hardware.
Beam lets serving instances adopt updates independently while the trainer
consumes ready batches. This example uses a separate trainer-to-replica
handoff group for each instance. [MiniMax M4, pp. 45–47](https://arxiv.org/pdf/2612.11484#page=45) ·
[Forge Figure 3](https://www.minimax.io/blog/forge-v2) ·
[Beam, pp. 65–68](https://reflection.ai/documents/beam-model-tech-report.pdf#page=65)

Trajectory continuation is a separate choice. DeepSeek describes token-boundary
preemption with KV and expert-routing state reused after an update. Kimi
prioritizes unfinished trajectories in later rounds and waits for all responses
to a prompt before optimizing it. Nemotron's multi-teacher distillation recipe
corrects for a one-step-old student with token probability ratios. These are
distinct choices about continuation, grouping and sample age. The example
keeps complete groups, fixed trajectory weights and a configurable admission
limit across all three schedules. [DeepSeek V4.1-Flash, pp. 30–31](https://arxiv.org/pdf/2609.19969#page=30) ·
[Kimi K3, p. 13](https://arxiv.org/pdf/2607.24653#page=13) ·
[Nemotron 3.5, p. 19](https://arxiv.org/pdf/2610.38095#page=19)

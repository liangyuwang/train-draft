# Online GRPO

Train a policy to repeat the final prompt token. The default two-process
job puts the actor and AdamW optimizer on rank 0 and the rollout on rank 1.
Use `--model-config` to replace the built-in two-head geometry.

## Role configuration

Pass the same JSON file to the three example entry points. GRPO reads its
scheduler settings, the actor's training settings, and the rollout's
inference settings. For example, save the following as `roles.json` and run
`torchrun --standalone --nproc-per-node=4 -m examples.grpo.train --config roles.json`.

```json
{
  "training": {
    "parallel": {"dp": 2},
    "offload": ["master_weight", "weight", "grad", "optim_state"]
  },
  "inference": {
    "parallel": {"tp": 2},
    "page_size": 4, "num_pages": 16, "max_batch_size": 8, "prefill_chunk_size": 2
  },
  "grpo": {
    "placement": {"trainer_ranks": [0, 1], "rollout_ranks": [2, 3]},
    "mode": "sync", "rounds": 2, "policy_epochs": 2
  }
}
```

To reuse two GPUs, change `rollout_ranks` to `[0, 1]`, launch two
processes and pass `--device cuda`. Both roles then run in each process.
At a completed optimizer version the ranks redistribute the actor weights,
stage one source shard at a time through CPU, and allocate an independent
store with each rollout rank's local weights. They release those stores
after the sampling phase and resume optimization. The trainer retains its
optimizer state and its frozen reference shards throughout the job.
Temporal sharing requires `sync`. Disjoint rank sets support all three modes.
For a single-rank colocated smoke run, set both rank lists to `[0]` and both
parallel settings to `{"dp": 1}`.

- The rank lists are sorted global IDs in one torchrun world. Their union covers the world.
  Overlapping sets must be identical. Multiple trainers occupy a contiguous prefix starting at zero.
  Each CUDA process binds `LOCAL_RANK` on its own host. CPU runs use Gloo.
- The actor uses the [training layout](../training/README.md), including DP,
  TP, CP, sequence-parallel TP, MoE EP and PP with virtual chunks.
  The trainer rank count is `dp × tp × cp × pp`. Sequence partitions must
  divide the actual causal input length (`prompt_length + response_length - 1`).
  With `{"tp": 4, "cp": 2}`, eight trainer ranks form two context partitions.
  Ranks 0–3 share the first token interval and ranks 4–7 share the second.
  The four TP lanes in each interval split the weights and attention heads.
  They contribute that interval’s action statistics once, including when a
  partition contains only prompt tokens. The global loss
  divides by the full response length and completion count.
  Pipeline stages require an explicitly untied model and equally sized
  microbatches across DP replicas. Interleaving requires the microbatch
  count to be divisible by PP. The frozen reference follows the same
  physical and virtual stages as the actor.
- Rollout uses the same [replica builder](../inference/parallel.py) as
  generation and serving. `inference.parallel.dp` counts independent replicas.
  Within one replica use TP, MoE EP, equal-width joint TP/EP, or PP on a dense model.
  The width multiplied by DP must match the rollout rank count. PP needs at least
  one layer per stage. Cached inference requires `cp=virtual_chunks=1` and
  `sequence_parallel=false`. Without an explicit rollout layout, `--rollout-tp-size`
  selects the width. By default all rollout ranks form one TP replica.
- [Training settings](../training/README.md) control dtype, optimizer,
  learning-rate schedule, clipping, component offload and optimizer sharding.
  Each policy epoch evaluates the [named learning-rate groups](../training/configs/README.md#optimizer-rules-and-learning-rate-groups)
  at the actor's current version. The main rate can be zero if at least one
  named schedule has a positive learning rate. A zero rate still permits
  optimizer state updates.
  The online batch comes from `num_prompts × group_size`, with at least one
  response per DP replica in each training microbatch. Set the microbatch count
  with `training.microbatches`. The product of `rounds` and `policy_epochs`
  determines the number of optimizer steps. Offline corpus batching, evaluation and checkpoint intervals
  belong to the standalone training command. GRPO can export final weights
  with `--save-weights`.
- Rollout accepts `inference.dtype`, `device`, `threads`, `num_pages`,
  `page_size`, `max_batch_size` and `prefill_chunk_size`. Large prompt groups
  are sampled in contiguous minibatches. The page budget counts a prompt's
  shared full pages once and reserves space for each branch's writable suffix.
  With one generated token, only the parent prompt needs pages. A larger
  admitted minibatch can change the sampled tokens for a fixed seed. Rewards and
  advantages are computed after all responses return. A complete response
  must fit in the page pool. CPU offload applies to training components.
  Rollout weights and KV pages reside on the inference device.

## Scheduling

Choose a mode with `--mode`. A prompt group contains all sampled answers
for one prompt. Each update consumes exactly `--num-prompts` complete groups.

| Mode | When can training start? | Who waits for publication? |
| --- | --- | --- |
| `sync` (default) | After every group for the current round has returned. | All replicas enter the next rollout phase with the updated weights. |
| `semi-async` | Once a batch is ready, one extra group from the current sampling phase may finish during training. It enters the next batch. | The job drains that tail and refreshes the replicas before starting the next phase. |
| `async` | As soon as any replica returns a fresh-enough batch. Other replicas can keep generating through multiple updates. | The trainer publishes to the individual replica it is about to reuse. All trainer ranks and that replica participate. |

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
and blocks the participating trainer and rollout ranks until the transfer completes. Other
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
log-probability. Within a rollout minibatch, responses to one prompt share
its prefill. The sampler draws independent first tokens from the parent's
last-position distribution and decodes each branch with its own sequence ID.
A group split across minibatches prefills its prompt once in each minibatch.
A correct copy earns 1. Other tokens earn partial credit based
on their distance around the eight-token vocabulary. `copy_accuracy` counts
exact token matches.

The [objective](objective.py) normalizes rewards within each prompt group
and averages token losses within each response. By default two optimizer steps reuse
those behavior log-probabilities and advantages. The clipped surrogate uses
a default probability-ratio interval of [0.8, 1.2] and a sampled KL penalty
against the frozen initial policy. The algorithm
follows outcome-supervised GRPO in [DeepSeekMath §4.1](https://arxiv.org/html/2402.03300#S4.SS1).

The trainer prints its starting `trainer_version`, each prompt group's
`behavior_versions`, and the largest `policy_lag` per round.
`--rounds` counts accepted training batches. Rejected async results are
logged as `async_discard`. Which replica finishes first can vary between runs.
The initial and final evaluations use the same replica and seed.
`--save-weights` optionally exports the final canonical tensors under the
[shared export rules](../README.md#weight-exports). With this option,
rollout-only ranks wait for the export result after sampling stops.
To use the weights with the same model config,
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

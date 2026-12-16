# On-policy distillation

The student samples responses to prompts. A frozen teacher scores the sampled
tokens in one causal prefill, and the student takes one optimizer step before
sampling the next batch. The teacher and student can have different depths,
widths and context limits. Both must use the same tokenizer and token IDs.

## Run on CPU

Train a small teacher on the synthetic token corpus, then distill into a freshly
initialized student with a different seed.

```sh
python -m examples.training.train --steps 2 --out-dir runs/opd-teacher
python -m examples.opd.train --teacher-checkpoint runs/opd-teacher \
  --seed 27 --steps 3 --save-weights runs/opd/student.pt
```

`--teacher-checkpoint` accepts a [training run](../training/README.md),
a committed step directory from that run, or a [nanoGPT weight file](../model/nanogpt/README.md).
Training runs record the teacher geometry in their `config.json` and use a
checkpoint directory shared by all job ranks. For a
canonical weight file, pass `--teacher-model-config` with the model JSON.
An external RMSNorm nanoGPT checkpoint supplies its own `model_args`.
Select the student's geometry with `--student-model-config`. The default
is the shared [smoke model](../model/nanogpt/configs/smoke.json).

To put the teacher and student on separate GPUs, run

```sh
torchrun --standalone --nproc-per-node=2 -m examples.opd.train \
  --teacher-checkpoint runs/opd-teacher --device cuda --seed 27 --steps 3
```

With two ranks and default settings, rank 0 samples and trains the student and
rank 1 scores its actions. One process runs all three roles locally.
Each CUDA process binds its local device. Use `--device cpu` to run on Gloo.

## Configure the three roles

| Role | Settings | Supported layouts |
| --- | --- | --- |
| Student training | `training.parallel`, `training.offload`, `training.block_offload`, `training.optimizer_shard_size` | The [training session](../training/README.md) supports DP, TP, CP, joint TP × CP, SP, PP including virtual chunks, and MoE EP. CPU placement can be configured per component or per block. Streaming compute weights also requires CPU master weights. |
| Student sampling | `inference.parallel`, `opd.placement.rollout_ranks` | DP replicas with TP, dense forward PP, MoE EP or same-group TP + EP. Sampling uses the student's training dtype and committed version. |
| Frozen teacher | `opd.teacher_parallel`, `opd.teacher_dtype`, `opd.placement.teacher_ranks` | The same [inference layouts](../inference/README.md), independently sized. The teacher can reuse any student ranks or run on dedicated ranks. |

The student evaluates [optimizer rules and learning-rate groups](../training/configs/README.md#optimizer-rules-and-learning-rate-groups)
from the training section. Each update uses the current student version.
Teacher and sampling roles receive no optimizer state.

For example, [dp2-tp2.json](../configs/dp2-tp2.json) assigns training to
ranks 0–3 and sampling to ranks 4–7. Each role has two TP2 replicas. The
TP2 teacher shares ranks 0–1 with the trainer. From the repository root, run

```sh
torchrun --standalone --nproc-per-node=8 -m examples.opd.train \
  --config examples/configs/dp2-tp2.json --teacher-checkpoint runs/opd-teacher \
  --device cpu --seed 27 --steps 2
```

To use four devices for the same job, set `rollout_ranks` to `[0, 1, 2, 3]`
in that configuration and use `--nproc-per-node=4`. Student training and
sampling can use identical rank sets with different shard layouts, or disjoint
rank sets. A multi-rank trainer starts at rank 0 and uses consecutive ranks.
The union of all three roles must cover the job.

The trainer publishes version `v` before sampling. Across disjoint ranks
the [weight handoff](../../tierweave/orchestration/README.md) transfers shards
to each replica's target layout. On shared ranks the sampler can borrow a
single resident student's weight store, or assemble local inference shards
from the training weights. The teacher retains its own frozen weights across
updates. Training starts after teacher scoring, including on disjoint ranks.
Token IDs and FP32 action scores are assembled in prompt order on all ranks.

`--batch-size` and `opd.batch_size` set the global number of prompts per update.
By default it is `training.batch_size × training.parallel.dp × training.microbatches`
(two prompts on one rank). Each inference role divides the prompts across
its own replicas. Each sampling replica has its own reproducible RNG stream,
so changing the replica count can change the sampled batch. Each student
sampler sizes KV for its local rows and keeps the prompt through the last
decode of that version. The frozen teacher runs one `score_full` call on
each complete local batch with `num_pages=0`. It holds weights and forward
workspace and allocates zero persistent KV pages. The student trainer runs
its own forward to build the gradient path through the prompt.

Each step reports the sampled student version, updated version, surrogate loss
and sample mean of `log p_student − log p_teacher`. The last value estimates
reverse KL on student prefixes and can be negative on a finite batch.
`--save-weights` exports canonical student tensors for
[inference](../inference/README.md). The [shared export rules](../README.md#weight-exports)
protect the teacher checkpoint, role and model JSON files, and the prompt
dataset's `train.bin`, `val.bin` and `meta.json`. To sample prompts from prepared uint16
token files, pass `--data-dir` as in the training example. Prompt and response
lengths are fixed per run. Both models need context capacity for
`prompt_length + response_length - 1`.

## Objective

For a prompt of length `P` and response of length `R`, causal logit
`P - 1 + j` predicts response token `j`. The teacher scores these `R`
positions per row at the same temperature used for student sampling.
The prompt contributes context; only sampled response actions enter the loss.

For each sampled action, the detached advantage is
`log p_teacher(action | prefix) − log p_behavior(action | prefix)`.
The scalar objective is the mean of `−advantage × log p_student(action | prefix)`
over all response actions. Since the update uses the same version that produced
the actions, its expected gradient at each fixed prefix equals the gradient of
`KL(student || teacher)`. Sampling prefixes and actions does not participate
in backpropagation. The example uses zero student dropout so rollout and
training evaluate the same policy.
The per-token advantage follows the sampled reverse-KL formulation in
[Thinking Machines Lab's on-policy distillation write-up](https://thinkingmachines.ai/blog/on-policy-distillation/#loss-function-reverse-kl).

| File | Responsibility |
| --- | --- |
| [train.py](train.py) | Configuration, teacher checkpoint loading, prompt batches and optimizer steps |
| [roles.py](roles.py) | Validate rank placement and resolve the three parallel layouts |
| [workers.py](workers.py) | Publish student weights, run inference replicas and assemble actions and scores |
| [policy.py](policy.py) | Causal score alignment and the sampled reverse-KL objective on local training shards |

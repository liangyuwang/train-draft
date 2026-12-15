# LLM examples

The training, cached inference, GRPO, on-policy distillation and benchmarking
examples share a nanoGPT model family. Each workflow has its own launch command.

| Directory | What to run or change |
| --- | --- |
| [model/nanogpt/](model/nanogpt/README.md) | Define the RMSNorm decoder, choose model dimensions and interpret external nanoGPT weights |
| [benchmarking/](benchmarking/README.md) | Compare implementations and scheduling controls using editable experiments |
| [training/](training/README.md) | Prepare tokens, train with AdamW or Muon, evaluate and resume a run |
| [inference/](inference/README.md) | Load a compatible checkpoint, generate text, continue a session or serve requests over HTTP |
| [grpo/](grpo/README.md) | Sample grouped responses on rollout workers, update the policy and publish weights to the next rollout |
| [opd/](opd/README.md) | Sample from the current student, score its response tokens with a frozen teacher and update the student |

Run these commands from the repository root with Python 3.10+ and PyTorch 2.5+.

### Parallel configurations

[dp2-tp2.json](configs/dp2-tp2.json) defines two data replicas, each using
two tensor-parallel ranks, for both training and inference. Each standalone
entry point reads its own section. GRPO and OPD both train on four ranks and
sample on four others. OPD also places its frozen teacher on two of the trainer
ranks. Run the same JSON with the world size of the requested workflow.

| Workflow | Configurable parallelism and placement |
| --- | --- |
| Training | DP replicas, TP attention and FFN, CP and joint TP × CP attention, optional sequence-parallel TP, ordinary and virtual PP, MoE EP, optimizer sharding within parameter replica groups, global and per-block CPU offload |
| Inference | Independent serving replicas, TP, forward PP, MoE EP, same-group TP attention and EP experts, per-replica paged KV capacity |
| GRPO | A training layout, a rollout layout, rank assignment and policy-version handoff. Disjoint roles can run sync, semi-async or async. Colocated roles alternate sampling and updates synchronously. |
| OPD | The student trainer uses the training layout and offload policy. Student sampling and frozen teacher scoring each have their own inference layout. The student roles can share ranks or use disjoint ranks. |

Training uses `dp * pp * tp * cp` ranks. A stage partitions its existing
token lanes into EP groups. Standalone training, GRPO and OPD share
the same native attention implementation for joint TP and CP.
For inference, each replica uses one PP path or one TP/EP group. TP and EP
can share the same ranks. Cached CP, cached SP and stage-local TP/EP inside
inference PP require additional engine support. See the role guides above
for model, device and shape requirements.

```sh
torchrun --standalone --nproc-per-node=4 -m examples.training.train \
  --config examples/configs/dp2-tp2.json --steps 2 --out-dir runs/train-dp2-tp2

torchrun --standalone --nproc-per-node=8 -m examples.grpo.train \
  --config examples/configs/dp2-tp2.json --rounds 2

torchrun --standalone --nproc-per-node=8 -m examples.opd.train \
  --config examples/configs/dp2-tp2.json --teacher-checkpoint runs/train-dp2-tp2 --seed 27

torchrun --standalone --nproc-per-node=4 -m examples.inference.generate \
  --config examples/configs/dp2-tp2.json --checkpoint /path/to/model.pt \
  --tokenizer character --meta /path/to/meta.json --prompt a --prompt b
```

### Benchmarking

Use `--builtin` to [list GPT, optimizer and communication comparisons](benchmarking/README.md#run-the-built-in-comparisons).
Run communication cases with `--distributed` under `torchrun`.
Compare eager attention and SDPA in a nanoGPT forward and backward pass.
The [workload](benchmarking/workloads/nanogpt.py) reuses the
[smoke model](model/nanogpt/configs/smoke.json) and the [training data
generator](training/data.py). The prefix reuse experiment builds the
[generation engine](inference/generate.py) with the same model family.
See [defaults.json](benchmarking/defaults.json) for editable settings.

```sh
python scripts/benchmark.py list
python scripts/benchmark.py run --builtin --format text
python scripts/benchmark.py run --name nanogpt_training --format text
python scripts/benchmark.py run --name shared_prefix --format text
```

### Training

Run two CPU training steps on synthetic tokens.

```sh
python -m examples.training.train --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

### Inference

For a character-level RMSNorm nanoGPT checkpoint, use its matching vocabulary
and a prompt from that vocabulary. The [inference guide](inference/README.md)
also covers GPT-2 tokenization and HTTP serving.

```sh
python -m examples.inference.generate --checkpoint /path/to/model.pt \
  --tokenizer character --meta /path/to/meta.json --prompt 'a' --max-new-tokens 2
```

### GRPO

Run one trainer and two independent rollout replicas. Choose
`--mode sync`, `semi-async` or `async` to change when they wait for each other.

```sh
torchrun --standalone --nproc-per-node=3 -m examples.grpo.train \
  --device cpu --mode async --rollout-tp-size 1 --rounds 4
```

### On-policy distillation

Use the checkpoint from the training command above as a frozen teacher.
The student samples fresh responses at each step and trains on their token scores.

```sh
python -m examples.opd.train --teacher-checkpoint runs/nanogpt-smoke \
  --seed 27 --steps 2 --save-weights runs/opd/student.pt
```

### Weight exports

OPD and GRPO accept an optional `--save-weights PATH` (or `save_weights` in
the role's JSON settings). Omitting it skips the final export. The first
trainer writes a single mapping of canonical names to CPU tensors. Use the
same model configuration when loading it. The file contains no optimizer,
RNG or training progress state.

Choose a new file or a regular file with a single link. The
[output checks](outputs.py) reject symbolic links, including dangling links,
hard-linked files, and collisions with input files. They reserve run metadata
even if a step was saved but publishing `latest.json` failed. They protect
checkpoint step trees through directory links and reserve future step names
in runs with a `latest.json` pointer. A separate file such as
`run/student.pt` can still be replaced.

Each rank interprets relative input paths in its own working directory
and reports absolute paths to the writer. Both commands protect role and
model settings. OPD also protects the selected teacher's storage and
prepared token files. The writer checks the destination before training
and rechecks it after gathering the weights.

[Snapshot.save](weight_handoff.py) uses the existing
[atomic writer](../tierweave/training/checkpointing/filesystem.py). The
writer creates missing parent directories and flushes a temporary file in
the destination directory before replacing the final name. A failure before
replacement leaves the previous export intact. If syncing the directory
fails after replacement, the new file is complete but its durability is
unconfirmed. Live trainers and inference workers receive the export result.
Use a trusted directory with one writer, stable input paths and enough space
for both files during replacement. Process loss still requires the job's
timeout and restart policy.

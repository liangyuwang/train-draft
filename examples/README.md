# LLM examples

These examples use the same nanoGPT model family for language-model training,
cached inference, GRPO and on-policy distillation. Each workflow has its own launch command.

| Directory | What to run or change |
| --- | --- |
| [model/nanogpt/](model/nanogpt/README.md) | Define the RMSNorm decoder, choose model dimensions and interpret external nanoGPT weights |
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

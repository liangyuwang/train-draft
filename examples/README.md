# LLM examples

These examples use the same nanoGPT model for language-model training,
cached inference and online GRPO. Each workflow has its own launch command.

| Directory | What to run or change |
| --- | --- |
| [model/nanogpt/](model/nanogpt/README.md) | Define the RMSNorm decoder, choose model dimensions and interpret external nanoGPT weights |
| [training/](training/README.md) | Prepare tokens, train with AdamW or Muon, evaluate and resume a run |
| [inference/](inference/README.md) | Load a compatible checkpoint, generate text, continue a session or serve requests over HTTP |
| [grpo/](grpo/README.md) | Sample grouped responses on rollout workers, update the policy and publish weights to the next rollout |

Run these commands from the repository root with Python 3.10+ and PyTorch 2.5+.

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

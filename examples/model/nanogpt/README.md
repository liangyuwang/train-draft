# nanoGPT with RMSNorm

The [training](../../training/README.md), [inference](../../inference/README.md)
and [GRPO](../../grpo/README.md) examples import `NanoGPTConfig` and
`build_model` from `examples.model.nanogpt`. The model follows
[nanoGPT's decoder architecture](https://github.com/karpathy/nanoGPT/blob/master/model.py)
with RMSNorm in place of LayerNorm. It is built from
[TierWeave model components](../../../tierweave/modeling/README.md).

| File | Responsibility |
| --- | --- |
| [model.py](model.py) | Architecture, parameter initialization and the shared token/output embedding |
| [configs/](configs/README.md) | Model dimensions and other architectural settings |
| [checkpoint.py](checkpoint.py) | Read a known RMSNorm nanoGPT checkpoint into model configuration and canonical compute weights |

## Architecture

The model is learned token plus absolute-position embeddings, followed by
`n_layer` pre-norm residual blocks and a final RMSNorm/vocabulary projection.
Each block contains causal multi-head attention and a `4 * n_embd` GELU MLP.
Embedding, attention and residual dropout use the configured dropout probability;
projection biases are optional. The token table and vocabulary projection share
one parameter by default, including one accumulated gradient and optimizer state.
The training CLI accepts `--no-tie-weights` for a separate output table.

Linear and embedding weights start with standard deviation `0.02`. Attention output
and MLP down-projection weights use `0.02 / sqrt(2 * n_layer)`. Linear biases
start at zero and RMSNorm scales at one. The supplied recipes disable projection biases.

## Checkpoint format

`examples.model.nanogpt.checkpoint.read_checkpoint` reads the external
`model` and `model_args` format for this RMSNorm recipe. It maps the external
parameter names to TierWeave names and validates the shared embedding and
output table. Ordinary upstream LayerNorm checkpoints use different
normalization mathematics. See the [inference guide](../../inference/README.md)
for supported inputs and the [training guide](../../training/README.md) for
resuming a TierWeave training checkpoint.

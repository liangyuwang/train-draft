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
Set `num_experts` and `top_k` to replace the MLP with routed GELU experts.
The unsharded model and distributed EP use the same global expert names and
selected-top-k softmax. The [GPT-2-sized MoE configuration](configs/gpt2-moe.json)
keeps the 12-layer, 12-head, 768-wide decoder and routes each token to two of
four experts in every layer.

Import `build_local_moe` from [`tierweave.modeling.gpt.components.ffn`](../../../tierweave/modeling/gpt/components/ffn/README.md#compare-dense-and-routed-ffns)
to build the same routed layer from a `GPTConfig`. Choose a positive expert count and
`1 <= top_k <= num_experts`. The default expert factory builds a GELU MLP.
An optional `expert_factory` receives the same config and must return a fresh
module preserving the hidden width for each expert, including empty token
batches. The [MoE benchmarks](../../../docs/benchmarking.md#compare-local-moe-and-gated-deltanet)
use this routing implementation for both GELU and SwiGLU.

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
normalization mathematics. For a canonical tensor dictionary such as GRPO's
`--save-weights` export, pass its model JSON with `--model-config`.
The reader validates every unique parameter against that architecture, including
untied output heads and expert weights. See the [inference guide](../../inference/README.md)
for supported inputs and the [training guide](../../training/README.md) for
resuming a TierWeave training checkpoint.

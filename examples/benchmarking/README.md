# Benchmark the nanoGPT examples

Start with the same [nanoGPT model](../model/nanogpt/README.md) used by
[training](../training/README.md) and [generation](../inference/README.md).
Use Python 3.10+ from the repository root. Listing works without PyTorch.
Running the bundled workloads requires PyTorch.

```sh
python scripts/benchmark.py list
python scripts/benchmark.py run --name nanogpt_training --format text
python scripts/benchmark.py run --name shared_prefix --format text
```

| Experiment | Measured work | What stays fixed |
| --- | --- | --- |
| `nanogpt_training` | Compare eager and SDPA attention through one forward pass, mean next-token cross entropy and backward | [Smoke configuration](../model/nanogpt/configs/smoke.json), initial state, tied token and output weights, [synthetic microbatch](../training/data.py) and [loss](../training/session.py) |
| `shared_prefix` | Compare a batch of independent prefills with one prefill plus explicit KV forks, followed by fixed decode steps | Same model family, [generation engine](../inference/generate.py), prompt, continuations and page budget. The context length equals prompt length plus decode steps. |

The [nanoGPT workload](workloads/nanogpt.py) uses random initialization and
synthetic tokens. No checkpoint or tokenizer is required. It checks logits,
loss and every unique parameter gradient for training. The [prefix workload](workloads/inference.py)
also checks full-context eager logits and physical KV page counts. These
measurements exclude the optimizer update and the HTTP serving layer.

## Edit one experiment

[defaults.json](defaults.json) contains 14 experiments. Omit `--name`
to run all 15 comparisons. Use `--override` to change fields of one experiment
without editing the file. An override replaces a sweep's value list in full.

```sh
python scripts/benchmark.py run --name nanogpt_training --override '{"parameters":{"batch_size":2}}' --format text
python scripts/benchmark.py run --name weight_prefetch --override '{"variable":{"engine.prefetch_depth":[1,3]}}' --format text
python scripts/benchmark.py run --name shared_prefix --override '{"parameters":{"prompt_length":31}}' --format text
python scripts/benchmark.py run --name dense_ffn_swiglu --override '{"parameters":{"intermediate_size":192,"bias":false}}' --format text
python scripts/benchmark.py run --name lm_head_training --override '{"parameters":{"mode":"decode","sequence_length":1,"vocab_size":257}}' --format text
python scripts/benchmark.py run --name transformer_block_training --override '{"parameters":{"activation":"swiglu"}}' --format text
```

Previously, individual experiments lived under the production package.
Keep the experiment name when migrating an old command. For instance,
`python scripts/benchmark.py run --name weight_prefetch` uses the new defaults.
The old `official --target` command has been retired. Teams that maintain
an evaluation policy can pin their own manifest, registry, seeds and checks
outside this project.

To try several edits together, copy the defaults and pass your file to
`list` or `run` as a positional argument. Both commands check the entire
file. The JSON report records the selected configuration, environment,
individual timings and diagnostics. Each comparison gets a fresh baseline.
Use the same hardware and software stack when interpreting speedups.

## Understand the smaller workloads

| Experiments | What they isolate |
| --- | --- |
| `rms_norm_training`, `causal_attention_training` | Individual operations from the model, including backpropagation against independent formulas |
| `embedding_training` | Token and learned position lookup, including both table gradients |
| `dense_ffn_gelu`, `dense_ffn_swiglu` | Local projections and activation, comparing implementations of each FFN separately |
| `lm_head_training` | Untied, bias-free projection to the full vocabulary before loss or sampling |
| `transformer_block_training` | Eager versus SDPA in one complete pre-norm block with a fixed FFN and both residual paths |
| `gradient_storage` | FP32 and BF16 gradient accumulation and rounding |
| `weight_prefetch`, `gradient_transfer`, `optimizer_window` | Scheduling in a small untied GPT with an AdamW update. Prefetch compares depths 2 and 4 separately with depth 1. |
| `linear_weights` | Weight offload in a single linear layer with an AdamW update |

The embedding, dense FFN and head experiments time a functional PyTorch
baseline and discover registered implementations of the same operation.
Set `mode` to `training` for forward and backward, or to `prefill` or
`decode` for forward only. Decode requires `sequence_length` of 1.
The [workload guides](../../docs/benchmarking.md#workload-guides) cover each
timing boundary. CPU offload measurements cannot predict device transfer times.

## Use the public framework

```python
from examples.benchmarking.catalog import DEFAULTS, build_registry
from tierweave.benchmarking import run_manifest

result = run_manifest(DEFAULTS, registry=build_registry(), name="nanogpt_training",
                      overrides={"parameters": {"batch_size": 2}},
                      seeds=(2026, 1729), verify_timed=True)
print(result.format_text())
```

The [catalog](catalog.py) supplies the example bindings and discovers
implementations through the component registry. The training cases use
registered option constraints and effect descriptions. To run a different
suite, [build a registry](../../tierweave/benchmarking/README.md) in your own
project. Neither the package nor the examples impose an official scoring policy.

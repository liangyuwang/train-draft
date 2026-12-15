# TierWeave

TierWeave's PyTorch training and inference engines share a heterogeneous
execution runtime. They provide explicit parameter ownership, bounded offload
and dependency-driven execution with replaceable model components.
The [design philosophy](docs/development/design.md#design-philosophy) guides
how these pieces fit together across the LLM stack.

The current implementation supports resident/streamed weights, configurable
optimizer sharding, CPU/GPU state placement, recompute/retain, ordinary and
virtual pipeline schedules, and declared fused compute/communication backends.
The reference GPT organizes attention, FFN, RMSNorm, embeddings and output heads
by mathematical family. Initial inference supports paged KV state, chunked
prefill, incremental decode and in-process concurrent serving with retained
multi-turn sessions.

## Read by task

| Task | Start here |
| --- | --- |
| Understand the architecture or find a design document | [Documentation index](docs/README.md) |
| Locate a package or source file | [TierWeave source map](tierweave/README.md) |
| Build a model, choose a kernel or add a component | [Modeling README](tierweave/modeling/README.md) |
| Compare implementations or model a task graph's timing | [Benchmarking API](tierweave/benchmarking/README.md) and [benchmark examples](examples/benchmarking/README.md) |
| Work on graph execution, memory, streams or communication | [Runtime README](tierweave/runtime/README.md) |
| Plan a tensor redistribution or load compute weights across layouts | [Resharding README](tierweave/resharding/README.md) |
| Publish live training weights to a separate inference group | [Weight handoff](tierweave/orchestration/README.md) |
| Run or change training, placement, optimizer state or scheduling | [Training README](tierweave/training/README.md) |
| Run cached generation or concurrent in-process serving | [Inference guide](docs/inference_design.md) |
| Run LLM training, inference, GRPO or on-policy distillation | [LLM examples](examples/README.md) |
| Make a change and understand development requirements | [Development guide](docs/development/README.md) |

Each package README points to its source files and detailed contracts. Shared
layer ownership and imports are documented in [package structure](docs/package_structure.md).

## Quick start

Python 3.10+ is the package target. Use an existing environment with PyTorch 2.5+
for the model training examples. Optional kernel dependencies are documented
in the [modeling guide](tierweave/modeling/README.md#optional-backends-and-evidence).
Run commands from the repository root:

```sh
python -m examples.training.train --device cpu --steps 2 --out-dir runs/nanogpt-smoke
```

The [examples](examples/README.md) use one [RMSNorm nanoGPT model](examples/model/nanogpt/README.md)
for [training and checkpoint resume](examples/training/README.md),
[cached inference and serving](examples/inference/README.md),
[online GRPO with disjoint or colocated workers](examples/grpo/README.md) and
[on-policy distillation with a frozen teacher](examples/opd/README.md).
The [parallel configuration guide](examples/README.md#parallel-configurations)
shows the same DP and TP layout used through all four entry points.
See the [validation guide](docs/validation.md) for measured coverage.

## Development

Start with the [development guide](docs/development/README.md) and the README
for the package being changed. They describe implementation ownership,
preparation and cache rules, lifecycle guards and appropriate verification.

Source structure can be checked without importing the framework or installing
training dependencies:

```sh
python3 scripts/check_structure.py
```

See [validation requirements](docs/development/README.md#validation) for runtime
tests and performance evidence, and the [documentation index](docs/README.md)
for feature-specific behavior and future designs.

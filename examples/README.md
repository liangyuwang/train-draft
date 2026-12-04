# Examples

Run these modules from the repository root with an existing compatible Python
interpreter. Training examples require an already provisioned PyTorch runtime;
CUDA examples also require the selected GPU and backend dependencies. These
commands do not install packages or create environments. Metadata examples
inspect declarations and plans without allocating model tensors or launching
training. Synthetic planning costs are inputs, not measured performance.

| Task | Entry point | Runtime or guide |
| --- | --- | --- |
| Inspect component modes, precision and dependencies | [list_components.py](list_components.py) | Metadata; [component guide](../docs/component_backends.md) |
| Inspect configuration, capabilities and plan previews | [inspect_configuration.py](inspect_configuration.py) | Metadata; [public interfaces](../docs/public_interfaces.md) |
| Explore stage placement with synthetic profiles | [plan.py](plan.py) | Metadata; [planning](../docs/planning.md) |
| Inspect bucket ownership and physical offsets | [inspect_bucket_layout.py](inspect_bucket_layout.py) | Metadata; [bucket layout](../docs/bucket_layout.md) |
| Separate module participants from parameter replicas | [inspect_module_groups.py](inspect_module_groups.py) | Metadata; [parallel contracts](../docs/parallel_contracts.md) |
| Plan and certify virtual pipeline chunks | [inspect_virtual_pipeline.py](inspect_virtual_pipeline.py) | Metadata; [pipeline guide](../docs/pipeline.md) |
| Describe fused task contracts | [inspect_fused.py](inspect_fused.py) | Metadata; [fused operations](../docs/fused_operations.md) |
| Train a small repeated-weight model | [train_toy.py](train_toy.py) | CPU or CUDA; [integrated training](../docs/integrated_training.md) |
| Vary step controls and periodically skip optimizer updates | [train_step_behavior.py](train_step_behavior.py) | CPU or CUDA; [step-dependent behavior](../docs/step_behavior.md) |
| Train the reference GPT | [train_gpt.py](train_gpt.py) | CPU or CUDA; [GPT guide](../docs/gpt.md) |
| Compose custom blocks and cross-layer data flow | [compose_gpt.py](compose_gpt.py) | PyTorch forward/backward; [GPT guide](../docs/gpt.md) |
| Train dense DP with bucket optimizer owners | [train_distributed.py](train_distributed.py) | CPU/Gloo or CUDA/NCCL; [optimizer sharding](../docs/optimizer_sharding.md) |
| Exercise the low-level pipeline builder | [train_pipeline.py](train_pipeline.py) | CPU/Gloo or CUDA/NCCL; [pipeline guide](../docs/pipeline.md) |
| Combine PP, DP, placement and offload | [train_pipeline_offload.py](train_pipeline_offload.py) | CPU/Gloo or CUDA/NCCL; [CPU offload](../docs/cpu_offload.md) |
| Train explicitly sharded EP/CP modules | [train_parallel_modules.py](train_parallel_modules.py) | CPU or CUDA; [module parallelism](../docs/module_parallelism.md) |
| Train attention TP with SP and complete EP experts | [train_tensor_parallel.py](train_tensor_parallel.py) | CPU/Gloo or CUDA/NCCL; `--tp-backend native\|torch`; `--optimizer muon` defaults to [head units](../docs/optimizers.md#independent-matrix-units-and-per-head-muon), with `--muon-unit whole` available |
| Compare SonicMoE component execution paths | [profile_sonic_moe.py](profile_sonic_moe.py) | Existing CUDA/SonicMoE runtime; [component guide](../docs/component_backends.md) |

[toy_model.py](toy_model.py) supplies the shared toy model and block fixtures.
Use each CLI's `--help` for its supported options; inspect the source for
examples without an argument parser.

Start with metadata listing and planning:

```sh
python -m examples.list_components --mode training
python -m examples.list_components --kind norm --json
python -m examples.list_components --mode training --input-dtype bfloat16 --output-dtype bfloat16
python -m examples.inspect_configuration schema
python -m examples.inspect_configuration preview
python -m examples.plan
python -m examples.inspect_virtual_pipeline
```

For CPU model execution in an existing PyTorch environment:

```sh
python -m examples.train_toy --device cpu --residency mixed
python -m examples.train_step_behavior --device cpu --steps 6 --skip-every 3
python -m examples.train_gpt --device cpu --residency streamed
python -m examples.compose_gpt
```

For GPU resident, streamed and mixed weight policies, with optional traces:

```sh
python -m examples.train_toy --device cuda --residency resident --dtype bfloat16
python -m examples.train_toy --device cuda --residency streamed --dtype bfloat16
python -m examples.train_toy --device cuda --residency mixed --trace trace.json
python -m examples.train_toy --device cuda --residency mixed --profile-runtime --trace runtime-trace.json
```

`--trace` writes the last step's host-observed Chrome trace. `--profile-runtime`
adds runtime instrumentation; see [runtime profiling](../docs/runtime_profiling.md)
for timing interpretation. The SonicMoE profiler compares standalone and planned
component paths, including retain/recompute; it does not run a complete model,
optimizer or distributed MoE training step.

For two local GPU workers, choose dense DP or two pipeline stages:

```sh
torchrun --standalone --nproc-per-node=2 -m examples.train_distributed --gpus-per-node 2
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline_offload \
  --pp 2 --gpus-per-node 2 --residency resident,streamed
```

`--gpus-per-node` records workers per physical host independently of PP degree.
For a CPU/Gloo pipeline or module-parallel example:

```sh
torchrun --standalone --nproc-per-node=2 -m examples.train_pipeline --device cpu --verify
torchrun --standalone --nproc-per-node=2 -m examples.train_parallel_modules --device cpu --strategy both
torchrun --standalone --nproc-per-node=2 -m examples.train_tensor_parallel --device cpu --steps 2
torchrun --standalone --nproc-per-node=2 -m examples.train_tensor_parallel --device cpu --tp-backend torch --optimizer muon --steps 2
torchrun --standalone --nproc-per-node=2 -m examples.train_tensor_parallel --device cpu --optimizer muon --muon-unit whole --steps 2
```

These commands describe available entry points, not completed validation runs
or throughput guarantees. Read [validation boundaries](../docs/validation.md)
for recorded evidence and [development guidance](../docs/development/README.md)
for source checks, tests and contribution rules.

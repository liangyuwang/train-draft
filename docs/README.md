# Documentation

Choose the task below, then follow the relevant package source map. Package
READMEs locate code; feature documents explain its contracts; the
[development guide](development/README.md) defines development standards.

## Starting points

| Need | Read |
| --- | --- |
| Understand TierWeave's six design principles | [Design philosophy](development/design.md#design-philosophy) |
| Follow a proposed change across the framework | [Agent Native change analysis](development/change_impact.md), [reuse conditions](development/change_impact.md#what-makes-reuse-valid) and [failure cases](development/change_impact.md#development-order-and-failure-cases) |
| Understand execution, ownership and data flow | [Architecture](architecture.md) |
| Locate a layer or check allowed dependencies | [Package structure](package_structure.md) |
| Locate CUDA/NCCL assumptions and checkpoint migration boundaries | [CUDA dependency map](cuda_dependencies.md) |
| Change code, add a cache or validate a fast path | [Development guide](development/README.md) |
| Review abstraction boundaries, safe optimizations or delivery practices | [Design rules](development/design.md), [optimization rules](development/optimization.md), [workflow](development/workflow.md) |
| Find model/component implementation files | [Modeling source map](../tierweave/modeling/README.md) |
| Find executor, memory and communication files | [Runtime source map](../tierweave/runtime/README.md) |
| Find training lifecycle, state, planner and adapter files | [Training source map](../tierweave/training/README.md) |
| Load compute weights, run cached inference, serving or agent turns | [Inference and KV ownership](inference_design.md) |
| Plan inference policy, cache, routing and rollout work | [Proposed inference development stages](inference_design.md#proposed-inference-development-stages) |
| Run LLM training, inference or GRPO | [LLM examples](../examples/README.md) |

## Models and backend integration

| Topic | Contract or guide |
| --- | --- |
| GPT composition and component replacement | [Reference GPT](gpt.md) |
| Adding operators or modules | [Development rule](development/design.md#register-extensions-with-their-owners), [MoE and Attention examples](component_backends.md#when-a-registration-needs-companion-changes) and [communication group checklist](component_backends.md#trace-a-components-communication-groups) |
| Kernel catalogue, dependencies, modes and capability declarations | [Component backends](component_backends.md) |
| Logical parameters, physical packing and gradient interpretation | [Parameter layouts](parameter_layouts.md) |
| Proposed checks for distributed values and gradients | [Lessons from `spmd_types`](distributed_tensor_semantics.md), [TP/SP and MoE examples](distributed_tensor_semantics.md#two-cases-that-distinguish-the-checks) |
| Storage, computation and communication precision | [Precision](precision.md) |
| Expert/context parallel computation and backend adapters | [Module parallelism](module_parallelism.md) |
| Fused operation launch, completion and resource obligations | [Fused operations](fused_operations.md) |
| Declared native graph capability and prepared CUDA replay | [Native computation graphs](native_graphs.md) |

## Training, placement and memory

| Topic | Contract or guide |
| --- | --- |
| Complete training step and integration boundaries | [Integrated training](integrated_training.md) |
| Plan changes to modules, scheduling, recovery and weight delivery | [Training lifecycle proposal](integrated_training.md#proposed-changes-across-the-training-lifecycle) and [sharding cases](training_sharding.md#change-impact-cases) |
| Plan tensor copies across layouts | [Resharding](../tierweave/resharding/README.md) |
| Durable checkpoints, named-state resume and optimizer-aware resharding | [Checkpointing](checkpointing.md) |
| Phase admission and reusable execution templates | [Scheduling](scheduling.md) |
| Periodic algorithm controls and explicit no-update steps | [Step-dependent behavior](step_behavior.md) |
| Recompute, retain and saved-state budgets | [Activation policy](activation_policy.md) |
| Gradient, master and optimizer-state placement | [CPU offload](cpu_offload.md) |
| Proposed SSD tier, cold-state priorities and checkpoint boundary | [SSD offload design](ssd_offload.md) (not implemented) |
| Whole-parameter buckets and arena allocation | [Bucket layout](bucket_layout.md) |
| Configurable ZeRO-1 ownership groups | [Optimizer sharding](optimizer_sharding.md) |
| Proposed DP, ZeRO-1, FSDP, HSDP and optimizer refactor | [Architecture and migration](training_sharding.md), [parallel combinations](training_sharding.md#composition-checks) and [development sequence](training_sharding.md#development-sequence-and-acceptance-cases) |
| Planning and validation at large DP sizes | [Sharding and capacity](training_sharding.md#shard-groups-replicas-and-capacity), [certification costs](training_sharding.md#scalability-of-planning-and-certification) and [proposed test matrix](training_sharding.md#scalability-work-and-test-matrix) |
| Optimizer algorithms and extension contracts | [Optimizers](optimizers.md) |
| Profile-based partitioning and placement | [Planning](planning.md) |
| Ordinary/virtual pipeline composition and transfers | [Pipeline](pipeline.md) |
| Module participants, replicas and pipeline paths | [Parallel contracts](parallel_contracts.md) |
| CPU sharing domains, physical resources and transfer paths | [Resource topology](resource_topology.md) |

## Communication, inspection and validation

| Topic | Contract or guide |
| --- | --- |
| Registered communication operations, backends and applicability | [Communication operations](communication_operations.md) |
| Independent queues and negotiated fallback | [Communication concurrency](communication_concurrency.md) |
| Planned collective batching and completion boundaries | [Collective coalescing](collective_coalescing.md) |
| Configuration registry, declared capabilities and plan previews | [Public interfaces](public_interfaces.md) |
| CPU intervals, transfer-lane timing and traces | [Runtime profiling](runtime_profiling.md) |
| Change experiment settings or inspect reference calculations | [Benchmark examples](../examples/benchmarking/README.md) |
| Run comparisons, score results or supply measured graph costs | [Benchmarking](../tierweave/benchmarking/README.md) |
| Inspect benchmark coverage, evidence types and remaining gaps | [Benchmark coverage](benchmarking.md) |
| Separate exploratory results from independent acceptance | [Benchmark Native development plan](benchmarking.md#benchmark-native-development-plan) |
| Executed checks, numerical coverage and performance limits | [Validation record](validation.md) |

Capability declarations describe supported contracts; validation records describe
observed evidence for a specific environment. Keep the distinction when selecting
an optional backend or interpreting a performance result.

The inference guide covers [retained sessions](inference_design.md#retained-sessions-for-agent-turns)
and the proposed [prefix sharing, batching and KV offload for multi-agent inference and rollout](inference_design.md#multi-agent-inference-large-batches-and-rollout).

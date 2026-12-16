# Communication backends

This directory adapts external communication APIs and records their transport
capabilities. Start with the [communication source map](../README.md) for
selection and binding, or [collectives](../collectives/README.md) for executable
operations.

| File | Responsibility and entry points |
| --- | --- |
| [torch_distributed.py](torch_distributed.py) | Builtin backend declarations, `describe_group_backend`, `default_group_backend`, `group_device`, endpoint and process-group device binding, explicit availability checks and native group creation/destruction |
| [deep_ep.py](deep_ep.py) | Borrowed EPBuffer validation, group and capacity binding, native dispatch and combine |
| [coalescing.py](coalescing.py) | PyTorch collective manager access, batch launch and aggregate Work completion |
| [nccl.py](nccl.py) | `CommunicationCapability`, `prepare_nccl_environment`, and loaded-library/group-hook checks for NCCL ordering and coalescing |

The provider is the integration API (`torch.distributed`); NCCL and Gloo are
transports selected through it. A collective implementation is a separate
executable registration. The builtin transport table currently pairs NCCL with
CUDA and Gloo with CPU. Adding metadata alone does not implement another backend.

`describe_group_backend` and `default_group_backend` inspect inert metadata
without importing Torch or probing hardware. `group_device` resolves placement
at construction; CPU placement does not query CUDA, and the helper never changes
the selected device. `validate_group_backend` and `probe_backend` perform explicit
availability checks. Declarations and availability do not establish throughput.

Callers own distributed initialization, consistent group creation order, borrowed
handles and their lifetime. The native create/destroy helpers do not supply that
coordination. Runtime's [ProcessGroups](../../runtime/distributed.py) owns the
integrated lifecycle; [binding.py](../binding.py) validates observed group
metadata and prepares operation selections.

Overlapping checks share CUDA availability and NCCL version only within a
single local admission. Preflight ends before rank agreement. Execution takes
fresh readings and rechecks group routes, manager identity and environment.

NCCL initialization evidence must be prepared before communicator initialization.
It describes whether independent queues can be submitted safely, not whether
they execute concurrently on hardware. Coalescing checks inspect loaded versions
and native interfaces; batching policy and completion remain with the compiler
and runtime. Do not move those scheduling decisions into transport adapters.

See [communication concurrency](../../../docs/communication_concurrency.md),
[collective coalescing](../../../docs/collective_coalescing.md) and the
[CUDA dependency map](../../../docs/cuda_dependencies.md) for the integration
contracts. Dependencies are supplied by the execution environment, not installed
or vendored by these adapters.

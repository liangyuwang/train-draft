# Feed-forward components

Dense MLP and routed MoE share this functional directory and the `mlp` selection
slot. The [component source map](../README.md) explains registration and layout
contracts; each file's opening index identifies its implementations.

| File | Main entries and responsibility |
| --- | --- |
| [dense.py](dense.py) | `gelu_mlp`, `swiglu_mlp`, `liger_swiglu_mlp`; dense projections with activation or gating |
| [moe.py](moe.py) | `build_expert_parallel_moe`, `build_scattermoe`, `build_sonicmoe`, `build_deep_ep_deepgemm_moe`, `build_flash_comm_moe`; routing, expert computation and combine |
| [__init__.py](__init__.py) | Dense and MoE factory exports |

Dense backend comparisons require matching activation, gating, widths, bias and
parameters. MoE additionally requires matching top-k routing, expert definitions
and global expert identities. The routing family applies softmax to selected
top-k logits and sums weighted expert outputs; it does not add an auxiliary
loss or drop tokens.

Local grouped-compute implementations and EP implementations have different
communication requirements. Consult their registrations before comparing them.
Caller-owned groups and external buffers remain explicit. Expert packs describe
physical weight views while preserving logical optimizer parameters; planned
training binds those views, while standalone paths may pack weights.

Compute/communication fusion stays inside the complete MoE implementation.
See [component backends](../../../../../docs/component_backends.md),
[parameter layouts](../../../../../docs/parameter_layouts.md), and
[module parallelism](../../../../../docs/module_parallelism.md) for capabilities,
storage contracts and the corresponding training adapters.

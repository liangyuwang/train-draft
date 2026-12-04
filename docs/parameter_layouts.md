# Physical parameter layouts

`ParameterLayoutContract` is the common parameter-layout specification for
every component. It covers every parameter with either a
`DirectParameterLayout` (one contiguous logical tensor) or a `ParameterPack`
(complete logical parameters sharing contiguous storage, with a reshape and
optional compute-view permutation). Parameter names, optimizer matrix shapes, replica
groups and individual optimizer ownership remain logical properties. No extra
persistent packed weight or gradient copy is created.

Navigation:

| Responsibility | Implementation |
| --- | --- |
| Immutable declarations and call-scoped views | [core/parameter_layout.py](../tierweave/core/parameter_layout.py) |
| Global tensor regions and local TP shards | [core/parameter_sharding.py](../tierweave/core/parameter_sharding.py) |
| Module declarations to store keys | [adapters/layouts.py](../tierweave/training/adapters/layouts.py) |
| Bucket ordering and arena validation | [planning/buckets.py](../tierweave/training/planning/buckets.py), [state/layout.py](../tierweave/training/state/layout.py) |
| Physical views, staging and copies | [runtime/parameter_layout.py](../tierweave/runtime/parameter_layout.py), [runtime/weights.py](../tierweave/runtime/weights.py) |
| Physical autograd leaves and logical gradients | [adapters/functional.py](../tierweave/training/adapters/functional.py) |
| Device and CPU gradient accumulation | [state/gradients.py](../tierweave/training/state/gradients.py) |

## Declare and plan

All 23 builtins explicitly declare their layout in the registry and on each
constructed module. Ordinary direct components participate in the same checks;
they do not create artificial packs or change the planner's parameter ordering.

| Components | Default layout |
| --- | --- |
| Position-aware learned embeddings, linear head, all three RMSNorm implementations | Direct |
| SDPA, eager, FlashAttention-2/4, native CP, TE CP, native/PyTorch TP/SP | Direct local QKV/projection parameters |
| Reference and FLA Gated DeltaNet | Direct projections, decay/beta parameters and output norm |
| GELU, SwiGLU, Liger SwiGLU, native EP with default experts | Direct |
| ScatterMoE, SonicMoE, DeepEP + DeepGEMM, FlashComm | Packed experts plus direct router |

The catalogue's `parameter_layout_kind` is `direct`, `packed` or `unknown`, with
a versioned `parameter_layout_recipe` for known layouts. It describes the
default factory, without importing Torch or optional kernels. A concrete
contract resolves dimensions, expert IDs and optional biases. Its `direct`
and `packs` entries must cover every parameter name exactly once, with the
declared local shape. A separate sharding contract describes global regions for
TP parameters; a contiguous local tensor need not be a complete global matrix.
An empty contract explicitly describes a parameter-free
module; a missing contract or `None` means unknown. Custom native-EP expert
factories remain unknown rather than inheriting the default expert recipe.

### Distributed regions

`ParameterShard(key, global_shape, axis, ranges)` describes a local parameter as
the concatenation of ordered intervals along a global axis. Fused QKV uses
three row intervals; O uses one column interval. `axis=None` describes a complete
replica. `gradient_reduction="sum"` marks distinct local contributions from SP;
it declares a requirement and does not insert a gradient hook or communication.

`ParameterShardingContract(group, rank, parameters)` binds these records to a
group-local rank and covers every parameter of the declaring module.
`collect_parameter_sharding(model)` returns full model paths mapped to
`(contract, shard)` pairs. Declarations are immutable and guarded by functional
adapters, including phase changes and cached execution. Unknown modules receive
no inferred distribution. Store keys and actual replica groups remain explicit.

The [complete-unit optimizer task path](optimizers.md#tp-task-execution) binds
these regions to logical model paths and actual storage owners. Local AdamW can
update declared TP shards. Matrix/reduction-phase optimizers require a matching
task plan that reconstructs the complete unit; without it the adapter rejects
the shard. A storage shard never silently becomes a Muon matrix. See
[TP/SP modeling and training](module_parallelism.md#attention-tp-with-default-sp).

An author can declare the ordinary contiguous parameters explicitly at the end
of a factory, preserving the original module type and parameter initialization:

```python
from tierweave.core import declare_parameter_layout, get_parameter_layout_contract

return declare_parameter_layout(module, "my_projection.direct.v1")
# get_parameter_layout_contract(module) reads the immutable instance contract.
```

This helper records remaining parameters as direct only because the author
explicitly chose that requirement. It does not infer backend support from
current tensors. A custom module may instead implement
`parameter_layout_contract()` returning `ParameterLayoutContract` or `None`.
`GPTBuilder` checks completeness and consistency with registered kind/recipe;
an explicitly unknown customized instance is permitted. Unregistered custom
modules remain usable with unknown layout and gain no inferred guarantees.

For packed storage, `ParameterPack` contains ordered `ParameterRegion`s covering
the allocation, a canonical shape, optional compute permutation and base byte
alignment. `ParameterPack.from_shapes` computes member offsets:

```python
from tierweave.core import ParameterPack, declare_parameter_layout, get_parameter_view

# Inside a module with two complete [I, H] weights:
def parameter_layouts(self):
    return (ParameterPack.from_shapes(
        "gate_up", (("gate.weight", (self.I, self.H)),
                    ("up.weight", (self.I, self.H))),
        (2 * self.I, self.H),
    ),)

# At the end of the factory: declare packs and all remaining direct parameters.
module = MyProjection(...)
return declare_parameter_layout(module, "my_projection.packed.v1",
                                packs=module.parameter_layouts())

# Inside forward, use the connected compute view when the lease declares it:
weight = get_parameter_view(self, "gate_up")
# None means ordinary standalone execution; use the module's differentiable
# packing/reference implementation. Never cache this tensor on the module.
```

The contract itself imports no PyTorch or optional backend. Runtime code contains
no backend name dispatch. The earlier pack-only `parameter_layouts()` hook stays
supported for custom modules, but alone does not claim complete parameter coverage.
If both known forms exist, their packs must agree. An explicitly unknown complete
contract suppresses that module's legacy hook; only absence of the complete
declaration permits legacy pack-only compatibility. Known children of an unknown
wrapper may still provide their own declarations without making the wrapper known.

Enable layouts **before allocating the store**:

```python
from tierweave.training.adapters import gpt_invocations, collect_parameter_layouts
from tierweave.training import ParameterStore
from tierweave.training.planning import plan_bucket_layout

calls = gpt_invocations(model)  # Supply the dedicated invocation factory for EP.
plan = plan_bucket_layout(
    parameter_specs_for_planning, replica_groups,
    rank_stages=rank_stages, bucket_target_bytes=bucket_target_bytes,
    parameter_layouts=collect_parameter_layouts(calls),
)
store = ParameterStore.from_plan(
    plan, parameter_specs, initial_cpu_values, device=device, rank=rank,
    communicator=communicator,
)
# Construct TrainingEngine(store, calls, executor, ...) with the same plan.
```

The planner still requires the complete global parameter registry in a
distributed run. Supply corresponding global layout declarations too;
`collect_parameter_layouts` deduplicates repeated invocations but performs no
distributed discovery. Each rank's store installs only its local complete packs.
Existing plans without `parameter_layouts` and ordinary module execution retain
their original packing path. Registering independent tensors in a legacy store
does not silently rearrange live storage.

## Storage, differentiation and updates

The planner orders pack members before forming DP buckets. A pack can span
multiple buckets and optimizer owners, while every bucket remains contiguous.
All pack members must have the same placement domain and readiness boundary.
The plan validates the realized backing, gradient and resident-weight spans;
master weights and optimizer state keep their separate matrix units. This
preserves Muon updates rather than treating a concatenated projection as one
larger optimization matrix.

Resident leases expose existing arena views. Streamed and retained staging
allocate a single span per pack and transfer that span, then expose logical
views. Allocated tensor bytes and admission budgets count each parameter
element once and include any alignment gaps in typed transfer slots.
Publication and checkpoint restore update the same logical views in place;
the existing reader/version rules protect all packed readers. A runtime
checkpoint still requires its matching storage plan; model parameter names
and logical shapes remain unchanged.

`FunctionalBlock` creates one leaf per physical pack and derives logical
parameter views from it. The backend receives its autograd-connected compute
view only within that functional call. Backward differentiates physical leaves
and ungrouped parameters, never both a packed leaf and its logical views.
Retain holds the original graph and lease; recompute constructs fresh leaves
from the lease of the original version. There is no cross-call tensor cache.

The adapter snapshots complete declarations, including known-empty and unknown
modules. Direct parameters are checked for their declared shape and contiguous
layout when injected from a lease, without conversions or allocations. Declared
layouts cannot change after adapter construction. A packed parent's logical
views may satisfy nested direct declarations; a complete parent declaration
cannot silently hide a child's packed requirement. Such overlapping nested
packed declarations require explicit composition support and are rejected.
Compatible tied direct aliases still refer to the same logical/physical leaf.

The gradient sink accepts one canonical packed contribution. Compatible device
gradients use one `add_` per family, including BF16/FP16 contributions into FP32
storage without a separate cast buffer. CPU offload transfers packed spans in
their produced dtype and accumulates under the original shared-arena lock and
epoch. Legacy sinks receive individual logical views instead. A noncontiguous
canonical gradient is materialized once per family before submission.

## Supported boundaries

The initial contract supports complete contiguous members, reshape and axis
permutation. It rejects overlapping packs, duplicated tied members, mixed
placement/dtype/readiness, partial invocation or retained-cache membership,
and changed declarations after adapter construction. Shared aliases may still
refer to one member; repeated invocations of the same pack share its declaration.
Changing phase cannot reinterpret an allocated pack or split its consumers.

The specification covers parameter storage and its gradient mapping. It does
not claim that all activations have the same layout or that direct declarations
add kernel fusion. Future activation, quantized-storage or dispatch layouts need
their own explicit contracts and execution support.

Alignment is checked on actual storage and transfer views. Persistent arenas
currently add no padding, so an incompatible persistent offset fails explicitly.
Transfer slots include the alignment gaps calculated by the same pure helper
used for their capacity admission; module registration order cannot remove
that alignment. Retained-weight capacity includes these gaps as well.
There is no automatic conversion buffer, quantization layout, token dispatch
layout, or activation-layout planner. Those require separate capacity and
execution contracts. Existing reference backward implementations in DeepEP's
weight-gradient path and FlashComm are unchanged.

CPU tests establish numerical behavior, storage aliasing and tensor-operation
counts. They do not establish CUDA kernel counts, overlap or speedups on a supported NVIDIA GPU.
Use [the SonicMoE profiling example](../examples/profile_sonic_moe.py) in an
existing compatible CUDA environment and profile complete training separately.

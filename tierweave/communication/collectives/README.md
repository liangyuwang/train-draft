# Collective implementations

Files group implementations by communication semantics. Start with the
[communication source map](../README.md) for binding and registration, then use
the relevant file's opening index and registered conditions.

| File | Operation or responsibility |
| --- | --- |
| [all_reduce.py](all_reduce.py) | Reduce values and deliver the result to every rank |
| [reduce.py](reduce.py) | Reduce values with a defined result only at the destination rank |
| [broadcast.py](broadcast.py) | Copy one global root's value to group members |
| [all_gather.py](all_gather.py) | Rank-ordered gather, explicit tensor-concatenation reference and differentiable variant |
| [reduce_scatter.py](reduce_scatter.py) | Rank-ordered reduction/scatter and explicit all-reduce/slice reference |
| [all_to_all.py](all_to_all.py) | Equal or variable-split exchange and its differentiable variant |
| [p2p.py](p2p.py) | Ordered sends/receives with global peers and per-transfer or aggregate Work |
| [barrier.py](barrier.py) | Group synchronization without a tensor payload |
| [coalesced.py](coalesced.py) | Batch conditions, comparisons and [native submission](../backends/coalescing.py) registration |
| [moe_routing.py](moe_routing.py) | `bind_deep_ep`, paired expert dispatch/combine and their autograd adjoints |
| [common.py](common.py) | Shared registration defaults, dtype declarations, reduction mapping and equivalent stack/fold reductions |

## Operation file format

1. Describe the operation, participating ranks, payload layout, result
   owners and completion boundary. Index the available implementations.
2. Register each executable alongside its supported conditions. Keep native
   library adaptation with its provider and borrow the caller's group.
3. Use `@comparison` to declare defaults and a factory returning a
   [Plan](../comparisons.py). Define input geometry, reference, independent
   check, reset and completion requirements here. Include the adjoint for
   differentiable calls. Set `has_payload=False` for synchronization without
   tensors. Payload checks assume `float32` when `dtype` is omitted.
   For a fixed non-FP32 payload, declare `dtype` and reject other values.
   Count logical elements and choose any bus factor
   here, using shared helpers for unit conversion.
4. Test result ownership and unsupported configurations. Shared preparation
   binds registered candidates, restores buffers and waits for completion.
   Keep operation-specific slicing and rank selection in the family file.

Reduce and all-reduce have different output placement and are separate
operations. MoE dispatch and combine also have separate semantic identities
within one routing protocol. Equivalent implementations are compared within an
operation using matching payload, group, layout and completion conditions.
Use [built-in comparisons](../README.md#built-in-comparisons) to check
and measure them. The declaration next to each operation owns its input
geometry, equations and completion boundary.

Ordinary calls use a prepared [BoundCommunication](../binding.py). The
[registry](../registry.py) exposes support conditions and explicit selection;
imports register metadata without loading tensor kernels. NCCL/CUDA and Gloo/CPU
support varies by implementation. Reference variants such as
`torch_all_reduce_slice` require explicit selection and are not automatic
fallbacks. Differentiable variants include their backward communication protocol.

The executable owns submission, while its caller owns group/tensor lifetime and
completion. `torch_nccl_coalesced` is an explicit batch implementation; it neither
plans batches nor waits for the returned aggregate Work. See
[collective coalescing](../../../docs/collective_coalescing.md) for those boundaries.

DeepEP routing borrows a caller-owned buffer. Router scoring, expert GEMMs and
model-specific fused compute/communication remain in
[modeling](../../modeling/README.md); exposing communication requirements does
not split a fused implementation. For extension and profiling rules, see
[communication operations](../../../docs/communication_operations.md).

# Block precision and adapter declarations

Each invocation carries one immutable `ResolvedBlockPrecision`. Framework
storage choices and adapter recipes have separate owners, but appear together
in the block's effective record. Training defaults, policies and resolved records
live in `tierweave.training.precision_contracts`; the layout, store, optimizer and
preview share these definitions. Generic compute, communication and single-phase
metadata remain in `tierweave.core.precision`, together with the compute-weight
dtype default. Historical training exports there remain lazy aliases. Precision
changes require store recreation and coordinated
engine rebuilding, not mutation of a running engine.

Optimizer precision records also contain the versioned recipe, semantic phase
sequence, payload dtypes and optional CPU-offload boundary. These declarations
come from the registered optimizer, independently of model-adapter internals.
The legacy `muon_orthogonal_dtype` override is handled by the Muon implementation.
Explicit resolved records produced before phase metadata was introduced must be
resolved again before execution; global certified records are never silently
rewritten. See [optimizer contracts](optimizers.md).

## Configure before allocation

`BlockConfig` combines placement, a `PrecisionPolicy`, and an optional adapter
profile. `apply_block_config` resolves these into both layout and numerical
store specifications. It checks every use of shared parameters before any
tensors are allocated.

```python
from tierweave.training.layout import ParameterLayoutSpec
from tierweave.training import (
    BlockConfig, ParameterSpec, PrecisionPolicy, apply_block_config,
    get_precision_registry,
)

parameters = (ParameterLayoutSpec("weight", (128, 128), 0, "dense_dp/0"),)
specs = {"weight": ParameterSpec("weight")}
resolved = apply_block_config(
    parameters, specs,
    block_parameters={"layer0": ("weight",)},
    configs={"layer0": BlockConfig(
        offload=["master_weight", "optim_state"],
        precision=PrecisionPolicy(
            weight_dtype="bfloat16",
            grad_storage_dtype="bfloat16",
            muon_orthogonal_dtype="float32",
        ),
    )},
)
# plan_bucket_layout(resolved.parameters, ...) then
# ParameterStore.from_plan(plan, resolved.parameter_specs, initial_values, ...).
# Attach records to executable blocks before creating TrainingEngine:
# invocations = resolved.bind_invocations(invocations, rank=rank)
record = resolved.precisions["layer0"].to_dict()
schema = get_precision_registry().describe()
```

The block map must cover every parameter use, including blocks that inherit the
default. `None` precision fields inherit the default `BlockConfig`, then the
existing parameter metadata. `offload=None` inherits placement; an explicit
component list is a complete selection. `offload=[]` selects device master,
state and gradients. Layout/store mismatches are rejected unless the policy
explicitly replaces the mismatching field in both. Shared uses must resolve to
the same parameter precision and placement, although their adapter recipes may
differ. Muon precision has no effect on AdamW parameters and is recorded as
`None` for them.

`optim_state` offload controls lifetime as well as authoritative placement:
owner state transfers start in the optimizer phase after local backward work,
and the GPU update packets use bounded, lease-scoped scratch. They are not
preallocated device tensors kept throughout forward/backward. CPU-destined
state and update results finish D2H before their scratch storage is released.
This does not change FP32 state precision, Muon matrix precision, owner-only
computation or the configured placement of other authoritative components.
Preview reports temporary capacity separately from preallocated device transfer
storage.

`bind_invocations` matches block-map keys to invocation ids, validates parameter
membership and binds the final record. If no adapter profile was requested, it
inherits `block.precision_profile`. Direct legacy invocations also acquire their
effective parameter precision when the engine or preview is constructed.

| Role | Storage | Framework arithmetic | Configuration |
| --- | --- | --- | --- |
| Compute weight / CPU backing | FP16, BF16 or FP32 | Declared by adapter | `precision.weight_dtype` |
| CPU master weight | FP32, owner only | FP32 | Placement only |
| Device master weight | FP32, owner only | FP32 | Placement only |
| Optimizer state, CPU or device | FP32, owner only | FP32 elementwise operations | Placement only |
| CPU gradient accumulator | FP32 | FP32 adds | `offload.grad=True` |
| Device gradient accumulator | FP32 or BF16 | FP32 adds, rounded to storage dtype | `precision.grad_storage_dtype` |
| Muon orthogonalization | FP32 or BF16 matrices | Matrix accumulation depends on backend/kernel | `precision.muon_orthogonal_dtype` |
| Global norm statistics | FP32 scalars | FP32 tensor reductions | Fixed framework-wide policy |

Storage location does not by itself determine computation location. For
example, CPU gradients with CPU master/state use CPU AdamW preparation; Muon
still runs its matrix iterations on the configured compute device. Device
gradient or device authority paths can compute candidates on the device and
commit CPU authority afterward. Preview records list the actual storage and
computation location of each role, including weight backing, publication and
gradient reduction dtypes. `device` resolves to the configured compute device,
which may itself be CPU.

BF16 gradient storage emits a warning: the native local add reads BF16,
performs FP32 addition within the kernel and rounds back to BF16. There is no
persistent FP32 gradient accumulator in this mode, nor a full-size explicit
conversion for each local add. Subsequent optimizer conversion cannot recover
discarded bits. CPU gradient offload requires FP32 persistent storage. Gradient
collectives use the configured buffer dtype; FP32 local additions do not promise
FP32 accumulation inside NCCL or another communication backend.

## Adapter-owned computation and communication

An adapter may use mixed BF16/FP8/FP4 kernels, internal casts and collectives.
One scalar `compute_dtype` cannot express that behavior. Its optional
`AdapterPrecisionProfile` instead declares:

- A forward/backward `AdapterPhasePrecision`, with named roles and a versioned
  `AdapterComputePrecision.recipe` for each role.
- Typed external inputs/outputs plus optional arithmetic guarantees. An omitted
  guarantee is unknown; `backend_defined` does not imply FP32.
- Named `AdapterCommunicationPrecision` payloads: wire dtype, versioned codec,
  optional scale dtype and versioned schema, reduction operation and arithmetic.
- A common rank-to-role map when participating in communication. Different
  roles may have different input/output types; peers agree on the whole profile.

For example, a local adapter can expose:

```python
from tierweave.core import AdapterComputePrecision, AdapterPhasePrecision
from tierweave.training import AdapterPrecisionProfile

profile = AdapterPrecisionProfile(phases={
    "forward": AdapterPhasePrecision(roles={"local": AdapterComputePrecision(
        recipe="my_adapter.mixed_kernel.v1",
        inputs={"weight": "bfloat16", "activation": "bfloat16"},
        outputs={"activation": "bfloat16"},
        guarantees={"matmul_accumulation": "float32"},
    )}),
    "backward": AdapterPhasePrecision(roles={"local": AdapterComputePrecision(
        recipe="my_adapter.mixed_backward.v1",
        inputs={"weight": "bfloat16"},
        outputs={"weight_gradient": "bfloat16", "input_gradient": "bfloat16"},
    )}),
})
# The adapter implementation must expose precision_profile = profile.
# BlockConfig(adapter=profile) requests and verifies that exact declaration.
# FunctionalBlock(module, parameter_names, precision_profile=profile) accepts
# a module author's declaration without changing that module's computation.
```

This describes an adapter implementation, not a request to turn on such a
kernel. Merely supplying the profile cannot configure autocast, Tensor Cores,
FP8 scaling or native kernel arithmetic. Runtime blocks must acknowledge the
same object value through `precision_profile`; changing it under an existing
engine is rejected. Metadata previews can validate declarations but cannot
prove the executable implementation follows them.

Reserved ports are `weight` (input), `activation` (input/output),
`weight_gradient` and `input_gradient` (backward output). Mixed-weight blocks can
use `weight:<parameter key>` and `weight_gradient:<parameter key>` overrides.
Unknown parameter-qualified ports are rejected. Weight declarations must match
actual lease storage; gradient outputs must be accepted by the selected sink.
Declared PP input/output endpoints must match `PipelineConfig` boundaries.
Other ports and guarantees remain adapter-owned declarations.

Communication declarations require a corresponding whole-phase
`BlockCommunication` contract. Its group covers all participants; the common
profile must bind each participant to a valid role for the executed phase and
any forward replay. Raw SUM of encoded/scaled payloads is rejected: use an
explicit `decode_sum` or custom protocol. FP4 packing can be described with a
versioned codec and a byte wire dtype; the framework does not invent a native
FP4 tensor or codec implementation.

Dynamic scales and amax values are runtime data, excluded from cache keys.
Static codec/scale schema versions, role maps, recipes and guarantees enter the
identity. Changing them requires a new plan. The full local precision record
enters the block/cache identity; only the common adapter phase protocol enters
its cross-rank communication signature. Backward with recomputation includes
the forward profile as well. This leaves TP/CP/SP adapters room for rank-specific
work without incorrectly requiring identical local storage on all ranks.
Shard identity, duplicate-gradient accounting and full-matrix optimizer
semantics remain the adapter obligations described in
[fused operations](fused_operations.md).

## FP32 norm and clipping

Statistics count each reduced parameter once, on its unique optimizer owner.
Finite-only checking performs an `isfinite` scan and a one-element FP32 MAX
collective. It does not compute a norm.

Clipping uses a Megatron-style FP32 L2 norm: compute the local sum of squared
owner gradients, then SUM-reduce the two-element FP32 summary
`[sum_of_squares, nonfinite_flag]` across the world. Each partial flag is zero or
one; scalar merges and the collective can produce larger positive values,
all of which reject the step. The accepted factor is
`min(1, max_grad_norm / (sqrt(global_sum_of_squares) + 1e-6))`. The epsilon follows
Megatron's clipping convention. There is no global maximum or prescaling pass.
Nonfinite gradients, nonfinite statistics (including finite-gradient square
overflow) and invalid negative squared norms reject the update before
authoritative state changes. An infinite norm must not silently produce a zero
factor and continue the update.

The location is derived from gradient storage, not weight or optimizer-state
placement. Local statistics are separate tasks grouped by reduction bucket and
the parameter's final contribution task. Parameters that become ready in the
same block and bucket can share a scan; a shared key enters exactly one group,
at its last use across every block and microbatch. Each task waits only for its
own bucket reduction. A CPU-offloaded contribution also waits for its final D2H
and CPU accumulation through that reduction's dependencies.

Device scans use the existing optimizer stream, independently of the backward
compute stream; CPU scans use CPU workers. This exposes overlap with unrelated
remaining backward work. No collective is added per block. Per-location merge
tasks combine the small partial summaries in a fixed order, and the global
collective runs once after all required partials are available:

| Global gradient placement | Local statistics and transfer | Global statistics |
| --- | --- | --- |
| All on compute devices | Owner partial scans, followed by a device scalar merge | Device SUM, then the final summary moves to CPU for acceptance |
| Any CPU gradients, including a mixture | Owner partial scans where gradients are stored; per-location merges, then one device-summary D2H and a CPU scalar merge | CPU SUM on every rank |
| All on CPU | Owner partial scans, followed by a CPU scalar merge | CPU SUM |

Clipping transfers at most two FP32 scalars (eight payload bytes) per device
summary, not whole gradients. No CPU-to-device scale broadcast is needed for a
second scan. The full bucket layout determines the communication domain
consistently across ranks, even on a rank with no CPU gradients or no locally
owned parameters. Such ranks contribute the appropriate zero summary. A
CPU-offloaded gradient is measured after its CPU accumulation and replica
reduction; summing norms of separate microbatch contributions would be incorrect.

A bucket remains an atomic reduction unit: if it packs parameters from several
blocks, all its members must be ready before any partial scan using that bucket.
This change does not repartition buckets or reorder certified communication.
PP communication ordering, lane admission limits and hardware contention can
still delay a ready task; separate streams permit overlap rather than proving
a speedup. Preview metadata reports each rank's partial task count and ids.

BF16 storage is read with FP32 norm arithmetic and remains unchanged. The final
scalar uses ordinary Python host arithmetic; device and communication tensors
require no FP64 support. Optimizer work applies the accepted coefficient to FP32
inputs without an extra BF16 gradient writeback. FP32 rounding and backend
reduction order still apply; this is not a claim of bitwise equivalence to FP64
or to Megatron's in-place gradient scaling.

## Compatibility

`apply_block_offload`, `OffloadPolicy.grad_storage_dtype` and
`OptimizerConfig.orthogonal_dtype` remain usable. New block configuration should
use `PrecisionPolicy` as the central input. Explicit old/new gradient dtype
selectors must agree, including an explicitly supplied old `"float32"` value.
An omitted/null legacy selector retains its effective FP32 default but does not
override an explicit new policy. When reconstructing `OffloadPolicy` from a
registry result for use with `BlockConfig`, omit the legacy dtype field if its
origin is `"default"`; this preserves whether it was explicitly selected.

`get_precision_registry()` exports scalar precision controls and BF16 rounding
warnings. Joint placement constraints are checked by `apply_block_config`.
Engine candidate validation still takes only `engine.*` and runtime budget
controls; it rejects unapplied `precision.*`/`offload.*` fields. Resolve block
configuration first and build a matching training description afterward.

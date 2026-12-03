# Optimizer algorithms and execution phases

`training.Optimizer` owns the common numerical lifecycle. `AdamWOptimizer` and
`MuonOptimizer` implement their mathematical phases. The framework owns parameter
placement, complete-unit owners, communication, temporary leases, acceptance of global
gradient statistics, and versioned publication.

| Algorithm | Declared phases |
| --- | --- |
| AdamW | Elementwise moments → elementwise bias-corrected direction |
| Muon | Elementwise momentum/Nesterov → normalization reduction → Newton–Schulz matrix products → elementwise shape scaling |

Phase kind describes data dependencies, not the required device. Matrix parameters
can use AdamW; matrix phases can support CPU and CUDA. Muon preserves the final two
matrix dimensions with independent batch dimensions such as `[experts, out, in]`.
No logical parameter is split across owners. Parameter-to-algorithm selection
remains an explicit application/adapter decision.

## Contracts and common logic

`training.OptimizerPhaseSpec` declares name, kind, input/output dtype, supported devices
and state access. `OptimizerStateSpec` declares state name, shape and dtype.
`OptimizerPlan` freezes those declarations with a versioned recipe, complete
parameter shape, optional CPU offload boundary and workspace estimate.
`workspace_bytes=None` means unknown; profiles or reserves must cover temporaries.

The base provides configuration/shape validation, state allocation and initialization,
FP32 gradient scaling, ordered phase execution with payload checks, and default FP32
master application with decoupled decay and learning rate. `initialize_state_` fills
either allocated tensors or preallocated arena views; its default is zero initialization.
`prepare`, `finish` and full `update_direction` execute intervals of the same phases.

Algorithms implement `state_specs`, `phases` and `execute_phase`. Each phase returns a
payload and state replacements without mutating gradients or authoritative state.
Inputs and outputs must stay on the phase's input device, including its device
index; the runner checks this without synchronizing tensor data. Device transfers
belong to the framework's explicit tasks.
A read-only Python mapping cannot prevent in-place tensor mutation: honoring this
contract remains the implementation's responsibility. Initialization and master-update
hooks can be overridden. Framework ownership, acceptance, reader and version checks
precede master application.

Phase dtype describes tensor storage, not a guarantee of backend GEMM accumulation.
The versioned recipe identifies internal numerical behavior. Global norm remains the
owner-deduplicated FP32 reduction; its coefficient is applied in optimizer FP32 math
without writing clipped values back to BF16 gradients.

The default owner is unique across the full parameter replica group. Optional
[optimizer sharding scope](optimizer_sharding.md) assigns one complete state
copy to an owner in each subgroup. Those owners consume the same full-replica
gradient and execute the same algorithm, recipe and optimizer step. The
canonical owner alone contributes that logical parameter's norm term. State
copies consume additional memory and optimizer work; they do not change Muon's
matrix dimensions or introduce optimizer-internal collectives.

## Placement and offload

`cpu_offload_boundary` explicitly identifies a state-free continuation. With CPU
gradients, master and optimizer state, preceding phases run on CPU; the continuation
uses bounded H2D → optimizer computation → D2H tasks on the selected compute device.
Muon chooses the boundary after momentum and normalization, so only its normalized
matrix and FP32 result cross it. AdamW has no continuation and completes this path on CPU.

Device-gradient or device-component paths run the full phase sequence on the compute
device with existing state/component transfers. Both paths validate device support.
A matrix phase or a state named `momentum` alone never requests a device continuation.

`optimizer_transform_in/out` slots count only parameters needing a continuation,
separately by dtype, and share bounded windows across buckets. Device storage is leased
only in the optimizer phase and released after use. Clipping dependencies,
declared state-copy ownership, PP/DP/VPP certification, reader retirement and
version fences remain framework responsibilities. Each declared state copy is
updated once. No optimizer phase may hide collectives.

Semantic phases execute inside existing optimizer tasks; declaring a phase does not
create a separate executor task or promise a fused CUDA kernel.

## Adding an algorithm

Register a stateless implementation during setup on every participating rank.
Registration cannot replace an existing identifier. This minimal example uses the
common gradient scaling and master update:

```python
from tierweave.training.optimizers.contracts import OptimizerPhaseSpec
from tierweave.training import Optimizer, OptimizerConfig, register_optimizer

class GradientOptimizer(Optimizer):
    kind = "example.gradient"
    recipe = "example.gradient.v1"

    def state_specs(self, shape, config):
        return ()

    def phases(self, config):
        return (OptimizerPhaseSpec("direction", "elementwise"),)

    def execute_phase(self, name, value, state, config, step):
        return value, {}

register_optimizer(GradientOptimizer())
config = OptimizerConfig(kind="example.gradient", lr=0.001)
```

Use `get_optimizer(config).plan(shape, config).state_names` when constructing
`ParameterLayoutSpec`. Additional configuration can use a frozen `OptimizerConfig`
subclass with its own validation.

The first version supports a sequential same-shape tensor payload, same-shape FP32
states, and one optional state-free offload continuation. Gradient inputs and direction
outputs are FP32; intermediate payloads can be FP32 or BF16. Factored states,
master-dependent direction phases, cross-parameter algorithms and optimizer-internal
collectives require additional contracts and are not silently supported.

## Algorithm API and verification

`OptimizerConfig(kind="adamw"/"muon")` retains its fields/defaults. Call
`get_optimizer(config).initial_state(...)`, `.update_direction(...)`, `.prepare(...)`
and `.finish(...)` on the registered algorithm. Store split-phase methods,
generated task names and slots use `transform`.

The legacy `muon_orthogonal_dtype` override is handled by the Muon adapter. Precision
reports now include recipe and phases. Explicit resolved precision records must be
regenerated before execution; certified global registries are not silently upgraded.
Structural signatures include state/phase layout and recipe; LR changes stay compatible.

Default-scope v1 checkpoints include an optimizer plan signature and reject changed
recipes or state/phase layouts. Existing v1 checkpoints without this optional field
retain their previous configuration/tensor checks. Explicitly scoped parameters
use v2 checkpoints with the subgroup and owner identities. Replicated state restore
collectively checks versions and tensor fingerprints before writing; topology
changes require a separate checkpoint conversion. Planned initialization also
checks that custom initializers produce identical master/state copies.

Metadata tests cover custom registration, mixed algorithms, typed slots, non-owner
behavior and VPP/module-group certification. Optional PyTorch tests compare independent
formulas, split/full paths and initialization. Metadata validation does not establish
device numerical correctness or performance. No environment is installed by these tests.

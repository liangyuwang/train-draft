# Tensor, sequence, expert and context parallel modules

The built-in MoE component provides EP, and Attention provides TP/SP and CP
implementations through `tierweave.modeling.gpt.components`. They use the same
factory interface as dense components. SP also governs the sequence layout of
surrounding per-token operations. There is no separate `modeling.parallel`
strategy layer. Native references compose PyTorch Linear, activation, SDPA and
autograd collectives; the official PyTorch TP backend uses DTensor and TP styles
for the projection communication. Applications may supply their own factories
or wrappers for existing libraries. There are no custom CUDA kernels or mandatory
third-party kernel dependencies. Attention-only TP with default SP and explicit
complete-matrix or explicit independent-unit optimizer tasks across TP shards are available.

The [component backend catalogue](component_backends.md) lists registered
training/prefill/decode capabilities and optional local kernels. Its ScatterMoE
wrapper optimizes local expert computation; it does not add DeepEP or another EP
communication implementation. Native EP has separate independent-token and
replicated-token recipes; their boundaries are explicit below.

## Inputs and parameter ownership

| Module | Local input/output | Parameter replicas |
| --- | --- | --- |
| EP MoE | Independent local tokens, `[N,H]` or `[B,S,H]`; output has the same shape. Token counts may differ or be zero. | Router copies share one replica group. Each expert is a complete parameter set present only on its owner lane and any actual expert-DP replicas. |
| Replicated EP MoE | Identical `[N,H]` or `[B,S,H]` on all ranks; partition rows before dispatch, restore replicated output. Forward-only prefill/decode. | Same complete-expert ownership; replicated router. No expert matrix sharding. |
| CP Attention | Already-sharded `[B,S_local,H]`; equal-length, contiguous sequence intervals in group-rank order. Output contains the same local query positions. | Complete QKV and output-projection parameters are replicated over the sequence partitions and any actual DP replicas. |
| Joint TP and CP Attention | A CP row owns a contiguous context interval. TP lanes within it share that interval, or divide it into equal contiguous subintervals with SP. Output follows the input layout. | QKV rows and output-projection columns are sharded by head. Each shard has copies across CP rows and data replicas. |
| TE CP Attention | Already-sharded `[B,S_local,H]` using DualChunkSwap: rank `r` owns global chunks `r` and `2P-1-r` out of `2P` chunks. Local length must be even. | Same complete replicated QKV/projection parameters; local gradient contributions are SUM-reduced once. |
| TP Attention with SP, native or PyTorch DTensor | Equal contiguous `[B,S_local,H]` sequence shards; gather before QKV, reduce-scatter after O. | QKV rows and O columns are complementary shards. O bias is replicated and its local token gradients need SUM. |

## Independent TP and EP groups

TP and EP are separate component choices; their degrees do not have to multiply
to the world size. Four ranks can use attention TP groups `(0, 1)` and `(2, 3)`
alongside one MoE EP group `(0, 1, 2, 3)`. With SP, each TP group processes its own
sequence and each member supplies its local token slice to EP. Attention shard
replicas then use `(0, 2)` and `(1, 3)`; the router is replicated over all four
ranks, while each expert belongs to its EP owner. Communication membership alone
does not determine parameter replica groups.

Every rank must pass the **complete global group registry** to
`ProcessGroups.create`, including both TP groups even when it belongs to only one.
Setup collectively checks group names, membership, backends, warmup and timeout
before creating native subgroups. Registering only the local TP group can assign
the same native group-creation ordinal to incompatible memberships; it is rejected
before any subgroup is created. This agreement runs only at initialization.

Separate TP groups may progress independently. Shared EP calls still require a
consistent protocol and order across their participants. Keep attention and MoE
in separate execution units, bind their own groups with
`make_parallel_invocation_factory()`, and provide the complete rank-indexed
`BlockPlan` registry to the training engine. `BlockCommunication` and nested
precision declarations support pickle-based object exchange and remain immutable
after deserialization.

## Attention TP with default SP

```python
from functools import partial
from tierweave.core import TensorSpec
from tierweave.modeling.gpt import (
    GPTComponents, build_gpt, build_sequential_gpt, build_tensor_parallel_attention,
)
from tierweave.modeling.gpt.components import learned_embedding

# The input pipeline supplies equal, contiguous local sequence intervals.
components = GPTComponents(
    attention=partial(
        build_tensor_parallel_attention, group=tp_group, process_group=tp_handle,
        input_spec=TensorSpec((batch_size, local_length, config.hidden_size), "float32"),
    ),
    embedding=partial(learned_embedding, position_offset=global_sequence_start),
)
model = build_gpt(config, components,
                  model_factory=partial(build_sequential_gpt, split_blocks=True))
local_logits = model(local_token_ids)  # [B, T_local, vocab_size]
```

Select `build_tensor_parallel_attention` (`tensor_parallel`) for the native
reference or `build_torch_tensor_parallel_attention` (`torch_tensor_parallel`)
for the official PyTorch TP implementation. Both factories take the same explicit
group, process group and optional `input_spec`, and default `sequence_parallel=True`.
They use causal SDPA MHA with `dropout=0` and complete heads per rank; `num_heads`
must be divisible by the TP size. For joint TP and CP, use the native
`build_tensor_context_parallel_attention` factory described below. The native TP backend uses
NCCL all-gather/reduce-scatter and emulates Gloo reduce-scatter using all-reduce
and slicing. The official backend delegates projection collectives and their
autograd rules to PyTorch DTensor and `ColwiseParallel`/`RowwiseParallel`.
An explicit `input_spec` prepares fixed local shape,
dtype and the communication device once, with collective agreement during
construction. All participants must choose the same preparation protocol.
TierWeave's warm forward/recompute then use local guards and the real activation
collectives, without its dynamic metadata all-gather or host metadata extraction.
The official backend retains PyTorch's own DTensor operator dispatch.
Omitting `input_spec` retains cross-rank input validation on each call for the
dynamic reference path. Neither mode is evidence of measured high-performance
communication/compute overlap.

QKV keeps the local layout `[Q_local; K_local; V_local]`. Its three global row
intervals, O's column interval and replicated O bias are explicitly declared
by `core.ParameterShardingContract`. `collect_parameter_sharding(model)` exposes
these facts independently of the existing contiguous/packed physical layout.
Weights must be initialized/loaded from the corresponding global regions;
constructing independently seeded shards is not a full-model checkpoint loader.

The official backend keeps these same local ordinary parameters, names and
optimizer boundaries. Each call wraps the currently supplied weights in
temporary DTensor execution views. QKV's execution view uses rank-major rows,
`[Q_0; K_0; V_0; Q_1; K_1; V_1; ...]`, so each local stored tensor is a contiguous
`Shard(0)`. Its output is converted to a local tensor before interpreting the
local heads. Canonical checkpoint and optimizer coordinates remain
`[Q_all; K_all; V_all]`; the private DTensor ordering is not an exported parameter
schema. No full QKV weight is assembled or repacked on forward. The output
projection uses its ordinary column shard, and its bias is added as a local
tensor after the output reduction.

This boundary preserves functional weight injection, streamed/resident storage,
retain/recompute and full-matrix Muon tasks. The existing native training adapter
declares a whole forward/backward communication protocol for either backend;
it does not expose each internal projection collective as a separate graph task.
An installed PyTorch with the public DTensor/TP interfaces is required; no extra
dependency package is introduced. See the
[official backend contract](component_backends.md#official-pytorch-tpsp-attention).

The ordinary learned embedding accepts `position_offset`; a custom input path
may instead pass explicit `position_ids` to its forward. It has no SP-specific
class or communicator. Norm, full vocabulary head and non-TP FFN retain their
ordinary per-token computation and complete hidden dimension. An explicitly
selected MoE retains its existing local/EP backend and complete expert matrices;
no expert TP is introduced. `split_blocks=True` is a generic execution-boundary
option: residual attention and FFN become separate invocations, so their native
adapters may bind different groups. The original parameter paths, component
factories and per-layer choices are preserved; no separate TP model constructor
replaces them.

Training must give complementary TP shards distinct keys and replica groups
containing only copies of the same shard. `gpt_invocations(...,
parameter_names=model_path_to_store_key)` supports explicit remapping. SP
norm/embedding/head/non-EP FFN/router and O-bias gradients are token contributions
and need exactly one SUM over their actual replica group. Modules install no
parameter-gradient hooks. Targets and loss normalization cover global tokens;
the engine example uses local loss sums and a global item count.

`sequence_parallel=False` accepts replicated full-sequence inputs and returns
replicated outputs. Standalone backward requires identical full-output
cotangents; non-TP parameter gradients are then complete duplicates. Do not
reuse SP loss normalization/replica reductions unchanged for that mode. With
EP, the caller must account for token ownership and dispatch multiplicity;
the reference recipe uses SP. A communication marker alone cannot establish
those semantics, so model composition does not infer a generic FFN restriction.

Muon and other reduction/matrix-phase optimizers require a matching
[complete-unit task plan](optimizers.md#tp-task-execution). The common executor
gathers gradients to static hosts, runs complete optimizer math with host-resident
state, and returns update shards. An explicit [per-head unit policy](optimizers.md#independent-matrix-units-and-per-head-muon)
keeps complete head batches on their DP owners without optimizer gather/scatter.
Per-head and whole-matrix Muon are different mathematical update policies.
The same head dimensions apply at every TP size. Complete local heads need no
optimizer unit-assembly communication; TP/SP and DP collectives remain.
The Gloo checks compare forward/backward with unsharded references and exercise
two AdamW steps under retain/recompute and resident/streamed storage, plus full-matrix
Muon updates and host states through the model's joint communication plan. GPU/NCCL
execution and performance still require hardware validation.

## Context-parallel sequence layout

For joint TP and CP, pass the enclosing mesh as `group` and `process_group`
to `build_tensor_context_parallel_attention`, plus the rank's `tp_group`,
`tp_process_group`, `cp_group` and `cp_process_group`. In a TP=4, CP=2
mesh the TP rows are (0, 1, 2, 3) and (4, 5, 6, 7). CP columns pair
matching head shards, e.g. (0, 4). Queries stay within the local context
interval. Each column gathers its own heads' K/V, and backward sums the
K/V contributions from every query interval back to the owning rank.
Within each row, TP combines the partial output projections. Use
`dropout=0`, a head count divisible by TP and a sequence length divisible
by CP (by CP × TP with SP). The relative sizes of TP and CP are unrestricted.

**The caller supplies the sequence shards. Attention does not scatter its input.**
The input pipeline or an explicit layout transition performs slicing. CP
Attention exchanges K/V and derives the global query offset as
`dist.get_rank(process_group) * S_local` under this declared layout. It constructs the global
causal mask; a local `is_causal=True` triangle would be incorrect on later ranks.
Inputs must have equal batch/sequence lengths across CP ranks and correspond to
the same batch in the same order. Unequal or packed sequence layouts, padding
masks and arbitrary position offsets are not part of this initial interface.

The reference GPT's learned embedding starts positions at zero by default.
When composing a full GPT over CP shards, supply its `position_offset` or an
explicit `position_ids` input path; changing only the Attention factory does
not fix global positional embeddings.

## Bind existing groups and construct modules

Applications initialize distributed execution and create their registered groups
before constructing modules:

```python
from functools import partial
from tierweave.modeling.gpt import GPTComponents
from tierweave.modeling.gpt.components import (
    build_context_parallel_attention, build_expert_parallel_moe,
)

group, process_group = process_groups.resolve("module/group0")
attention = build_context_parallel_attention(config, group, process_group)
moe = build_expert_parallel_moe(config, group, process_group, num_experts=8, top_k=2)

# The same constructors fit component slots without global registration.
components = GPTComponents(
    attention=partial(build_context_parallel_attention, group=group, process_group=process_group),
    mlp=partial(build_expert_parallel_moe, group=group, process_group=process_group,
                num_experts=8, top_k=2),
)
# Pass components to build_gpt with the model's explicit input/composition policy.
```

Components receive the existing `core.GroupSpec` declaration and native process
group directly, with no additional binding object or modeling communication
layer. `ProcessGroups.resolve(name)` already returns this pair; callers may also
supply them directly. The `process_group` argument is required; explicitly
passing `None` denotes the initialized WORLD group. Standalone components check
native membership and rank order through a small helper in `components/utils.py`.
They create no groups, select no devices, and import neither runtime nor training.

`training/adapters/parallel.py` reads these declarations, checks native membership
and handle identity, and binds them to training's forward/recompute/backward
protocols, atomic-invocation constraints and completion rules. This training
translation remains independent of GPT-specific helpers. Group creation stays
with the caller/runtime. Bound factories capture construction settings and native
handles; model composition still owns sequence layout and position handling.

All component implementations live in functional directories under
`gpt/components/`, including
[`attention/softmax.py`](../tierweave/modeling/gpt/components/attention/softmax.py)
and [`ffn/moe.py`](../tierweave/modeling/gpt/components/ffn/moe.py).
Each mathematical family keeps its backend variants in one file.
The package's `__init__.py` provides their common
construction entry point and optional name registration. Built-in
string selections and application-supplied callables can be mixed globally or
per layer. A high-performance library wrapper uses the same slots; it does not
need to register a new framework parallel strategy.

## Module communication declarations

Bundled communicating components expose three construction-time attributes:

| Attribute | Meaning |
| --- | --- |
| `parallel_group` | The existing `core.GroupSpec` declaration for the component's participants. |
| `parallel_process_group` | The native process-group handle used by its collectives. An explicit `None` denotes WORLD; omission is invalid. |
| `parallel_signature` | A stable, rank-independent description of the complete communication recipe, including compatible shapes/layouts and implementation choices. |

These declarations let the training adapter report nested component communication
to the existing framework contracts. They do not create or modify group
membership. Callable identity or `repr(partial(...))` is not a protocol signature;
native handles and process-local addresses are not shared protocol metadata.
The path remains: caller-owned `GroupSpec`/native handle → component declaration
→ `Invocation.communication`/`BlockCommunication` → `FusedOpContract` → framework
ordering and completion checks. Parameter replica declarations remain separate.

CP uses local Q and exchanged global K/V with native
[scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
The NCCL path uses differentiable `all_gather`. The Gloo path expresses that
exchange with native differentiable `all_to_all_single` to support arbitrary
subgroups on the tested PyTorch 2.5 implementation; its `all_gather` backward
fallback uses global source ranks in scatter. See the
[PyTorch 2.5.1 autograd collective implementation](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/nn/functional.py).
The backward exchange sums each K/V shard's contributions from all query ranks.
CP currently requires `dropout=0`; distributed dropout/RNG semantics are not
inferred from independent per-rank generators.

## Transformer Engine CP

`build_transformer_engine_attention` registers `attention/te_context_parallel`.
It reuses Transformer Engine 2.21's public `DotProductAttention`, including its
optimized forward/backward CP communication. The wrapper supports one explicit
NCCL group with at least two ranks, FP16/BF16 QKV, dropout zero and head dimensions
divisible by 8 up to 256. `cp_comm_type` selects `p2p` (default), `all_gather` or
`a2a`; all-to-all also requires the head count to be divisible by group size.
TE chooses an available compatible FlashAttention/cuDNN backend according to
its own policy. The wrapper does not change process-global backend settings.

The component retains QKV/output parameters, the `core_attention` child and CP
layout declarations. Native preparation and calls live in the
[modeling TE backend](../tierweave/modeling/backends/transformer_engine.py),
including precision/device checks and stream ordering before output projection.
The [training adapter](../tierweave/training/adapters/transformer_engine.py)
continues to own invocation completion, retained resources and failure cleanup.
TE's internal fused compute/communication is one complete operation.

Inputs must follow TE's **DualChunkSwap** layout. For two ranks and global tokens
`0..7`, rank 0 supplies `[0,1,6,7]` and rank 1 supplies `[2,3,4,5]`. Outputs have
that same local order. Positions, targets and masks in the surrounding model
must follow that order as well; this is not the reference CP's contiguous layout.
The caller performs the partition once. The wrapper does not scatter, gather
hidden states, or silently reinterpret contiguous shards. TE's experimental THD
no-load-balance partitioning is outside this interface.

```python
from functools import partial
from tierweave.modeling.gpt import build_transformer_block, use_components
from tierweave.modeling.gpt.components import build_transformer_engine_attention
from tierweave.training.adapters import (
    gpt_invocations, make_transformer_engine_invocation_factory,
    transformer_engine_fused_implementations,
)

@use_components(attention=partial(
    build_transformer_engine_attention, group=cp_group, process_group=cp_process_group,
    cp_comm_type="p2p",
))
def cp_block(builder, layer_index):
    return build_transformer_block(builder, layer_index)

# Compose cp_block with a model/input path carrying the correct shard positions.
calls = gpt_invocations(
    model, activation_policy="recompute",
    invocation_factory=make_transformer_engine_invocation_factory(),
)
# TorchBackend(..., fused_implementations=transformer_engine_fused_implementations())
```

Construction loads the optional TE package and creates its parameter-free core
and a CUDA CP stream on the current device. Set the process's CUDA device first;
an explicit `cp_stream` may be shared by components on that device. Parameters
remain ordinary Linear weights and can subsequently move to `meta` for functional
injection. The registered child is present before invocation construction.
Active TE quantization/calibration contexts are rejected. No kernel or group
is loaded/created merely by importing the catalogue or applying the decorator.

The component declares `parallel_adapter="transformer_engine"` and its explicit
`parallel_stream` alongside the group, native handle and signature. The native adapter rejects this
capability; the dedicated adapter supports retain/recompute and preserves the
one-group-per-atomic-unit rule. It also accepts native components on that group.
TE's supported success paths finish internal work before exposing outputs or
gradients, and the adapter joins declared streams before runtime completion.
On a phase exception it drains the device to cover internal NCCL Work that TE
may not yet have waited on. This is cleanup, not recovery from a failed
distributed operation; no launch-overlap guarantee is registered.

The layout and completion contract follows the
[TE 2.21 CP implementation](https://github.com/NVIDIA/TransformerEngine/blob/v2.21.0/transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py)
and [public DPA interface](https://github.com/NVIDIA/TransformerEngine/blob/v2.21.0/transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py).
See [validation](validation.md) for CPU adapter checks versus real CUDA/NCCL evidence.

## Expert routing

EP partitions experts evenly by global expert ID, so `num_experts` must be
divisible by the group size. Native differentiable variable-split all-to-all
dispatches tokens to their selected owners and returns expert outputs. Selected
top-k logits are softmax-normalized and their outputs combined without capacity
drops. Uneven and empty routes still participate in backward communication.
At `top_k=1`, this gate equals one and produces zero router gradient. There is
no implicit auxiliary loss or load-balancing state.

Experts default to the existing GELU MLP. `expert_factory(config)` can provide
another buffer-free module, including a suitable library wrapper; a custom
factory requires an explicit common `expert_signature` describing its recipe.
The bundled training adapter requires its operations to follow the same
synchronous/current-stream completion semantics. External libraries with their
own asynchronous streams require a dedicated completion adapter.

Replica initialization remains explicit: copies of a router or Attention must
start from the same weights. Expert keys contain global IDs, such as
`moe.experts.3.up.weight`; separate expert IDs represent separate parameters.
Initializing by full parameter name synchronizes replicas while giving distinct
experts independent values.

### Replicated-token EP for cached inference

`build_replicated_expert_parallel_moe` is registered as
`mlp/replicated_expert_parallel` for prefill and decode. Bind its explicit `group`,
`process_group` and `num_experts` through `partial`, then select that factory in
`GPTComponents` or `use_components`. It retains native GELU experts and the same
global parameter names. The ordinary `expert_parallel` recipe continues to
accept independent local batches and retains its original training gradients.

The replicated recipe assigns each flattened input row to exactly one EP rank
before router computation and variable-split dispatch. Token owners can be empty,
including single-token decode with multiple ranks; they still compute their
resident experts and participate in communication. A padded all-gather restores
the original replicated order. Calls require eval and disabled gradients; no
training backward is declared or implied.

The module explicitly declares `parallel_token_layout`, `parallel_expert_rank`,
`parallel_num_experts` and `parallel_expert_paths`. Complete experts remain local
parameter sets, not TP matrix shards. The inference adapter validates those
declarations once, normalizes only the declared expert paths for rank schema
agreement, and guards them during prepared execution. Runtime weight loading
continues to use the global expert parameter names.

Cached inference supports native EP alone and TP plus EP on one common group,
with TP's `sequence_parallel=False`. Its existing engine, local KV store and
leader-driven serving path handle chunked prefill, decode and session continuation;
EP itself owns no request or cache state. Independent-token EP, different TP/EP
groups, cached SP/CP, and external DeepEP/FlashComm inference bindings are outside
this admitted subset. See the [inference contract](inference_design.md).

## Existing training interfaces

```python
from tierweave.training.adapters import (
    gpt_invocations, make_parallel_invocation_factory, parallel_fused_implementations,
)

calls = gpt_invocations(
    model, activation_policy="recompute",
    invocation_factory=make_parallel_invocation_factory(),
)
# Pass parallel_fused_implementations() to TorchBackend.
```

The factory reads the group from nested module declarations independently for
each execution unit and supplies a
context-aware functional adapter with complete forward and backward
`BlockCommunication` contracts. Backward includes replay when recompute is
selected. Pure units keep the existing FunctionalBlock path. The initial adapter
supports one native participant group per invocation; CP and EP may be composed
under that same group. Separate execution units may use different groups.
Passing `make_parallel_invocation_factory(group, process_group)` optionally constrains every
communicating unit to that explicit declaration and handle. Omitting the handle
leaves it to per-invocation discovery; explicitly passing `None` constrains it to
WORLD. The TE, DeepEP and FlashComm factories follow the same rule. Different groups within one atomic
unit are rejected; split the execution boundary or supply a separate explicit
self-contained protocol covering all participants.

The default pure `gpt_invocations(model)` path rejects components with communication
declarations and directs the caller to a suitable adapter. It cannot silently
wrap their collectives in a communication-free execution unit. This native
adapter covers only the documented synchronous/current-stream operations;
external asynchronous libraries still need their own adapter and completion
implementation. Module authors remain responsible for declaring all collectives.

The bundled `deep_ep_deepgemm` and `flash_comm` MoE components have their own
completion adapters and borrowed communication contexts. See
[additional MoE backends](component_backends.md#additional-moe-backends) for
factory arguments, external dependency pins, buffer lifetime and the explicit
reference-gradient portions of each implementation. Select their matching
invocation factory and register its fused implementations; the native adapter
does not certify these libraries.

The caller also supplies the existing global parameter layout, rank block plans,
`SchedulingPolicy`, backend protocol registrations and Gloo control group for
TrainingEngine preflight. Module groups are distinct from parameter replica
groups. The [parallel contracts](parallel_contracts.md) and
[fused completion contracts](fused_operations.md) still apply. No collective is
made safe merely by attaching a group label to an ordinary FunctionalBlock.

`gpt_invocations(..., compile_options={...})` also forwards calculation-compilation
options through these factories. Compatible collectives may enter the compiled
region, but `FusedOpContract` alone does not certify compiler support. Existing
native completion and failure-cleanup responsibilities remain unchanged. See
[block compilation](gpt.md#optional-block-computation-compilation) for the verified
full/partial-graph distinction and current component restrictions.

Loss covers local tokens and is normalized once by the global token/element
count. CP and router gradients are local parameter contributions; framework
replica-group SUM produces their global gradients. An expert already receives
all tokens routed to its owner, so its gradient must not also be summed over
other experts' owners. Only copies of that same expert belong to its replica
group. An unused expert contributes zero; the framework retains its existing
optimizer step/weight-decay behavior rather than treating `None` as a skipped
parameter update. Complete matrices preserve the existing optimizer contract.

## Validation and limits

In an environment with PyTorch and NumPy (used by PyTorch's object collectives):

```sh
python -m unittest tests.test_parallel_attention tests.test_parallel_experts \
  tests.test_parallel_adapter -v
```

The native implementations above are correctness-oriented: CP materializes full K/V; EP uses
per-expert PyTorch calls rather than a grouped-GEMM kernel. Metadata/count
exchanges include host synchronization. Neither implementation promises ring
attention memory savings, communication overlap or production throughput.
The synchronous/current-stream protocols use completion ordering; they do not
register launch-overlap support. CPU Gloo numerical validation is distinct from
CUDA/NCCL validation. The cached TP/EP paths reuse the inference cache and
execution mechanisms; component registration alone does not certify a cached
distributed execution layout.

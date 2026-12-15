# Attention components

This directory implements the `attention` slot in the
[component registry](../README.md). The factory files represent different
mathematical families; equivalence comparisons stay within a family and use
matching configurations, weights and logical input layouts.

| File | Main entries and responsibility |
| --- | --- |
| [softmax.py](softmax.py) | `auto_attention`, `eager_attention`, `sdpa_attention`, adapted `flashinfer_attention`, `flashinfer_{fp8,nvfp4}_attention` and corresponding `_quantized_attention` factories, FlashAttention factories, native TP, CP and joint TP × CP, official PyTorch TP/SP and Transformer Engine CP |
| [inference.py](inference.py) | Comparison shared by local prefill and cached prefill/decode implementations |
| [gated_delta.py](gated_delta.py) | `gated_delta_attention` reference recurrence and `fla_gated_delta_attention` chunk-kernel implementation |
| [__init__.py](__init__.py) | Public attention factories |

## Tensor and parameter formats

Both local families map floating `hidden [B, T, H]` to `[B, T, H]`. Here
`T` counts tokens in the current call and `N` is the number of heads.
The table gives module-relative `state_dict` keys for unsharded floating
parameters. Each linear layer also has a `.bias` vector of length equal to its
output width when `config.bias=True`.

| Family | Key | Shape | Meaning |
| --- | --- | --- | --- |
| Causal softmax | `qkv.weight` | `[3H, H]` | Q, K and V in three consecutive row ranges |
| Causal softmax | `projection.weight` | `[H, H]` | Concatenated heads to hidden width |
| Gated DeltaNet | `q_proj.weight`, `k_proj.weight` | `[N*D, H]` | Query and key projections |
| Gated DeltaNet | `v_proj.weight`, `g_proj.weight` | `[N*D_v, H]` | Value and output gate projections |
| Gated DeltaNet | `a_proj.weight`, `b_proj.weight` | `[N, H]` | Decay and update gate projections |
| Gated DeltaNet | `A_log`, `dt_bias` | `[N]` | Learned per-head decay parameters, present even with `bias=False` |
| Gated DeltaNet | `o_norm.weight` | `[D_v]` | RMS scale shared across heads |
| Gated DeltaNet | `o_proj.weight` | `[H, N*D_v]` | Gated heads to hidden width |

**Softmax.** The head width is `D = H / N`. The floating projections use
schema `attention.qkv_projection.v1`. For cached calls, pass
`module(hidden, positions=positions, cache=state)` in evaluation mode with
gradients disabled. Absolute `int64` positions `[B, T]` must match
`state.positions`. The [AttentionState](../../../../core/model_state.py)
protocol accepts K and V shaped `[B, T, N, D]` on append. A read returns K
and V shaped `[B, S, N, D]` and a boolean validity mask `[B, S]`, where
`S` is the history width. TP uses the rank-local head count. The caller
owns the state.

**Gated DeltaNet.** Both backends use schema
`gated_delta.qkv_decay_beta_gated_rms_projection.v1`.
Call `module(hidden)` with zero dropout and matching
input/parameter dtype and device, with autocast disabled. The factory
arguments `head_dim` and `value_head_dim` set `D` and `D_v`, defaulting to
`H / N` and `D` respectively. Both implementations start from zero state
`[B, N, D, D_v]` for each training or prefill call. They expose no decode
cache.

## Compare attention training implementations

The [built-in declaration](../README.md#declare-a-built-in-comparison) on
`eager` defines `causal_attention_training` for workload
`attention.causal.training`. The candidates `sdpa`, `flash_attn` and
`flash_attn4` inherit it through
`causal_softmax_attention.v1`. The default uses FP32 `[2, 8, 64]`, four
heads and both biases. The manifest accepts `batch_size`, `sequence_length`,
`hidden_size`, `num_heads` and `dtype`. Use `case(bias=False)` in Python
to omit both biases.

The FlashAttention candidates require FP16/BF16, a compatible NVIDIA
device and a supported head width. Their factories and the comparison
share these shape limits. They do not accept cached decode. The `auto`
selector uses SDPA for this uncached call and adds no separate kernel.

The comparison measures a full causal training sequence with zero dropout
and no cache. `attention_state_shapes` defines the direct projection layout
and `attention_formula` checks the reference with explicit FP32 scores.
The runner compares the output, input gradient and each parameter gradient
using the same upstream gradient. See the
[attention comparison guide](../../../../../docs/benchmarking.md#compare-attention-training-implementations)
for a complete call.

### Check a parallel implementation against eager

Use the same `attention.causal.training` declaration for a logical reference
with training, prefill or decode operands. The training case measures full sequences. Eager projects the complete QKV and applies a
single global causal mask. Its score and softmax arithmetic is FP32 even
when the projections and result use FP64.

For a distributed training check, follow the
[four-rank CPU example](../../../../../tests/test_attention_parallel_reference.py).

1. Call `get_benchmark(gpt, "attention.causal.training").reference_outputs`
   on the complete hidden states and global weights with the full
   `output_gradient`, `num_heads`, `bias` and reference `dtype`. Compute the
   full backward before selecting any tokens. Earlier positions receive
   gradient contributions from later queries on other ranks.
2. Use [`project_parameters(module, weights)`](../../../../benchmarking/projection.py)
   for the candidate's local state. Its sharding declaration maps the three
   QKV row intervals, output projection columns and replicated bias.
3. Use [`attention_reference_tokens`](softmax.py) with group-local coordinates
   for the local input, cotangent and `project_reference(module, full, tokens=tokens)`.
   The resulting mapping contains the local output, input gradient and
   expected parameter gradients.
4. Sum candidate parameter gradients once across CP replicas. With SP, also
   sum the projection bias gradient across the TP row. Compare after those
   reductions. The projection helpers perform no communication.

TP alone replicates tokens. CP divides them into contiguous chunks and SP
subdivides each CP chunk along the TP row. For example, the first tensor
rank in the second context chunk owns tokens 6 through 8 of 12.

```python
from tierweave.modeling.gpt.components.attention.softmax import attention_reference_tokens

tokens = attention_reference_tokens(12, tp_size=2, tp_rank=0, cp_size=2, cp_rank=1, sequence_parallel=True)
assert tokens == slice(6, 9)
```

For Transformer Engine's `layout="dual_chunk_swap"`, the helper returns
explicit indices for the two mirrored chunks on each CP rank. This layout
requires an even local length and disables SP. For other layouts, pass a
slice or tuple of distinct global indices directly to `project_reference`.
This supports unequal local row counts in the reference. Native CP and SP
still require equal chunks. Keep full logical evaluation and projection
outside the timing of a distributed implementation.

For cached TP with replicated tokens, pass the complete history including
the latest query to `reference_outputs`. The `prefill` mode returns every
position and `decode` returns only the last position. Compare the latter
with the one-token result from the candidate's head-sharded cache. Replaying
the full prefix leaves the candidate's state untouched.

## Compare attention inference

The [inference comparison](inference.py) on `eager`, `sdpa`, `flash_attn`,
`flash_attn4` and `flashinfer` measures one local call. The first two
implementations support all modes. FlashAttention accepts uncached prefill.
FlashInfer requires an explicit paged cache. The model sees the same
`AttentionState` protocol as in normal inference.

The untimed eager reference receives the complete sequence and original
projection weights promoted to FP32 or FP64. Its final `sequence_length`
outputs correspond to the current query. Cached cases also compare all
stored keys and values in logical position order. See the
[CLI and Python examples](../../../../../docs/benchmarking.md#compare-attention-inference).

## Compare Gated DeltaNet implementations

The declaration on `gated_delta` defines `gated_delta_training` for workload
`attention.gated_delta`. Both `gated_delta` and `fla_gated_delta` share
`gated_delta.v1` and compare against the `functional` reference. The
default is FP32 training with shape `[2, 8, 64]`, four heads and biases.
Set `batch_size`, `sequence_length`, `hidden_size`, `num_heads`, `bias`,
`mode` and `dtype` in a manifest. The default is `D = D_v = H / N`.
In Python, `case` and `reference_outputs` also accept `head_dim`,
`value_head_dim`, `qk_norm_eps`, `scale` and `norm_eps`. Both reference
equations support rectangular state matrices when the two widths differ.
FLA requires FP16 or BF16, both widths in 16, 32, 64 or 128 and NVIDIA CUDA
with compute capability 8.0 or newer.

Each call starts from zero state and measures all projections, gates,
recurrence and output normalization. Training checks the output, input
gradient and every parameter gradient. Prefill checks the output alone.
Timed verification checks the reference against an independent CPU formula
that uses transposed state matrices.

## Attention execution

Select `build_tensor_context_parallel_attention` for joint TP × CP. Supply
the stage-local participant group in CP-major, TP-minor order and the local
TP row and CP column. The training invocation declares the full rectangle.
Each TP rank owns complete heads, three disjoint Q/K/V row intervals, and the
corresponding output-projection columns. It gathers K/V only for those heads
across its CP column. The query's global position includes its CP chunk offset.
TP rows sum the output projection. With `sequence_parallel=True`, each TP row
first gathers its CP chunk from consecutive sequence intervals, then
reduce-scatters the output back to those intervals. Inputs must have the same
nonempty local shape on every participant. Parameter gradients accumulate
across CP replicas through the caller's replica declarations.

SDPA and eager append K/V, read valid history and apply the causal mask.
The state may use paged or contiguous storage.
The default `auto` component uses the same SDPA training calculation and parameter
layout. In cached calls it consumes an integrated kernel only when the explicit
state advertises `supports_attention`; otherwise it uses the SDPA append/read
path. Backend availability and graph policy are resolved by the inference adapter
at preparation, without model mutation, native discovery in forward, or retries
after a kernel failure. Explicit `sdpa` and `eager` keep their fixed selections.
`flashinfer` keeps QKV/output projection math and declares a backend requirement.
Its native loading, CUDA checks, bounded workspaces and paged plan/run calls live
in the [inference backend](../../../../inference/backends/flashinfer.py).
Select the component through `use_components(attention="flashinfer")` or
`GPTComponents(attention="flashinfer")`. The component declares only the backend
identity and computation requirements. Workspace budgets belong to the
[inference adapter's backend options](../../../../inference/adapters/README.md).
The adapter binds that capability explicitly, with no silent fallback or request
state in the model. Optional bounded decode capture belongs to the inference and
runtime backends; see [native graphs](../../../../../docs/native_graphs.md).
GPU results require validation on the installed FlashInfer/CUDA pair.

`use_components(attention="flashinfer_fp8")` or `"flashinfer_nvfp4"` selects
low-precision QKV/output projections with FP16/BF16 external contracts. These
use the shared prepared-linear helper and
[modeling projection backend](../../../backends/flashinfer_linear.py), whose
prepared instances are owned by the inference adapter.
Their attention-core choice defaults to `attention_backend="sdpa"`; bind
`flashinfer_fp8_attention` or `flashinfer_nvfp4_attention` with
`functools.partial(..., attention_backend="flashinfer")` to select
the existing paged kernel. Projection precision does not select KV storage dtype.
SDPA/eager convert floating cache reads to query dtype; the FlashInfer core
currently requires query and KV dtype to match. These variants support
prefill/decode, not training or CP; see the
[projection backend guide](../../../../../docs/component_backends.md#flashinfer-low-precision-projections).

`flashinfer_fp8_quantized` and `flashinfer_nvfp4_quantized` select projections
whose ordinary parameter slots hold encoded payloads and explicit scales,
as described in the [shared component guide](../README.md). Their factory
arguments `input_dtype` and `output_dtype` independently choose FP16 or BF16;
attention does not accept encoded activations. Hidden width must be divisible
by 128. For each projection with output width `O` (`3H` or `H`), FP8 stores
an E4M3 `weight [O, H]` and FP32 `weight_scale [1]`. NVFP4 stores a packed
`uint8` `weight [O, H/2]`, E4M3 `weight_scale [O, H/16]` and FP32
`weight_global_scale [1]`. The projection prefix is `qkv.` or `projection.`.
See [physical projection slots](../utils.py). These formats leave KV
storage and softmax arithmetic unchanged.

Native and official PyTorch TP accept the same explicit cache protocol with
`sequence_parallel=False`. Tokens and output activations remain replicated;
QKV heads and output-projection columns are sharded. `cache_spec()` describes
rank-local heads, and `parallel_cache_head_range`/`parallel_cache_global_heads`
identify their global interval. `parallel_token_layout` declares the activation
layout. Cached calls reject SP before communication or cache writes; CP remains
unsupported. Complete-sequence TP/SP training retains its original behavior.

FA2/FA4, CP and TE wrappers have no historical cache argument. The local
FlashAttention factories do not provide CP.

TE CP keeps its QKV/output parameters, `core_attention` child and DualChunkSwap
layout declaration in the component. The
[native TE backend](../../../backends/transformer_engine.py) owns optional loading,
native core construction, CUDA/precision checks and the complete call with
auxiliary-stream ordering. Its
[training adapter](../../../../training/adapters/transformer_engine.py) owns
invocation completion and failure cleanup. Selection and supported modes are
unchanged; TE's internal fused CP protocol remains intact.

See [module parallelism](../../../../../docs/module_parallelism.md) for layout
and group ownership, [component backends](../../../../../docs/component_backends.md)
for implementation requirements, and [fused operations](../../../../../docs/fused_operations.md)
for complete forward/backward communication protocols.

## Distributed comparison

The built-in `parallel_attention` experiment (`attention.parallel`) uses the
complete causal sequence for the logical reference. Select the local boundary
with `layout`. Shapes describe global inputs. All ranks supply the same seed.

| Layout | Candidate | Local call |
| --- | --- | --- |
| `tp` | `tensor_parallel`, `torch_tensor_parallel` | Sharded heads, replicated tokens or contiguous SP tokens |
| `cp` | `context_parallel` | Contiguous sequence chunks |
| `tp_cp` | `tensor_context_parallel` | CP chunks with sharded heads and optional SP |
| `dual_chunk_swap` | `te_context_parallel` | Mirrored CP chunks, training on NCCL with BF16 or FP16 |

Set `sequence_parallel=True` for SP. The joint layout takes `tp_size` and
`case(resources={"tp_group": row, "cp_group": column})` with existing
native handles in CP-major, TP-minor order. The other layouts need only the
participant group. TE accepts `cp_comm_type` values `p2p`, `a2a` and `all_gather`.

The timed `functional` baseline reconstructs the full operands by summing
disjoint tiles, evaluates full attention, then selects local results. Native
timings include the module's communication and, in training, the CP parameter
and SP projection-bias gradient sums. The untimed CPU check also works without
a process group via `reference_outputs(rank=..., size=...)`. It compares
projected outputs, input gradients and all local parameter gradients.

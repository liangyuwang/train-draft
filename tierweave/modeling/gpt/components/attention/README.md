# Attention components

This directory implements the `attention` slot in the
[component registry](../README.md). The factory files represent different
mathematical families; equivalence comparisons stay within a family and use
matching configurations, weights and logical input layouts.

| File | Main entries and responsibility |
| --- | --- |
| [softmax.py](softmax.py) | `auto_attention`, `eager_attention`, `sdpa_attention`, adapted `flashinfer_attention`, `flashinfer_{fp8,nvfp4}_attention` and corresponding `_quantized_attention` factories, FlashAttention factories, native TP, CP and joint TP × CP, official PyTorch TP/SP and Transformer Engine CP |
| [gated_delta.py](gated_delta.py) | `gated_delta_attention` reference recurrence and `fla_gated_delta_attention` chunk-kernel implementation |
| [benchmark.json](benchmark.json) | Declare comparisons of full-sequence causal attention training against eager |
| [__init__.py](__init__.py) | Public attention factories |

Softmax attention projects Q/K/V, applies causal attention and projects the
output. Parallel implementations declare parameter and activation layouts;
callers provide process groups and partition CP/SP inputs. Local FlashAttention
factories do not provide CP. Consult the file's implementation index and each
registration for the selected mode, precision and group requirements.

## Compare attention training implementations

The [attention workload](../../../../../benchmarks/workloads/attention.py)
can also run directly from the repository root.

```python
import torch
from benchmarks.workloads.attention import attention_training_candidates, attention_training_case
from tierweave.benchmarking import run_benchmark

torch.set_num_threads(1)
case = attention_training_case(shape=(2, 64, 128), num_heads=4, bias=True,
                               dtype="float32", device="cpu", seed=2026)
report = run_benchmark(case, attention_training_candidates(), warmup=10, repeats=40)
for result in report.to_dict()["results"]:
    print(result["candidate"], result["status"], result["median_seconds"], result["p95_seconds"])
    for check in result["checks"]:
        print(check["name"], check["passed"], check["metrics"]["max_abs_error"])
```

Eager and SDPA both register `causal_softmax_attention.v1`. This case admits
implementations with the direct QKV and output projection layout and a matching
local training precision contract. Each receives the same full sequence,
projection parameters and upstream gradient. The causal mask, head count, bias selection
and zero dropout are fixed. Each sample includes both projections, causal
attention and first-order gradients for the input and every enabled parameter.
Numerical checks run outside the timed region and use eager as the reference.
The report gives each tensor's maximum absolute error and count of elements
outside the chosen `rtol` and `atol`.
See the [validation record](../../../../../docs/validation.md#local-attention-training-benchmark)
for a measured CPU comparison.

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

SDPA/eager accept explicit `positions` and the shared `AttentionState` computation
protocol in eval/no-grad calls. They append K/V, read valid history and compute
the causal mask; storage need not be paged. Full-sequence training is unchanged.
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
by 128. The QKV/output projection scales belong to the physical checkpoint schema,
and native projection preparation stays in that modeling backend. This does not add
quantized KV storage or quantize the softmax core.

Native and official PyTorch TP accept the same explicit cache protocol with
`sequence_parallel=False`. Tokens and output activations remain replicated;
QKV heads and output-projection columns are sharded. `cache_spec()` describes
rank-local heads, and `parallel_cache_head_range`/`parallel_cache_global_heads`
identify their global interval. `parallel_token_layout` declares the activation
layout. Cached calls reject SP before communication or cache writes; CP remains
unsupported. Complete-sequence TP/SP training retains its original behavior.

FA2/FA4, CP and TE wrappers still have no historical cache argument. Gated
DeltaNet uses its own recurrence, gates and per-head normalization; the reference
and FLA paths start each call at zero state and do not yet expose persistent state.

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

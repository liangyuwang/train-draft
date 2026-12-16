"""Causal softmax attention with local, context- and tensor-parallel implementations.

Math family: project Q/K/V, apply softmax(QK^T / sqrt(head_dim) + causal_mask)
to V, then project the result. Compare implementations with matching parameters,
head configuration, mask, dropout and positions, after mapping CP shards to the
same global sequence. Backend arithmetic may differ in floating-point rounding.

Implementation index (slot: attention; names are registry selections):
    auto -> auto_attention
        SDPA training; cached calls use an adapter-prepared attention capability
        when declared by the explicit state, otherwise SDPA append/read.
    sdpa -> sdpa_attention
        PyTorch SDPA; local CPU/CUDA; training/prefill/decode; explicit attention state.
    eager -> eager_attention
        PyTorch explicit causal reference; local CPU/CUDA full sequences;
        training/prefill/decode; explicit attention state; no communication.
    flashinfer -> flashinfer_attention
        FlashInfer prefill/decode requirement; adapted AttentionState execution;
        no native kernel loading, workspace, backward or CP in this component.
    flashinfer_fp8 / flashinfer_nvfp4 -> flashinfer_fp8_attention / flashinfer_nvfp4_attention
        Adapted low-precision QKV/output projections; FP16/BF16 boundaries;
        prefill/decode; SDPA or explicitly selected FlashInfer attention core.
    flashinfer_fp8_quantized / flashinfer_nvfp4_quantized
        Prequantized QKV/output payload and scale parameters; floating activation
        boundaries; SDPA or FlashInfer core; input/output dtype chosen separately.
    flash_attn -> flash_attention
        FlashAttention-2; local CUDA kernel; training/prefill; no CP.
    context_parallel -> build_context_parallel_attention
        PyTorch K/V exchange reference; equal contiguous shards;
        CPU/Gloo or CUDA/NCCL; explicit CP group/handle; training/prefill; dropout=0.
    tensor_parallel -> build_tensor_parallel_attention
        PyTorch SDPA; QKV heads/O columns sharded; SP on by default;
        CPU/Gloo or CUDA/NCCL; explicit TP group/handle; training/prefill/decode;
        explicit head-sharded attention state without SP; dropout=0.
    tensor_context_parallel -> build_tensor_context_parallel_attention
        Native TP-sharded heads with CP K/V exchange and optional SP on each TP row.
    torch_tensor_parallel -> build_torch_tensor_parallel_attention
        Official PyTorch DTensor Colwise/RowwiseParallel and SDPA; same local
        parameters and canonical shards; CPU/Gloo or CUDA/NCCL; explicit TP
        group/handle; SP on by default; training/prefill/decode; cached calls without SP.
    flash_attn4 -> flash_attention4
        FlashAttention-4 CuTe; local CUDA kernel; training/prefill;
        NVIDIA GPU; dropout=0; no CP.
    te_context_parallel -> build_transformer_engine_attention
        Transformer Engine CP; CUDA/NCCL; equal DualChunkSwap shards;
        training only; explicit group/handle and TE training adapter;
        p2p/all_gather/a2a; dropout=0; no FP8.

Helpers: attention_reference_tokens maps global eager results to CP/SP token rows.
_attention shares auto/SDPA/eager construction; _check_flash_attention_input
and _check_flash_attention_tensor guard FA inputs; _check_flash_attention4_tensor
adds FA4 checks. _causal_context_attention exchanges K/V for CP and joint TP × CP;
_AttentionMesh validates and binds the TP rows and CP columns. Native TE preparation and
execution live in modeling/backends/transformer_engine.py. Training communication
binding lives in training/adapters/parallel.py and transformer_engine.py.

TP shards QKV/projection weights and declares their global coordinates; other
implementations keep complete parameters. Callers partition CP/SP inputs;
local FA wrappers do not provide CP. SDPA/eager, TP without SP and FlashInfer accept
explicit historical KV; the other wrappers remain full-sequence. Dependencies load only at construction;
exact versions, dtypes and shape limits are in each register_component record.
Factories declare QKV/projection weights, optional biases and quantized scale
slots as direct contiguous parameters; the TE core remains parameter-free.
SDPA/eager read floating KV storage into query dtype. FlashInfer's adapter checks
its stricter query/cache dtype requirement; quantized projections do not imply FP8 KV.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping

from ...config import GPTConfig
from ....backends.transformer_engine import TransformerEngineCPBackend
from .....core.model_state import AttentionState, KVCacheSpec
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from .....core.communication import GroupSpec
from .....core.tensors import TensorSpec
from .....communication.binding import BoundCommunication, bind_communication
from .....communication.backends.torch_distributed import group_device
from ..contracts import ComponentCommunication
from ..declarations import low_precision_comparison, matmul_metrics
from ..precision_recipes import _channel, _matching_contracts
from ..registry import BenchmarkExemption, ComponentBenchmark, ComponentComparison, register_component
from ..utils import (
    _validate_process_group,
    _parameter_check_values, _prepared_linear, _quantized_contracts, _quantized_linear,
)


CAUSAL_SOFTMAX_OPERATION = "causal_softmax_attention.v1"
_FA2_CAPABILITY_MAJORS = (8, 9)
_FA4_CAPABILITY_MAJORS = (9, 10)


def _flash_config_issue(name: str, config: GPTConfig) -> str | None:
    head_size = config.hidden_size // config.num_heads
    if name == "flash_attn":
        if head_size > 256 or (head_size > 192 and config.dropout != 0):
            return "flash_attn requires head dimension <= 256 and dropout=0 for dimensions > 192"
    elif name == "flash_attn4":
        if not 8 <= head_size <= 128 or head_size % 8:
            return "flash_attn4 requires head dimension 8..128 divisible by 8"
        if config.dropout != 0:
            return "flash_attn4 requires dropout=0; its public training API has no dropout argument"
    return None


def check_attention_candidate(name: str, torch: Any, *, config: GPTConfig) -> tuple[str, str] | None:
    """Check optional local kernels on the target device before constructing a module or block."""
    if name not in ("flash_attn", "flash_attn4"):
        return None
    issue = _flash_config_issue(name, config)
    if issue is not None:
        return "not_applicable", issue
    majors = _FA2_CAPABILITY_MAJORS if name == "flash_attn" else _FA4_CAPABILITY_MAJORS
    if torch.version.hip is not None or torch.cuda.get_device_capability()[0] not in majors:
        return "unavailable", f"{name} requires NVIDIA CUDA with compute capability major in {majors}"
    return None


def attention_state_shapes(config: GPTConfig) -> dict[str, tuple[int, ...]]:
    """Canonical direct QKV and output projection parameters."""
    width = config.hidden_size
    shapes = {}
    for projection, outputs in (("qkv", 3 * width), ("projection", width)):
        shapes[f"{projection}.weight"] = (outputs, width)
        if config.bias:
            shapes[f"{projection}.bias"] = (outputs,)
    return shapes


def attention_reference_tokens(
    sequence_length: int, *, tp_size: int = 1, tp_rank: int = 0, cp_size: int = 1, cp_rank: int = 0,
    sequence_parallel: bool = False, layout: str = "contiguous",
) -> slice | tuple[int, ...]:
    """Map global sequence positions to one local call using group-local ranks.

    TP alone replicates tokens. CP splits the sequence first, then SP splits
    each CP chunk across its TP row. DualChunkSwap pairs two mirrored chunks
    per CP rank. Apply this selection *after* full causal attention and its
    backward so every rank observes all required history and contributions.
    """
    if type(sequence_length) is not int or sequence_length < 1:
        raise ValueError("sequence_length must be a positive integer")
    for axis, size, rank in (("tp", tp_size, tp_rank), ("cp", cp_size, cp_rank)):
        if type(size) is not int or type(rank) is not int or not 0 <= rank < size:
            raise ValueError(f"Expected 0 <= {axis}_rank < {axis}_size with integer coordinates")
    if type(sequence_parallel) is not bool:
        raise TypeError("sequence_parallel must be a bool")
    if layout == "dual_chunk_swap":
        if sequence_parallel:
            raise ValueError("DualChunkSwap requires CP without sequence parallelism")
        width, remainder = divmod(sequence_length, 2 * cp_size)
        if remainder:
            raise ValueError("DualChunkSwap requires sequence_length divisible by twice the CP size")
        start = cp_rank * width
        stop = sequence_length - start
        return (*range(start, start + width), *range(stop - width, stop))
    if layout != "contiguous":
        raise ValueError("layout must be contiguous or dual_chunk_swap")
    parts = tp_size if sequence_parallel else 1
    width, remainder = divmod(sequence_length, cp_size * parts)
    if remainder:
        raise ValueError("Contiguous attention requires equal CP and SP sequence chunks")
    start = (cp_rank * parts + (tp_rank if sequence_parallel else 0)) * width
    return slice(start, start + width)


def attention_formula(hidden, weights, *, num_heads):
    """Uncached, dropout-free causal attention with explicit FP32 scores."""
    import torch
    from torch.nn.functional import linear

    projected = linear(hidden, weights["qkv.weight"], weights.get("qkv.bias"))
    q, k, v = (part.unflatten(-1, (num_heads, -1)).transpose(1, 2)
               for part in projected.chunk(3, dim=-1))
    scores = (q.float() @ k.float().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    length = hidden.shape[1]
    future = torch.ones((length, length), device=scores.device, dtype=torch.bool).triu(1)
    probabilities = scores.masked_fill(future, -float("inf")).softmax(-1)
    attended = (probabilities.to(v.dtype) @ v).transpose(1, 2).flatten(2)
    return linear(attended, weights["projection.weight"], weights.get("projection.bias"))


def attention_macs(shape, history_length=0):
    """QKV and O for new queries, plus QK and PV over visible causal pairs."""
    batch, length, width = shape
    pairs = history_length * length + length * (length + 1) // 2
    return batch * width * (4 * length * width + 2 * pairs)


def _causal_inputs(shape, *, num_heads=4, bias=True):
    batch, length, width = shape

    def metrics(*, mode, dtype, history_length=0):
        queries = batch, length - history_length, width
        work = attention_macs(queries, history_length)
        return matmul_metrics(queries, work, "QKV, output and visible causal QK/PV", mode=mode)

    config = GPTConfig(vocab_size=1, max_seq_len=length, num_layers=1, hidden_size=width,
                       num_heads=num_heads, bias=bias, dropout=0.0)
    return dict(config=config, state_shapes=attention_state_shapes(config), weight_scale=width ** -0.5,
                formula=partial(attention_formula, num_heads=num_heads),
                check_candidate=partial(check_attention_candidate, config=config),
                parameter_schema="attention.qkv_projection.v1",
                parameter_layout_recipe="attention.qkv_projection.direct.v1",
                conditions={"num_heads": num_heads, "bias": bias, "dropout": config.dropout,
                            "causal": True, "cache": False},
                metrics=metrics,
                timing_scope="completed local full-sequence causal attention")


_CAUSAL_BENCHMARK = ComponentBenchmark(
    name="causal_attention_training", workload="attention.causal.training", reference="eager",
    modes=("training",), reference_modes=("training", "prefill", "decode"), inputs=_causal_inputs,
    defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "num_heads": 4, "dtype": "float32"},
)


def _inference_inputs(**settings):
    from .inference import _inference_inputs as prepare

    return prepare(**settings)


CAUSAL_INFERENCE = ComponentComparison(
    name="causal_attention_inference", workload="attention.causal.inference", reference="eager",
    logical="attention.causal.training", inputs=_inference_inputs,
    defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 256, "num_heads": 4, "bias": True,
              "dtype": "float32", "mode": "prefill", "cache": False, "history_length": 0, "page_size": 8},
)


def _parallel_attention_inputs(*, layout="tp", sequence_parallel=False, tp_size=0, cp_comm_type="p2p", **settings):
    from ..parallel_inputs import _Partition, parallel_inputs

    if settings["mode"] == "decode":
        raise ValueError("Parallel attention requires training or prefill")
    if layout is None:
        layout = "tp"
    if layout not in ("tp", "cp", "tp_cp", "dual_chunk_swap"):
        raise ValueError("Unknown attention layout")
    if sequence_parallel and layout not in ("tp", "tp_cp"):
        raise ValueError("Sequence parallelism requires a TP axis")
    if (layout == "tp_cp" and tp_size < 2) or (layout != "tp_cp" and tp_size != 0):
        raise ValueError("Set tp_size only for a TP × CP rectangle")
    dual = layout == "dual_chunk_swap"
    if cp_comm_type not in ("p2p", "a2a", "all_gather") or (cp_comm_type != "p2p" and not dual):
        raise ValueError("CP communication selection requires DualChunkSwap")
    axis = "cp" if dual else layout

    def partition(config, hidden, weights, rank, size):
        tp = tp_size if axis == "tp_cp" else size if axis == "tp" else 1
        if axis == "tp_cp" and (tp >= size or size % tp):
            raise ValueError("tp_cp requires nontrivial TP and CP axes forming a rectangle")
        cp_rank, tp_rank = divmod(rank, tp)
        tokens = ...
        if axis != "tp" or sequence_parallel:
            tokens = (slice(None), attention_reference_tokens(
                hidden.shape[1], tp_size=tp, tp_rank=tp_rank, cp_size=size // tp, cp_rank=cp_rank,
                sequence_parallel=sequence_parallel, layout="dual_chunk_swap" if dual else "contiguous"))
        indices = dict.fromkeys(weights, ...)
        if tp > 1:
            if config.num_heads % tp:
                raise ValueError("Attention heads must be divisible by TP size")
            width = config.hidden_size
            step = width // tp
            shard = slice(tp_rank * step, (tp_rank + 1) * step)
            rows = [offset + i for offset in (0, width, 2 * width) for i in range(shard.start, shard.stop)]
            for key in weights:
                if key.startswith("qkv."):
                    indices[key] = rows
            indices["projection.weight"] = (slice(None), shard)
        return _Partition(tokens, indices, token_source=sequence_parallel or tp_rank == 0, weight_source=cp_rank == 0)

    def configure(name, adapter, communication, resources, config):
        if (adapter == "transformer_engine") != dual:
            return f"{name} does not use the requested CP token order"
        kwargs = {}
        groups = {"tp": communication, "cp": communication}
        if axis in ("tp", "tp_cp"):
            kwargs["sequence_parallel"] = sequence_parallel
        if axis == "tp_cp":
            for direction in ("tp", "cp"):
                handle = resources.get(f"{direction}_group")
                if handle is None:
                    return "tp_cp requires caller-owned tp_group and cp_group resources"
                groups[direction] = bind_communication(handle, operations=("all_reduce",))
                kwargs[f"{direction}_group"] = groups[direction].group_spec
                kwargs[f"{direction}_process_group"] = handle
        if dual:
            kwargs["cp_comm_type"] = cp_comm_type
        reductions = []
        if axis in ("cp", "tp_cp"):
            reductions.append((groups["cp"], ...))
        if sequence_parallel and config.bias:
            reductions.append((groups["tp"], ("projection.bias",)))
        return kwargs, reductions

    return parallel_inputs(axis=axis, partition=partition, configure=configure, **settings)


_PARALLEL_ATTENTION = ComponentComparison(
    name="parallel_attention", workload="attention.parallel", logical="attention.causal.training",
    reference="functional", inputs=_parallel_attention_inputs,
    backends=("gloo", "nccl"),
    defaults={"batch_size": 2, "sequence_length": 12, "hidden_size": 96, "num_heads": 12, "bias": True,
              "mode": "training", "dtype": "float32", "layout": "tp", "sequence_parallel": False,
              "tp_size": 0, "cp_comm_type": "p2p"},
)


def _check_cache_call(module: Any, hidden: Any, positions: Any, cache: AttentionState,
                      config: GPTConfig, *, num_heads: int | None = None) -> None:
    import torch

    if module.training or torch.is_grad_enabled():
        raise RuntimeError("Cached Attention requires eval and no_grad or inference_mode")
    if cache is None:
        raise TypeError("Cached Attention requires explicit computation state")
    state_positions = cache.positions
    if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
            or tuple(hidden.shape[:2]) != tuple(state_positions.shape)
            or hidden.shape[-1] != config.hidden_size
            or cache.spec.num_heads != (config.num_heads if num_heads is None else num_heads)
            or cache.spec.head_dim != config.hidden_size // config.num_heads
            or hidden.device != cache.device):
        raise ValueError("Attention input and state geometry and device must match")
    if (not isinstance(positions, torch.Tensor) or positions.shape != state_positions.shape
            or positions.dtype != state_positions.dtype or positions.device != state_positions.device
            or positions is not state_positions and not torch.equal(positions, state_positions)):
        raise ValueError("Cached Attention requires matching explicit state positions")


def _attention(config: GPTConfig, *, sdpa: bool, linear_factory: Callable[..., Any] | None = None,
               auto_cache: bool = False) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    linear = nn.Linear if linear_factory is None else linear_factory

    class CausalAttention(nn.Module):
        cache_spec_static = True
        supports_uncached_forward = True

        def __init__(self):
            super().__init__()
            self.qkv = linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def cache_spec(self, key):
            return KVCacheSpec(key, config.num_heads, config.hidden_size // config.num_heads)

        def forward(self, hidden, *, positions=None, cache=None):
            if cache is not None:
                _check_cache_call(self, hidden, positions, cache, config)
            batch, length, width = hidden.shape
            head_size = width // config.num_heads
            q, k, v = self.qkv(hidden).reshape(
                batch, length, 3, config.num_heads, head_size
            ).permute(2, 0, 3, 1, 4).unbind(0)
            dropout = config.dropout if self.training else 0.0
            if cache is not None:
                if auto_cache and getattr(cache, "supports_attention", False):
                    value = cache.attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
                    return self.projection(value.reshape(batch, length, width))
                cache.append(k.transpose(1, 2), v.transpose(1, 2))
                keys, values, valid = cache.read()
                k, v = keys.transpose(1, 2).to(q.dtype), values.transpose(1, 2).to(q.dtype)
                key_positions = torch.arange(keys.shape[1], device=hidden.device)
                allowed = valid[:, None, None, :] & (key_positions[None, None, None, :] <= positions[:, None, :, None])
                if sdpa:
                    value = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
                else:
                    scores = (q.float() @ k.float().transpose(-2, -1)) * (head_size ** -0.5)
                    probabilities = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1).to(v.dtype)
                    value = probabilities @ v
            elif sdpa:
                value = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=dropout)
            else:
                scores = (q.float() @ k.float().transpose(-2, -1)) * (head_size ** -0.5)
                future = torch.ones(length, length, device=hidden.device, dtype=torch.bool).triu(1)
                probabilities = scores.masked_fill(future, float("-inf")).softmax(dim=-1).to(v.dtype)
                value = F.dropout(probabilities, p=dropout, training=self.training) @ v
            return self.projection(value.transpose(1, 2).reshape(batch, length, width))

    module = CausalAttention()
    if auto_cache:
        module.cache_backend = "auto"
    return module


@register_component(
    "attention", "auto", benchmark_exemption=BenchmarkExemption("dispatch_only", ("sdpa", "flashinfer")),
    modes=("training", "prefill", "decode"), backend="torch",
    contracts=_matching_contracts(
        "tierweave.attention.auto", modes=("training", "prefill", "decode"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"}),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Training uses SDPA; cached calls use an explicitly prepared attention capability when available.",
                 "Otherwise cached calls append/read through SDPA; no native discovery or execution retry."),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def auto_attention(config: GPTConfig) -> Any:
    """SDPA with an adapter-selected integrated cached-attention capability."""
    module = declare_parameter_layout(_attention(config, sdpa=True, auto_cache=True), "attention.qkv_projection.direct.v1")
    return declare_forward_rng(module, config.dropout != 0)


@register_component(
    "attention", "sdpa", modes=("training", "prefill", "decode"), backend="torch",
    comparisons=(CAUSAL_INFERENCE,),
    operation=CAUSAL_SOFTMAX_OPERATION,
    contracts=_matching_contracts(
        "tierweave.attention.sdpa", modes=("training", "prefill", "decode"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"}),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Training uses full sequences; cached prefill/decode requires explicit attention state, eval and no_grad.",),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def sdpa_attention(config: GPTConfig) -> Any:
    module = declare_parameter_layout(_attention(config, sdpa=True), "attention.qkv_projection.direct.v1")
    return declare_forward_rng(module, config.dropout != 0)


@register_component(
    "attention", "eager", modes=("training", "prefill", "decode"), backend="torch",
    comparisons=(CAUSAL_INFERENCE,),
    operation=CAUSAL_SOFTMAX_OPERATION, benchmark=_CAUSAL_BENCHMARK,
    contracts=_matching_contracts(
        "tierweave.attention.eager", modes=("training", "prefill", "decode"),
        forward_guarantees=lambda dtype: {
            "qk_matmul_operands": "float32", "attention_scores": "float32", "softmax": "float32",
            "probabilities": dtype, "matmul_arithmetic": "backend_defined"},
        backward_guarantees={"softmax_operands": "float32", "matmul_arithmetic": "backend_defined"},
        constraints=("Q/K and softmax explicitly use float32 even for float64 inputs; probabilities cast to V dtype.",)),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Training uses full sequences; cached prefill/decode requires explicit attention state, eval and no_grad.",),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def eager_attention(config: GPTConfig) -> Any:
    """Explicit causal attention with the same parameter schema as SDPA."""
    module = declare_parameter_layout(_attention(config, sdpa=False), "attention.qkv_projection.direct.v1")
    return declare_forward_rng(module, config.dropout != 0)


@register_component(
    "attention", "flashinfer", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(CAUSAL_INFERENCE,),
    dependencies=("torch", "flashinfer-python"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts(
        "tierweave.attention.flashinfer", modes=("prefill", "decode"), dtypes=("float16", "bfloat16"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={},
        constraints=("Explicit matching NHD KV pages; cache dtype matches activation and weights.",)),
    constraints=("Explicit adapted AttentionState, eval and no_grad/inference_mode; no backward or CP.",
                 "NVIDIA CUDA FP16/BF16; shared query length, decode length one.",
                 "The inference backend owns batch plans and configurable GPU workspace.",),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def flashinfer_attention(config: GPTConfig) -> Any:
    """QKV/output projections with an explicitly adapted attention backend.

    The model declares backend requirements but never loads a native kernel,
    allocates workspace, or interprets page metadata. The inference adapter
    prepares FlashInfer and supplies its call-scoped AttentionState capability.
    """
    return declare_forward_rng(_flashinfer_attention(config), False)


def _flashinfer_attention(config: GPTConfig, *, linear_factory: Callable[..., Any] | None = None) -> Any:
    from torch import nn

    linear = nn.Linear if linear_factory is None else linear_factory

    class FlashInferAttention(nn.Module):
        cache_spec_static = True
        cache_backend = "flashinfer"

        def __init__(self):
            super().__init__()
            self.qkv = linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def cache_spec(self, key):
            return KVCacheSpec(key, config.num_heads, config.hidden_size // config.num_heads)

        def forward(self, hidden, *, positions=None, cache=None):
            _check_cache_call(self, hidden, positions, cache, config)
            q, k, v = self.qkv(hidden).reshape(
                *hidden.shape[:2], 3, config.num_heads, config.hidden_size // config.num_heads).unbind(2)
            attended = cache.attention(q, k, v)
            return self.projection(attended.reshape(*hidden.shape))

    return declare_parameter_layout(FlashInferAttention(), "attention.qkv_projection.direct.v1")


def _low_precision_attention(config: GPTConfig, implementation: str, attention_backend: str) -> Any:
    if attention_backend not in ("sdpa", "flashinfer"):
        raise ValueError("Low-precision attention_backend must be sdpa or flashinfer")
    linear = partial(_prepared_linear, backend=implementation)
    if attention_backend == "flashinfer":
        return _flashinfer_attention(config, linear_factory=linear)
    return declare_parameter_layout(_attention(config, sdpa=True, linear_factory=linear),
                                    "attention.qkv_projection.direct.v1")


def _quantized_attention(config, implementation, attention_backend, output_dtype, input_dtype):
    input_dtype = output_dtype if input_dtype is None else input_dtype
    if input_dtype not in ("float16", "bfloat16"):
        raise ValueError("Prequantized Attention currently requires floating activation inputs")
    if attention_backend not in ("sdpa", "flashinfer"):
        raise ValueError("Low-precision attention_backend must be sdpa or flashinfer")
    # The first projection consumes the module input; the output projection
    # consumes the floating attention-core result. Do not conflate the ports.
    def linear(inputs, outputs, *, bias):
        return _quantized_linear(inputs, outputs, bias=bias, backend=implementation, output_dtype=output_dtype,
                                 input_dtype=input_dtype if outputs == 3 * config.hidden_size else output_dtype)

    module = (_flashinfer_attention(config, linear_factory=linear) if attention_backend == "flashinfer"
              else _attention(config, sdpa=True, linear_factory=linear))
    module.component_input_dtype, module.component_output_dtype = input_dtype, output_dtype
    module.component_weight_dtype = "float8_e4m3fn" if implementation == "flashinfer_fp8" else "uint8"
    return declare_parameter_layout(module, f"attention.{implementation}.quantized.direct.v1")


def _low_precision_attention_inputs(*, mode, **settings):
    from ..low_precision import low_precision_inputs

    if mode != "prefill":
        raise ValueError("Uncached SDPA compares full-sequence prefill")
    setup = low_precision_inputs(mode=mode, **settings)
    setup["conditions"]["attention_backend"] = "sdpa"
    return setup


_LOW_PRECISION = low_precision_comparison(
    _CAUSAL_BENCHMARK, "attention", workload="attention.causal", inputs=_low_precision_attention_inputs, bias=True,
)


@register_component(
    "attention", "flashinfer_fp8_quantized", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_quantized_contracts("tierweave.attention.flashinfer_fp8_quantized", "flashinfer_fp8", encoded_inputs=False),
    parameter_schema="attention.fp8_qkv_projection_weight_scale.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="attention.flashinfer_fp8.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized FP8 projections; hidden width aligned to 128; floating activations and KV.",
                 "attention_backend selects sdpa or adapted flashinfer; this does not quantize attention-core arithmetic."),
)
def flashinfer_fp8_quantized_attention(config: GPTConfig, *, attention_backend: str = "sdpa",
                                       output_dtype: str = "bfloat16", input_dtype: str | None = None) -> Any:
    return _quantized_attention(config, "flashinfer_fp8", attention_backend, output_dtype, input_dtype)


@register_component(
    "attention", "flashinfer_nvfp4_quantized", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_quantized_contracts("tierweave.attention.flashinfer_nvfp4_quantized", "flashinfer_nvfp4", encoded_inputs=False),
    parameter_schema="attention.nvfp4_qkv_projection_weight_scales.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="attention.flashinfer_nvfp4.quantized.direct.v1",
    constraints=("NVIDIA GPU; prequantized NVFP4 projections; hidden width aligned to 128; floating activations and KV.",
                 "Linear group-16 scales and FP32 global dequant scales; no quantized KV or attention-core arithmetic."),
)
def flashinfer_nvfp4_quantized_attention(config: GPTConfig, *, attention_backend: str = "sdpa",
                                         output_dtype: str = "bfloat16", input_dtype: str | None = None) -> Any:
    return _quantized_attention(config, "flashinfer_nvfp4", attention_backend, output_dtype, input_dtype)


@register_component(
    "attention", "flashinfer_fp8", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.attention.flashinfer_fp8", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="attention.qkv_projection.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="attention.qkv_projection.direct.v1",
    constraints=("NVIDIA GPU; prepared projections with FP16/BF16 input, weight, output and KV.",
                 "attention_backend selects sdpa (default) or adapted flashinfer attention.",
                 "Projection alignment padding belongs to the backend."),
)
def flashinfer_fp8_attention(config: GPTConfig, *, attention_backend: str = "sdpa") -> Any:
    return _low_precision_attention(config, "flashinfer_fp8", attention_backend)


@register_component(
    "attention", "flashinfer_nvfp4", modes=("prefill", "decode"), backend="flashinfer",
    comparisons=(_LOW_PRECISION,),
    dependencies=("torch", "flashinfer-python>=0.7.6,<0.7.7"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    contracts=_matching_contracts("tierweave.attention.flashinfer_nvfp4", modes=("prefill", "decode"),
                                  dtypes=("float16", "bfloat16"), forward_guarantees={}, backward_guarantees={}),
    parameter_schema="attention.qkv_projection.v1", parameter_layout_kind="direct",
    parameter_layout_recipe="attention.qkv_projection.direct.v1",
    constraints=("NVIDIA GPU; prepared projections with FP16/BF16 input, weight, output and KV.",
                 "attention_backend selects sdpa (default) or adapted flashinfer attention.",
                 "Projection alignment padding belongs to the backend."),
)
def flashinfer_nvfp4_attention(config: GPTConfig, *, attention_backend: str = "sdpa") -> Any:
    return _low_precision_attention(config, "flashinfer_nvfp4", attention_backend)


def _check_flash_attention_input(name: str, hidden: Any, module: Any, config: GPTConfig) -> None:
    import torch
    from torch.distributed.tensor import DTensor

    if not isinstance(hidden, torch.Tensor):
        raise TypeError(f"{name} attention expects a Tensor")
    if any(isinstance(value, DTensor) for value in (hidden, *_parameter_check_values(module))):
        raise TypeError(f"{name} attention requires local tensors; DTensor communication needs an explicit adapter")
    if (hidden.ndim != 3 or hidden.shape[-1] != config.hidden_size
            or min(hidden.shape[:2]) < 1 or not hidden.is_floating_point()
            or hidden.layout != torch.strided):
        raise ValueError(f"{name} attention requires nonempty floating-point [batch, sequence, hidden_size] input")


def _check_flash_attention_tensor(qkv: Any) -> None:
    """Validate the CUDA kernel boundary, after any projection autocast."""
    import torch

    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("flash_attn attention requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("flash_attn attention requires FP16/BF16 QKV; use matching weights or autocast")
    if torch.cuda.get_device_capability(qkv.device)[0] not in _FA2_CAPABILITY_MAJORS:
        raise ValueError("flash_attn attention currently supports CUDA-capable NVIDIA GPUs")


@register_component(
    "attention", "flash_attn", modes=("training", "prefill"), backend="flash_attn",
    comparisons=(CAUSAL_INFERENCE,),
    operation=CAUSAL_SOFTMAX_OPERATION,
    contracts=_matching_contracts(
        "tierweave.attention.flash_attn2", modes=("training", "prefill"), dtypes=("float16", "bfloat16"),
        forward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"}),
    dependencies=("torch", "flash-attn>=2.5.5,<3"), devices=("cuda",), dtypes=("float16", "bfloat16"),
    constraints=("flash-attn >= 2.5.5; NVIDIA GPU",
                 "Head dimension <= 256; dimensions > 192 require dropout=0",
                 "Local Tensor parameters and full sequences; no CP or KV cache",
                 "First-order autograd; one backward per forward"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def flash_attention(config: GPTConfig) -> Any:
    """FlashAttention-2 training with the dense QKV/projection weight schema.

    This calls the public autograd-enabled packed-QKV API, not its KV-cache
    inference entry point. Construction imports the optional package only when
    selected. Parameters remain ordinary Linear weights; the kernel receives
    FP16/BF16 projections, including under CUDA autocast. No fallback or hidden
    parameter/sequence redistribution is performed.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    head_size = config.hidden_size // config.num_heads
    issue = _flash_config_issue("flash_attn", config)
    if issue is not None:
        raise ValueError(issue)

    try:
        from flash_attn import flash_attn_qkvpacked_func
    except (ImportError, OSError) as error:
        raise ImportError(
            "flash_attn attention requires a compatible optional flash-attn >= 2.5.5 CUDA installation"
        ) from error
    import torch
    from torch import nn

    class FlashAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            _check_flash_attention_input("flash_attn", hidden, self, config)
            batch, length, width = hidden.shape
            qkv = self.qkv(hidden).reshape(batch, length, 3, config.num_heads, head_size)
            _check_flash_attention_tensor(qkv)
            value = flash_attn_qkvpacked_func(
                qkv, dropout_p=config.dropout if self.training else 0.0, causal=True,
                deterministic=torch.are_deterministic_algorithms_enabled(),
            )
            return self.projection(value.reshape(batch, length, width))

    return declare_parameter_layout(FlashAttention(), "attention.qkv_projection.direct.v1")


def _causal_context_attention(q, k, v, communication):
    """Attend local queries to the globally ordered K/V of this CP column."""
    import torch
    from torch.nn import functional as F

    size = communication.group_spec.size
    # Packing K and V keeps their backwards in one collective on every rank.
    packed = torch.stack((k, v))
    if communication.backend == "gloo":
        # Gloo's all_gather backward in PyTorch 2.5 assumes subgroup-local
        # scatter roots are global. Native all-to-all works on strided columns;
        # the reverse exchange and expand's backward sum remote contributions.
        repeated = packed.unsqueeze(0).expand(size, *packed.shape).contiguous()
        gathered = communication.functional_all_to_all_single(torch.empty_like(repeated), repeated).unbind(0)
    else:
        gathered = communication.functional_all_gather(packed)
    keys, values = torch.cat(gathered, dim=3).unbind(0)
    length = q.shape[2]
    queries = communication.local_rank * length + torch.arange(length, device=q.device)
    history = torch.arange(size * length, device=q.device)
    return F.scaled_dot_product_attention(q, keys, values, attn_mask=history[None, :] <= queries[:, None])


@register_component(
    "attention", "context_parallel", modes=("training", "prefill"), backend="torch",
    comparisons=(_PARALLEL_ATTENTION,),
    contracts=_matching_contracts(
        "tierweave.attention.context_parallel", modes=("training", "prefill"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication",
            operations=("all_gather", "differentiable_all_gather", "differentiable_all_to_all"),
            group="cp", adapter="native", forward_protocol="tierweave.parallel.forward.v1",
            backward_protocol="tierweave.parallel.backward.v1", backends=("gloo", "nccl"),
            forward=(_channel("shape_metadata", "int64"), _channel("key_value", dtype)),
            backward=(_channel("key_value_gradient", dtype, reduction="sum"),),
            constraints=("Equal contiguous sequence shards; NCCL all-gather or Gloo all-to-all emulation.",
                         "Backward sums remote K/V gradient contributions; accumulation arithmetic is backend-defined.",
                         "Parameter replica reductions are caller-declared, outside this component."),
        ),)),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Explicit GroupSpec and native process_group required", "Equal contiguous sequence shards; dropout=0",
                 "All-gather KV reference; no KV cache or incremental decode"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def build_context_parallel_attention(
    config: GPTConfig, group: GroupSpec, process_group: Any, *,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """Map local [batch, sequence, hidden] shards to equally sharded outputs.

    Pass the existing GroupSpec and native handle directly. The required
    process_group argument may explicitly be None for initialized WORLD.
    Every rank must call forward/backward in the same order. Each local loss
    covers only that rank's query positions. Differentiable K/V exchange sums
    their remote gradient contributions; complete parameter gradients must
    subsequently be SUM-reduced over their actual replica group exactly once.
    Input slicing, loss normalization and parameter replica declarations belong
    to the caller. Dropout is excluded until distributed RNG semantics exist.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    if not isinstance(group, GroupSpec):
        raise TypeError("group must be a GroupSpec")
    if config.dropout != 0:
        raise ValueError("Context-parallel attention currently requires dropout=0")
    process_group = _validate_process_group(group, process_group)

    import torch
    import torch.distributed as dist
    from torch import nn
    backend = dist.get_backend(process_group)
    exchange = "differentiable_all_to_all" if backend == "gloo" else "differentiable_all_gather"
    communication = bind_communication(process_group, group_spec=group,
        operations=("all_gather", exchange), implementations=communication_implementations,
        topology=communication_topology)

    class ContextParallelAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_communication = communication
            self.parallel_signature = (
                f"cp_attention.v1;hidden={config.hidden_size};heads={config.num_heads};"
                f"bias={config.bias};dropout=0;layout=equal-contiguous-sequence;"
                f"backend={dist.get_backend(process_group)};kv=all-gather;"
                "parameters=replicated;parameter-gradients=local-contributions;"
                f"communication={communication.signature!r}"
            )

        def _check_shards(self, hidden):
            if not isinstance(hidden, torch.Tensor):
                raise TypeError("CP attention expects a Tensor sequence shard")
            # Exchange fixed-size metadata before the variable-size payload so
            # inconsistent Tensor shards fail on every participant together.
            shape = tuple(hidden.shape) if hidden.ndim == 3 else (-1, -1, -1)
            dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            dtype = dtypes.index(hidden.dtype) if hidden.dtype in dtypes else -1
            packet = torch.tensor((*shape, dtype, int(hidden.layout == torch.strided)),
                                  device=hidden.device, dtype=torch.int64)
            packets = [torch.empty_like(packet) for _ in range(group.size)]
            communication.all_gather(packets, packet)
            metadata = [tuple(value.tolist()) for value in packets]
            if any(item != metadata[0] for item in metadata[1:]):
                raise ValueError("CP attention requires equal batch/sequence/hidden shapes and dtypes across ranks")
            batch, length, width, dtype, strided = metadata[0]
            if batch < 1 or length < 1 or width != config.hidden_size or dtype < 0 or not strided:
                raise ValueError("CP attention requires nonempty floating-point [batch, local_sequence, hidden_size] shards")
            return batch, length, width

        def forward(self, hidden):
            if self.parallel_communication is not communication:
                raise RuntimeError("CP communication binding changed; rebuild the component")
            _validate_process_group(group, process_group)
            batch, length, width = self._check_shards(hidden)
            head_size = width // config.num_heads
            q, k, v = self.qkv(hidden).reshape(
                batch, length, 3, config.num_heads, head_size,
            ).permute(2, 0, 3, 1, 4).unbind(0)
            attended = _causal_context_attention(q, k, v, communication)
            return self.projection(attended.transpose(1, 2).reshape(batch, length, width))

    return declare_parameter_layout(ContextParallelAttention(), "attention.qkv_projection.direct.v1")


@register_component(
    "attention", "tensor_parallel", modes=("training", "prefill", "decode"), backend="torch",
    comparisons=(_PARALLEL_ATTENTION,),
    contracts=_matching_contracts(
        "tierweave.attention.tensor_parallel", modes=("training", "prefill", "decode"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication",
            operations=("all_gather", "all_gather_into_tensor", "reduce_scatter", "all_reduce"),
            group="tp", adapter="native", forward_protocol="tierweave.parallel.forward.v1",
            backward_protocol="tierweave.parallel.backward.v1", backends=("gloo", "nccl"),
            forward=(_channel("shape_metadata", "int64"), _channel("sequence_inputs", dtype),
                     _channel("projection_partials", dtype, reduction="sum")),
            backward=(_channel("output_gradients", dtype), _channel("input_gradients", dtype, reduction="sum")),
            constraints=("SP defaults on: sequence all-gather then SUM reduce-scatter; backward reverses these operations.",
                         "An explicit input_spec certifies fixed metadata collectively at construction; otherwise each forward checks it.",
                         "Without SP: replicated full-sequence input/output, output SUM and input-gradient SUM.",
                         "QKV rows and projection columns are disjoint TP shards, never parameter replicas.",
                         "Projection bias is added after reduction; SP bias gradients require external replica SUM.",
                         "Gloo uses all-reduce plus local slicing for reduce-scatter."),
        ),)),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Explicit GroupSpec and native process_group; num_heads divisible by TP size; dropout=0",
                 "Causal MHA with complete heads per rank; SDPA; CP=1; cached prefill/decode requires SP disabled",
                 "SP inputs/outputs are equal contiguous [batch, local_sequence, hidden] shards",
                 "First-order autograd; parameter synchronization and loss normalization are caller-declared"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def build_tensor_parallel_attention(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, sequence_parallel: bool = True,
    input_spec: TensorSpec | None = None,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """Shard QKV heads/O columns, enabling sequence parallelism by default.

    With SP, each rank supplies and receives its contiguous sequence interval.
    QKV is evaluated after gathering the sequence, and projection partials are
    SUM reduce-scattered before adding the replicated output bias. Without SP,
    inputs/outputs cover the full sequence and are replicas: each rank supplies
    the same output cotangent, not a TP-summed loss. Complete local QKV/O shard
    gradients must not be reduced across TP. SP projection-bias gradients are
    partial token contributions and need one external replica SUM; without SP
    they are already complete. This component never reduces parameter gradients.

    Distributed storage metadata describes the three noncontiguous global QKV
    row intervals and the contiguous O-column interval. Loading checkpoints or
    initializing corresponding global weight slices is caller-owned. The local
    physical layout remains contiguous and works with functional injection.

    An explicit ``input_spec`` prepares a fixed local [batch, sequence, hidden]
    shape/dtype specialization. All members must construct it collectively in
    the same order, supplying matching specs and attention configurations.
    Preparation checks those declarations once. Forward (including recompute)
    only checks local tensor metadata and the native process-group lifecycle;
    callers must uphold the agreed input contract on every rank. A different
    shape/dtype or process-group lifecycle requires a new specialization.
    Prepared Gloo inputs reside on CPU; NCCL inputs use the current CUDA device
    captured at construction. With ``input_spec=None``, standalone dynamic
    execution retains collective metadata validation on every forward.

    Cached eval/no-grad calls take explicit positions and AttentionState. Tokens
    are replicated and each rank stores only its local head interval. Sequence
    parallel cached calls are rejected before communication or cache writes.
    """
    return _build_tensor_parallel_attention(
        config, group, process_group, sequence_parallel=sequence_parallel, input_spec=input_spec,
        communication_implementations=communication_implementations,
        communication_topology=communication_topology,
    )


def _tensor_collectives(backend, sequence_parallel):
    if not sequence_parallel:
        return ("all_reduce",), {}
    # Gloo emulates sequence gather/scatter with equivalent registered operations.
    defaults = ({"all_gather_into_tensor": "torch_all_gather_concat", "reduce_scatter": "torch_all_reduce_slice"}
                if backend == "gloo" else {})
    return ("all_gather_into_tensor", "reduce_scatter"), defaults


@dataclass(frozen=True)
class _AttentionMesh:
    participants: BoundCommunication
    tensor: BoundCommunication
    context: BoundCommunication
    signature: tuple

    @classmethod
    def prepare(cls, config: GPTConfig, group: GroupSpec, process_group: Any,
                tp_group: GroupSpec, tp_process_group: Any, cp_group: GroupSpec,
                cp_process_group: Any, sequence_parallel: bool) -> _AttentionMesh:
        """Agree on actual native rows and columns before entering either axis."""
        import torch.distributed as dist

        handle = dist.group.WORLD if process_group is None else process_group
        if not dist.is_initialized() or not isinstance(handle, dist.ProcessGroup):
            raise ValueError("TP × CP requires an initialized native participant group on this rank")
        try:
            _validate_process_group(group, handle)
            participants = bind_communication(handle, group_spec=group, operations=("all_gather",))
            backend = participants.backend
            tp_handle = _validate_process_group(tp_group, tp_process_group)
            cp_handle = _validate_process_group(cp_group, cp_process_group)
            if any(dist.get_backend(axis) != backend for axis in (tp_handle, cp_handle)):
                raise ValueError("TP and CP must use the participant group's backend")
            if tp_group.size < 2 or cp_group.size < 2 or group.size != tp_group.size * cp_group.size:
                raise ValueError("TP × CP requires an orthogonal rectangle of nontrivial groups")
            row, column = divmod(dist.get_rank(handle), tp_group.size)
            if (tp_group.ranks != group.ranks[row * tp_group.size:(row + 1) * tp_group.size]
                    or cp_group.ranks != group.ranks[column::tp_group.size]):
                raise ValueError("TP rows and CP columns must match the CP-major participant group")
            if not isinstance(config, GPTConfig) or type(sequence_parallel) is not bool:
                raise ValueError("TP × CP requires a GPTConfig and boolean sequence_parallel")
            if config.num_heads % tp_group.size or config.dropout != 0:
                raise ValueError("TP × CP requires num_heads divisible by TP size and dropout=0")
            operations, selections = _tensor_collectives(backend, sequence_parallel)
            tensor = bind_communication(tp_handle, group_spec=tp_group, operations=operations,
                                        implementations=selections)
            exchange = "differentiable_all_to_all" if backend == "gloo" else "differentiable_all_gather"
            context = bind_communication(cp_handle, group_spec=cp_group, operations=(exchange,))
            declaration = (participants.signature, config.hidden_size, config.num_heads, config.bias, sequence_parallel,
                           tp_group.size, cp_group.size)
            record = (declaration, (tensor.signature, tp_handle.group_name), (context.signature, cp_handle.group_name))
        except (TypeError, ValueError, RuntimeError, AttributeError) as exc:
            record = str(exc)
        records = [None] * dist.get_world_size(handle)
        dist.all_gather_object(records, record, group=handle)
        for entry in records:
            if isinstance(entry, str):
                raise ValueError(f"Invalid TP × CP binding: {entry}")
        if any(entry[0] != records[0][0] for entry in records):
            raise ValueError("TP × CP declarations must agree across the participant group")
        rows = tuple(entry[1] for entry in records[::tp_group.size])
        columns = tuple(entry[2] for entry in records[:tp_group.size])
        if any(entry[1:] != (rows[i // tp_group.size], columns[i % tp_group.size]) for i, entry in enumerate(records)):
            raise ValueError("Members of each TP row and CP column must bind the same group and native handle")
        signature = (participants.signature, tuple(binding for binding, _ in rows),
                     tuple(binding for binding, _ in columns))
        return cls(participants, tensor, context, signature)


@register_component(
    "attention", "tensor_context_parallel", modes=("training", "prefill"), backend="torch",
    comparisons=(_PARALLEL_ATTENTION,),
    contracts=_matching_contracts(
        "tierweave.attention.tensor_context_parallel", modes=("training", "prefill"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="tierweave.communication", group="tp_cp", adapter="native",
            operations=("all_gather", "all_reduce", "all_gather_into_tensor", "reduce_scatter",
                        "differentiable_all_to_all", "differentiable_all_gather"),
            forward_protocol="tierweave.parallel.forward.v1", backward_protocol="tierweave.parallel.backward.v1",
            backends=("gloo", "nccl"),
            forward=(_channel("shape_metadata", "int64"), _channel("sequence_inputs", dtype),
                     _channel("key_value", dtype), _channel("projection_partials", dtype, reduction="sum")),
            backward=(_channel("output_gradients", dtype), _channel("key_value_gradient", dtype, reduction="sum"),
                      _channel("input_gradients", dtype, reduction="sum")),
            constraints=("The whole-block participant group covers every TP row and CP column.",
                         "K/V exchange and its adjoint run along CP columns for each TP head shard.",
                         "TP rows reduce projection outputs and input gradients, with optional sequence sharding."),
        ),)),
    dependencies=("torch",), devices=("cpu", "cuda"),
    constraints=("Equal contiguous CP chunks and dropout=0; num_heads divisible by TP size.",
                 "Full-sequence causal attention; parameter replica reductions are caller-declared."),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def build_tensor_context_parallel_attention(
    config: GPTConfig, *, group: GroupSpec, process_group: Any, tp_group: GroupSpec, tp_process_group: Any,
    cp_group: GroupSpec, cp_process_group: Any, sequence_parallel: bool = False,
) -> Any:
    """Shard heads on TP rows and attend across contiguous chunks on CP columns.

    Supply one participant rectangle in CP-major, TP-minor order and both
    existing native axis groups for this rank. Construction is collective on
    the rectangle. Each forward checks inputs there before exchanging payloads.
    With SP, each row first gathers its CP chunk from consecutive TP subchunks.
    Without SP, the chunk and its output cotangent are replicated across TP.
    All TP-local weight gradients need the CP replica SUM outside the block.
    """
    mesh = _AttentionMesh.prepare(config, group, process_group, tp_group, tp_process_group,
                                  cp_group, cp_process_group, sequence_parallel)
    return _build_tensor_parallel_attention(config, tp_group, tp_process_group, sequence_parallel=sequence_parallel,
                                            input_spec=None, mesh=mesh)


@register_component(
    "attention", "torch_tensor_parallel", modes=("training", "prefill", "decode"), backend="torch",
    comparisons=(_PARALLEL_ATTENTION,),
    contracts=_matching_contracts(
        "tierweave.attention.torch_tensor_parallel", modes=("training", "prefill", "decode"),
        forward_guarantees={"attention_arithmetic": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="torch.dtensor", operations=("tensor_parallel_linear",), opaque=True,
            group="tp", adapter="native", forward_protocol="tierweave.parallel.forward.v1",
            backward_protocol="tierweave.parallel.backward.v1", backends=("gloo", "nccl"),
            forward=(_channel("shape_metadata", "int64"), _channel("sequence_inputs", dtype),
                     _channel("projection_partials", dtype, reduction="sum")),
            backward=(_channel("output_gradients", dtype), _channel("input_gradients", dtype, reduction="sum")),
            constraints=("Official DTensor layout redistribution and autograd on the caller-owned TP group.",
                         "SP defaults on: sequence all-gather then SUM reduce-scatter; backward reverses these operations.",
                         "Without SP: replicated full-sequence input/output, output SUM and input-gradient SUM.",
                         "An explicit input_spec prepares metadata once; dynamic calls check it collectively.",
                         "QKV uses an internal rank-major execution view; canonical storage keeps three global row intervals.",
                         "Projection bias is added after reduction; SP bias gradients require external replica SUM."),
        ),)),
    dependencies=("torch>=2.5",), devices=("cpu", "cuda"),
    constraints=("Explicit GroupSpec and native process_group; num_heads divisible by TP size; dropout=0",
                 "Causal MHA with complete heads per rank; SDPA; CP=1; cached prefill/decode requires SP disabled",
                 "SP inputs/outputs are equal contiguous [batch, local_sequence, hidden] shards",
                 "Local ordinary parameters support functional injection; DTensor execution views are call-scoped",
                 "Parameter synchronization and loss normalization are caller-declared"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def build_torch_tensor_parallel_attention(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, sequence_parallel: bool = True,
    input_spec: TensorSpec | None = None,
) -> Any:
    """Use official PyTorch TP/SP with the native backend's storage contract.

    See ``build_tensor_parallel_attention`` for sequence, loss and parameter
    gradient semantics. The public parameters and checkpoint coordinates are
    identical. Only internal execution views use a rank-major QKV row order;
    those DTensors must never be interpreted as canonical global QKV weights.
    DeviceMesh and parallel styles are prepared once from the existing group.
    Current weights are wrapped without packing or copying at every invocation.
    """
    return _build_tensor_parallel_attention(
        config, group, process_group, sequence_parallel=sequence_parallel, input_spec=input_spec,
        torch_parallel=True,
    )


def _build_tensor_parallel_attention(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, sequence_parallel: bool,
    input_spec: TensorSpec | None, torch_parallel: bool = False, mesh: _AttentionMesh | None = None,
    communication_implementations: Mapping[str, str] | None = None,
    communication_topology: str = "unknown",
) -> Any:
    """Share mathematical configuration, input admission and canonical shards."""
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    if not isinstance(group, GroupSpec):
        raise TypeError("group must be a GroupSpec")
    if type(sequence_parallel) is not bool:
        raise TypeError("sequence_parallel must be a bool")
    if input_spec is not None and not isinstance(input_spec, TensorSpec):
        raise TypeError("input_spec must be a TensorSpec or None")
    if input_spec is None and config.dropout != 0:
        raise ValueError("Tensor-parallel attention currently requires dropout=0")
    if input_spec is None and config.num_heads % group.size:
        raise ValueError("Tensor-parallel attention requires num_heads divisible by TP group size")
    process_group = _validate_process_group(group, process_group)

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.autograd.function import once_differentiable
    from torch.nn import functional as F
    from .....core.parameter_sharding import (
        ParameterShard, ParameterShardingContract, declare_parameter_sharding,
    )

    rank = dist.get_rank(process_group)
    local_width = config.hidden_size // group.size
    local_heads = config.num_heads // group.size
    head_size = config.hidden_size // config.num_heads
    backend = dist.get_backend(process_group)
    if mesh is None:
        operations, selections = ((), {}) if torch_parallel else _tensor_collectives(backend, sequence_parallel)
        selections.update(communication_implementations or {})
        communication = bind_communication(process_group, group_spec=group,
            operations=("all_gather", *operations), implementations=selections, topology=communication_topology)
    else:
        communication = mesh.tensor
    participant_group = group if mesh is None else mesh.participants.group_spec
    participant_handle = process_group if mesh is None else mesh.participants.group
    metadata_communication = communication if mesh is None else mesh.participants
    binding = communication if mesh is None else mesh
    execution_device = group_device(backend, torch_module=torch) if mesh is not None or torch_parallel else None
    if torch_parallel:
        from torch.distributed.tensor import DTensor
    dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    prepared_device = None
    native_group = isinstance(process_group, dist.ProcessGroup)
    prepared_world = dist.group.WORLD if native_group else None

    def check_metadata(shape, dtype, strided, device, cache_requested=False):
        cache_flags = (int(cache_requested),) if mesh is not None else ()
        packet = torch.tensor((*shape, dtype, int(strided), int(sequence_parallel), config.hidden_size,
                               config.num_heads, int(config.bias), int(config.dropout == 0), *cache_flags),
                              device=device, dtype=torch.int64)
        packets = [torch.empty_like(packet) for _ in range(participant_group.size)]
        metadata_communication.all_gather(packets, packet)
        metadata = [tuple(value.tolist()) for value in packets]
        if mesh is not None and any(item[-1] for item in metadata):
            raise ValueError("TP × CP attention requires a full-sequence call without a KV cache")
        if any(item != metadata[0] for item in metadata[1:]):
            raise ValueError("TP attention requires equal input shapes, dtypes and attention/SP configuration across ranks")
        batch, length, width, dtype, strided = metadata[0][:5]
        if batch < 1 or length < 1 or width != config.hidden_size or dtype < 0 or not strided:
            raise ValueError("TP attention requires nonempty floating-point [batch, sequence, hidden_size] inputs")
        if config.dropout != 0:
            raise ValueError("Tensor-parallel attention currently requires dropout=0")
        if config.num_heads % group.size:
            raise ValueError("Tensor-parallel attention requires num_heads divisible by TP group size")
        return batch, length

    if input_spec is not None:
        if not isinstance(process_group, dist.ProcessGroup):
            raise TypeError("Prepared TP attention requires a native process group")
        prepared_device = execution_device if execution_device is not None else group_device(backend, torch_module=torch)
        shape = input_spec.shape if len(input_spec.shape) == 3 else (-1, -1, -1)
        check_metadata(shape, dtypes.index(getattr(torch, input_spec.dtype)), True, prepared_device)

    def gather_sequence(value):
        if group.size == 1:
            return value
        packed = value.transpose(0, 1).contiguous()
        output = packed.new_empty((packed.shape[0] * group.size, *packed.shape[1:]))
        communication.all_gather_into_tensor(output, packed)
        return output.transpose(0, 1).contiguous()

    def reduce_scatter_sequence(value):
        if group.size == 1:
            return value
        packed = value.transpose(0, 1).contiguous()
        output = packed.new_empty((packed.shape[0] // group.size, *packed.shape[1:]))
        communication.reduce_scatter_tensor(output, packed)
        return output.transpose(0, 1).contiguous()

    class GatherSequence(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return gather_sequence(value)

        @staticmethod
        @once_differentiable
        def backward(ctx, gradient):
            return reduce_scatter_sequence(gradient)

    class ReduceScatterSequence(torch.autograd.Function):
        @staticmethod
        def forward(ctx, value):
            return reduce_scatter_sequence(value)

        @staticmethod
        @once_differentiable
        def backward(ctx, gradient):
            return gather_sequence(gradient)

    from ..parallel_linear import make_tensor_parallel_reductions

    copy_to_parallel, reduce_from_parallel = make_tensor_parallel_reductions(communication, group.size)

    class TensorParallelAttention(nn.Module):
        cache_spec_static = mesh is None
        supports_uncached_forward = True

        def __init__(self):
            super().__init__()
            if torch_parallel:
                from ..parallel_linear import make_torch_parallel_linears

                self.qkv, self.projection = make_torch_parallel_linears(
                    config.hidden_size, local_width, config.bias, group, process_group, sequence_parallel,
                )
            else:
                self.qkv = nn.Linear(config.hidden_size, 3 * local_width, bias=config.bias)
                self.projection = nn.Linear(local_width, config.hidden_size, bias=config.bias)
            self.parallel_group = participant_group
            self.parallel_process_group = participant_handle
            self.parallel_communication = binding
            self.parallel_token_layout = "sequence_sharded" if sequence_parallel or mesh is not None else "replicated"
            self.parallel_cache_global_heads = config.num_heads
            self.parallel_cache_head_range = (rank * local_heads, (rank + 1) * local_heads)
            if mesh is not None:
                self.parallel_signature = repr(("tp_cp_attention.v1", config.hidden_size, config.num_heads,
                    config.bias, sequence_parallel, mesh.signature,
                    "mesh:metadata;tp:input;cp:causal_kv;tp:projection;backward:adjoints"))
            else:
                self.parallel_signature = (
                    f"tp_attention.v1;hidden={config.hidden_size};heads={config.num_heads};"
                    f"bias={config.bias};dropout=0;sp={sequence_parallel};backend={backend};"
                    "qkv=head-sharded;projection=column-sharded;projection-bias=replicated;"
                    f"input_spec={input_spec!r};communication={communication.signature!r}"
                )
            if torch_parallel:
                self.parallel_signature += f";implementation=torch_dtensor;torch={torch.__version__}"

        def cache_spec(self, key):
            # Geometry discovery also runs while composing training-only SP
            # models. Cached-call admission separately rejects that layout.
            if mesh is not None:
                raise ValueError("TP × CP attention requires a full-sequence call without a KV cache")
            return KVCacheSpec(key, local_heads, head_size)

        def _check_input(self, hidden, cache_requested):
            if self.parallel_communication is not binding:
                raise RuntimeError("TP communication binding changed; rebuild the component")
            if not isinstance(hidden, torch.Tensor) or hidden.is_nested:
                if mesh is not None:
                    return check_metadata((-1, -1, -1), -1, False, execution_device, cache_requested)
                raise TypeError("TP attention expects a Tensor")
            if torch_parallel and isinstance(hidden, DTensor):
                raise TypeError("Official TP attention expects an ordinary local Tensor, not a DTensor")
            # Native membership is immutable even for dynamic input shapes.
            # Only custom group bindings need membership rediscovery.
            if native_group:
                if not dist.is_initialized() or dist.group.WORLD is not prepared_world:
                    raise RuntimeError("Prepared TP process-group lifecycle changed; rebuild the component")
                if dist.get_rank(process_group) != rank:
                    raise ValueError("This rank is no longer a member of the prepared TP process group")
            else:
                _validate_process_group(group, process_group)
            if input_spec is not None:
                input_spec.check(hidden)
                if hidden.layout != torch.strided or hidden.device != prepared_device:
                    raise ValueError("Prepared TP attention requires strided inputs on its prepared device")
                return input_spec.shape[:2]
            shape = tuple(hidden.shape) if hidden.ndim == 3 else (-1, -1, -1)
            dtype = dtypes.index(hidden.dtype) if hidden.dtype in dtypes else -1
            strided = hidden.layout == torch.strided
            if torch_parallel or mesh is not None:
                # Validate device collectively before entering an axis-specific payload collective.
                return check_metadata(shape, dtype, strided and hidden.device == execution_device,
                                      execution_device, cache_requested)
            return check_metadata(shape, dtype, strided, hidden.device)

        def forward(self, hidden, *, positions=None, cache=None):
            if mesh is None and cache is not None:
                if sequence_parallel:
                    raise ValueError("Cached TP attention requires sequence_parallel=False")
                _check_cache_call(self, hidden, positions, cache, config, num_heads=local_heads)
            if torch.is_inference_mode_enabled():
                # Older PyTorch process-group workers write collective outputs
                # outside InferenceMode. Allocate ordinary no-grad tensors so
                # native and DTensor calls remain valid without copying weights
                # or activations.
                with torch.inference_mode(False), torch.no_grad():
                    return self._forward(hidden, positions=positions, cache=cache)
            return self._forward(hidden, positions=positions, cache=cache)

        def _forward(self, hidden, *, positions, cache):
            batch, length = self._check_input(hidden, cache_requested=cache is not None)
            if torch_parallel:
                projected_input = hidden
            else:
                projected_input = (GatherSequence.apply(hidden) if sequence_parallel
                                   else copy_to_parallel(hidden))
            full_length = length * group.size if sequence_parallel else length
            q, k, v = self.qkv(projected_input).reshape(
                batch, full_length, 3, local_heads, head_size,
            ).permute(2, 0, 3, 1, 4).unbind(0)
            if mesh is not None:
                attended = _causal_context_attention(q, k, v, mesh.context)
            elif cache is None:
                attended = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
            else:
                cache.append(k.transpose(1, 2), v.transpose(1, 2))
                keys, values, valid = cache.read()
                k, v = keys.transpose(1, 2).to(q.dtype), values.transpose(1, 2).to(q.dtype)
                key_positions = torch.arange(keys.shape[1], device=hidden.device)
                allowed = valid[:, None, None, :] & (key_positions[None, None, None, :] <= positions[:, None, :, None])
                attended = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=0.0)
            attended = attended.transpose(1, 2).reshape(batch, full_length, local_width)
            if torch_parallel:
                output = self.projection(attended)
            else:
                partial = F.linear(attended, self.projection.weight)
                output = (ReduceScatterSequence.apply(partial) if sequence_parallel
                          else reduce_from_parallel(partial))
            return output if self.projection.bias is None else output + self.projection.bias

    module = declare_parameter_layout(TensorParallelAttention(), "attention.qkv_projection.direct.v1")
    start, stop = rank * local_width, (rank + 1) * local_width
    qkv_ranges = tuple((index * config.hidden_size + start, index * config.hidden_size + stop)
                       for index in range(3))
    shards = [ParameterShard("qkv.weight", (3 * config.hidden_size, config.hidden_size), 0, qkv_ranges),
              ParameterShard("projection.weight", (config.hidden_size, config.hidden_size), 1, ((start, stop),))]
    if config.bias:
        shards.extend((ParameterShard("qkv.bias", (3 * config.hidden_size,), 0, qkv_ranges),
                       ParameterShard("projection.bias", (config.hidden_size,),
                                      gradient_reduction="sum" if sequence_parallel else "none")))
    module = declare_parameter_sharding(module, ParameterShardingContract(group, rank, tuple(shards)))
    return declare_forward_rng(module, False)


def _check_flash_attention4_tensor(qkv: Any) -> None:
    """Check the native kernel boundary after projection/autocast."""
    import torch

    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("flash_attn4 attention requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("flash_attn4 attention requires FP16/BF16 QKV; use matching weights or autocast")
    if torch.cuda.get_device_capability(qkv.device)[0] not in _FA4_CAPABILITY_MAJORS:
        raise ValueError("flash_attn4 attention currently supports CUDA-capable NVIDIA GPUs")
    if qkv.device.index != torch.cuda.current_device():
        raise ValueError("flash_attn4 attention requires the input device to be the current CUDA device")


@register_component(
    "attention", "flash_attn4", modes=("training", "prefill"), backend="flash_attn4",
    comparisons=(CAUSAL_INFERENCE,),
    operation=CAUSAL_SOFTMAX_OPERATION,
    contracts=_matching_contracts(
        "tierweave.attention.flash_attn4", modes=("training", "prefill"), dtypes=("float16", "bfloat16"),
        forward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"}),
    dependencies=("torch", "flash-attn-4>=4.0.0b28,<4.1"), devices=("cuda",),
    dtypes=("float16", "bfloat16"),
    constraints=("NVIDIA GPU; input on the current CUDA device",
                 "Head dimension 8..128, divisible by 8; dropout=0",
                 "Local Tensor parameters and full sequences; no CP or KV cache",
                 "First-order autograd; one backward per forward"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def flash_attention4(config: GPTConfig) -> Any:
    """Use the public CuTe autograd API with unchanged dense weight layout.

    The optional package is loaded only when this factory is selected. Its
    ``flash_attn_func`` takes separate [batch, sequence, heads, head_dim] Q/K/V
    and returns (output, logsumexp). The supported subset uses causal MHA with
    no dropout, no distributed collectives and no persistent cache. Configure
    the current CUDA device before execution, as required by upstream's device
    architecture selection. No fallback kernel is selected implicitly.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    head_size = config.hidden_size // config.num_heads
    issue = _flash_config_issue("flash_attn4", config)
    if issue is not None:
        raise ValueError(issue)

    try:
        from flash_attn.cute import flash_attn_func
    except (ImportError, OSError) as error:
        raise ImportError(
            "flash_attn4 attention requires a compatible optional flash-attn-4 >= 4.0.0b28 installation"
        ) from error
    import torch
    from torch import nn

    class FlashAttention4(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            _check_flash_attention_input("flash_attn4", hidden, self, config)
            batch, length, width = hidden.shape
            qkv = self.qkv(hidden).reshape(batch, length, 3, config.num_heads, head_size)
            _check_flash_attention4_tensor(qkv)
            q, k, v = qkv.unbind(2)
            result = flash_attn_func(
                q, k, v, causal=True,
                deterministic=torch.are_deterministic_algorithms_enabled(),
            )
            # Do not unpack a Tensor: batch size two would silently appear to
            # satisfy a two-value unpack after an incompatible upstream change.
            if not isinstance(result, tuple) or len(result) != 2:
                raise RuntimeError("flash_attn4 requires flash_attn.cute.flash_attn_func returning (output, logsumexp)")
            value, _ = result
            if (not isinstance(value, torch.Tensor) or value.shape != q.shape
                    or value.dtype != q.dtype or value.device != q.device):
                raise RuntimeError("flash_attn4 returned an incompatible output shape, dtype or device")
            return self.projection(value.reshape(batch, length, width))

    return declare_parameter_layout(FlashAttention4(), "attention.qkv_projection.direct.v1")


def _check_te_tensor(hidden: Any, config: GPTConfig, module: Any) -> None:
    import torch

    local_types = (torch.Tensor, torch.nn.Parameter)
    if type(hidden) not in local_types or any(type(value) not in local_types for value in _parameter_check_values(module)):
        raise TypeError("te_context_parallel requires local tensors and parameters; implicit DTensor communication is unsupported")
    if (hidden.ndim != 3 or hidden.shape[-1] != config.hidden_size
            or min(hidden.shape[:2]) < 1 or hidden.shape[1] % 2
            or not hidden.is_floating_point() or hidden.layout != torch.strided):
        raise ValueError("te_context_parallel requires nonempty [batch, even_local_sequence, hidden_size] DualChunkSwap shards")


@register_component(
    "attention", "te_context_parallel", modes=("training",), backend="transformer_engine",
    comparisons=(_PARALLEL_ATTENTION,),
    contracts=_matching_contracts(
        "tierweave.attention.transformer_engine_cp", modes=("training",), dtypes=("float16", "bfloat16"),
        forward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        communication=lambda dtype: (ComponentCommunication(
            implementation="transformer_engine.context_parallel", operations=("context_parallel_attention",), opaque=True,
            group="cp", adapter="transformer_engine", backends=("nccl",),
            forward_protocol="tierweave.transformer_engine.cp.forward.v1",
            backward_protocol="tierweave.transformer_engine.cp.backward.v1",
            forward=(_channel("attention_values", dtype),),
            backward=(_channel("attention_gradients", dtype),),
            constraints=("Caller-owned CP group; equal DualChunkSwap shards; p2p, all_gather or a2a selected at construction.",
                         "TE owns internal exchange packing and gradient reductions; accumulation is backend-defined.",
                         "Parameter replica reductions are caller-declared, outside this component."),
        ),)),
    dependencies=("torch", "transformer-engine[pytorch]>=2.21,<2.22"),
    devices=("cuda",), dtypes=("float16", "bfloat16"),
    constraints=("Explicit GroupSpec and NCCL handle with at least two ranks; CUDA required at construction",
                 "Equal DualChunkSwap BSHD shards, not contiguous sequence shards; dropout=0",
                 "Head dimension a multiple of 8 and <=256; a2a requires heads divisible by CP size",
                 "p2p, all_gather or a2a; TE selects a supported FlashAttention/cuDNN backend",
                 "Requires the Transformer Engine training invocation/completion adapter",
                 "No FP8, calibration, quantized parameters, KV cache or inference"),
    parameter_schema="attention.qkv_projection.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="attention.qkv_projection.direct.v1",
)
def build_transformer_engine_attention(
    config: GPTConfig, group: GroupSpec, process_group: Any, *, cp_comm_type: str = "p2p", cp_stream: Any = None,
) -> Any:
    """Reuse TE 2.21's public DotProductAttention and complete parameter replicas.

    group is the existing GroupSpec; process_group is its caller-owned native
    handle (an explicit None denotes initialized WORLD).
    The caller partitions each global sequence into 2P equal chunks. Rank r
    supplies chunks r and 2P-1-r, concatenated in that order, and receives outputs
    for those same positions. This factory neither scatters nor reorders input.
    Use make_transformer_engine_invocation_factory and its fused implementations
    when adapting to training; parameter replica SUM remains caller-declared.
    """
    if not isinstance(config, GPTConfig):
        raise TypeError("config must be a GPTConfig")
    if not isinstance(group, GroupSpec):
        raise TypeError("group must be a GroupSpec")
    if cp_comm_type not in ("p2p", "all_gather", "a2a"):
        raise ValueError("cp_comm_type must be p2p, all_gather or a2a")
    head_size = config.hidden_size // config.num_heads
    if config.dropout != 0 or head_size % 8 or head_size > 256:
        raise ValueError("te_context_parallel requires dropout=0 and head dimension divisible by 8 and <=256")
    if group.size < 2 or (cp_comm_type == "a2a" and config.num_heads % group.size):
        raise ValueError("te_context_parallel requires at least two ranks; a2a requires heads divisible by CP size")
    process_group = _validate_process_group(group, process_group)

    from torch import nn

    backend = TransformerEngineCPBackend(
        process_group, group.ranks, cp_comm_type=cp_comm_type, cp_stream=cp_stream,
    )

    class TransformerEngineAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
            self.projection = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)
            self.core_attention = backend.build_attention(num_heads=config.num_heads, head_size=head_size)
            self.parallel_group = group
            self.parallel_process_group = process_group
            self.parallel_stream = backend.stream
            self.parallel_adapter = "transformer_engine"
            self.parallel_signature = (
                f"te_cp_attention.v1;te={backend.version};hidden={config.hidden_size};heads={config.num_heads};"
                f"bias={config.bias};dropout=0;layout=dual-chunk-swap-bshd;comm={cp_comm_type};"
                "backend=te-policy;precision=fp16-bf16;parameters=replicated;"
                "parameter-gradients=local-contributions;completion=te-adapter.v1"
            )

        def forward(self, hidden):
            _validate_process_group(group, process_group)
            backend.check_precision()
            _check_te_tensor(hidden, config, self)
            batch, length, width = hidden.shape
            qkv = self.qkv(hidden).reshape(batch, length, 3, config.num_heads, head_size)
            attended = backend.run(self.core_attention, qkv)
            return self.projection(attended.reshape(batch, length, width))

    return declare_parameter_layout(TransformerEngineAttention(), "attention.qkv_projection.direct.v1")


__all__ = ("auto_attention", "sdpa_attention", "eager_attention", "flash_attention", "flash_attention4", "flashinfer_attention",
           "flashinfer_fp8_attention", "flashinfer_nvfp4_attention",
           "flashinfer_fp8_quantized_attention", "flashinfer_nvfp4_quantized_attention",
           "build_context_parallel_attention", "build_transformer_engine_attention", "build_tensor_parallel_attention",
           "build_torch_tensor_parallel_attention", "attention_formula", "attention_macs", "attention_state_shapes",
           "check_attention_candidate", "attention_reference_tokens")

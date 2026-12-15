"""Causal Gated DeltaNet recurrence with interchangeable local implementations.

For each head, L2-normalize SiLU-projected q/k with sqrt(sum(x^2) + eps).
Let v = SiLU(Wv x), g = -exp(A_log) * softplus(Wa x + dt_bias),
beta = sigmoid(Wb x), and S_0 = 0. At each token:
    D_t = exp(g_t) S_{t-1}
    S_t = D_t + beta_t k_t (v_t - k_t^T D_t)^T
    o_t = scale * q_t^T S_t
Apply per-head RMSNorm(o) * SiLU(Wg x), then the output projection.
Both implementations share parameters, initialization, normalization and gates;
only the recurrence differs. This is the no-short-convolution mathematical
subset, not a checkpoint-compatible copy of the upstream full layer.

Implementation index (slot: attention):
    gated_delta -> gated_delta_attention
        PyTorch causal recurrence reference; local CPU/CUDA; training/prefill.
    fla_gated_delta -> fla_gated_delta_attention
        FLA chunk_gated_delta_rule; local CUDA; training/prefill; FP16/BF16.

Each call starts from zero state. No short convolution, grouped value heads,
padding mask, variable-length packing, CP, persistent state or incremental decode.
Configure head_dim/value_head_dim, qk_norm_eps and scale with factory kwargs or
partial. Dropout must be zero; external kernels load only when selected.
Both factories declare all projections, decay parameters and output-norm scale
as direct contiguous parameters; no physical parameter pack is required.
The FLA contract was reviewed at flash-linear-attention commit
4be5978b2636e0d59d364931fb790b88c71ff3ec, fla/ops/gated_delta_rule/chunk.py:
B,T,H,D tensors, log-space g, post-sigmoid beta, no head_first argument.
"""
from __future__ import annotations

import math
from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..registry import register_component
from ..utils import _parameter_check_values


GATED_DELTA_OPERATION = "gated_delta.v1"
_SCHEMA = "gated_delta.qkv_decay_beta_gated_rms_projection.v1"


def _configuration(config: GPTConfig, head_dim: int | None, value_head_dim: int | None,
                   qk_norm_eps: float, scale: float | None) -> tuple[int, int, float]:
    if not isinstance(config, GPTConfig):
        raise TypeError("Gated DeltaNet requires a GPTConfig")
    if config.dropout != 0:
        raise ValueError("Gated DeltaNet currently requires dropout=0")
    head_dim = config.hidden_size // config.num_heads if head_dim is None else head_dim
    value_head_dim = head_dim if value_head_dim is None else value_head_dim
    for name, value in (("head_dim", head_dim), ("value_head_dim", value_head_dim)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("qk_norm_eps", qk_norm_eps), ("scale", scale)):
        if name == "scale" and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    return head_dim, value_head_dim, head_dim ** -0.5 if scale is None else float(scale)


def _check_input(hidden: Any, module: Any, config: GPTConfig) -> None:
    import torch

    tensors = (hidden, *_parameter_check_values(module))
    if any(type(value) not in (torch.Tensor, torch.nn.Parameter) for value in tensors):
        raise TypeError("Gated DeltaNet requires plain local tensors; implicit distributed tensors are unsupported")
    if (hidden.ndim != 3 or hidden.shape[-1] != config.hidden_size
            or min(hidden.shape[:2]) < 1 or hidden.layout != torch.strided):
        raise ValueError("Gated DeltaNet expects nonempty strided [batch, sequence, hidden_size] inputs")
    if hidden.device.type not in ("cpu", "cuda") or hidden.dtype not in (
        torch.float16, torch.bfloat16, torch.float32, torch.float64,
    ):
        raise ValueError("Gated DeltaNet reference requires floating-point CPU or CUDA tensors")
    if any(value.layout != torch.strided or value.device != hidden.device or value.dtype != hidden.dtype
           for value in tensors[1:]):
        raise ValueError("Gated DeltaNet inputs and all parameters must have matching dtype/device and strided layout")
    if torch.is_autocast_enabled(hidden.device.type):
        raise ValueError("Gated DeltaNet requires explicit matching dtypes, without autocast")


def _check_fla_input(hidden: Any) -> None:
    import torch

    if hidden.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("fla_gated_delta requires NVIDIA CUDA tensors")
    if hidden.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("fla_gated_delta requires FP16/BF16 inputs and parameters")
    if torch.cuda.get_device_capability(hidden.device)[0] < 8:
        raise ValueError("fla_gated_delta requires an supported CUDA-capable NVIDIA GPU")
    if hidden.device.index != torch.cuda.current_device():
        raise ValueError("fla_gated_delta requires the input device to be the current CUDA device")


def _recurrent(q: Any, k: Any, v: Any, g: Any, beta: Any, scale: float) -> Any:
    """Independent autograd reference; retain FP64, accumulate lower dtypes in FP32."""
    import torch

    arithmetic = torch.float64 if q.dtype == torch.float64 else torch.float32
    query, key, value = (tensor.to(arithmetic) for tensor in (q, k, v))
    state = query.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3])
    outputs = []
    for index in range(q.shape[1]):
        state = state * g[:, index].to(arithmetic).exp()[..., None, None]
        current_key = key[:, index]
        residual = value[:, index] - (state * current_key[..., None]).sum(dim=-2)
        update = beta[:, index].to(arithmetic)[..., None] * residual
        state = state + current_key[..., None] * update[..., None, :]
        outputs.append((state * (query[:, index] * scale)[..., None]).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(v.dtype)


def _build(config: GPTConfig, *, head_dim: int, value_head_dim: int,
           qk_norm_eps: float, scale: float, kernel: Any = None) -> Any:
    import torch
    from torch import nn
    from torch.nn import functional as F

    class OutputNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(value_head_dim))

        def forward(self, value, gate):
            arithmetic = torch.float64 if value.dtype == torch.float64 else torch.float32
            normalized = value.to(arithmetic)
            normalized = normalized * torch.rsqrt(normalized.square().mean(-1, keepdim=True) + config.norm_eps)
            return (normalized * self.weight.to(arithmetic) * F.silu(gate.to(arithmetic))).to(value.dtype)

    class GatedDeltaAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(config.hidden_size, config.num_heads * head_dim, bias=config.bias)
            self.k_proj = nn.Linear(config.hidden_size, config.num_heads * head_dim, bias=config.bias)
            self.v_proj = nn.Linear(config.hidden_size, config.num_heads * value_head_dim, bias=config.bias)
            self.a_proj = nn.Linear(config.hidden_size, config.num_heads, bias=config.bias)
            self.b_proj = nn.Linear(config.hidden_size, config.num_heads, bias=config.bias)
            # Deterministic initial decay: A=1 and softplus(dt_bias)=log(2).
            # These are ordinary injected parameters, not cached precision state.
            self.A_log = nn.Parameter(torch.zeros(config.num_heads))
            self.dt_bias = nn.Parameter(torch.zeros(config.num_heads))
            self.g_proj = nn.Linear(config.hidden_size, config.num_heads * value_head_dim, bias=config.bias)
            self.o_norm = OutputNorm()
            self.o_proj = nn.Linear(config.num_heads * value_head_dim, config.hidden_size, bias=config.bias)

        def forward(self, hidden):
            _check_input(hidden, self, config)
            if kernel is not None:
                _check_fla_input(hidden)
            batch, length, _ = hidden.shape
            shape = batch, length, config.num_heads
            q = F.silu(self.q_proj(hidden)).reshape(*shape, head_dim)
            k = F.silu(self.k_proj(hidden)).reshape(*shape, head_dim)
            v = F.silu(self.v_proj(hidden)).reshape(*shape, value_head_dim)
            arithmetic = torch.float64 if hidden.dtype == torch.float64 else torch.float32

            def normalize(value):
                wide = value.to(arithmetic)
                return (wide * torch.rsqrt(wide.square().sum(-1, keepdim=True) + qk_norm_eps)).to(value.dtype).contiguous()

            q, k = normalize(q), normalize(k)
            g = -self.A_log.to(arithmetic).exp() * F.softplus(
                self.a_proj(hidden).to(arithmetic) + self.dt_bias.to(arithmetic))
            beta = self.b_proj(hidden).to(arithmetic).sigmoid()
            if kernel is None:
                attended = _recurrent(q, k, v, g, beta, scale)
            else:
                result = kernel(q=q, k=k, v=v.contiguous(), g=g.contiguous(), beta=beta.contiguous(),
                                scale=scale, initial_state=None, output_final_state=False,
                                use_qk_l2norm_in_kernel=False)
                if not isinstance(result, tuple) or len(result) != 2 or result[1] is not None:
                    raise RuntimeError("FLA chunk_gated_delta_rule must return (output, None) without final state")
                attended = result[0]
                if (type(attended) is not torch.Tensor or attended.shape != v.shape
                        or attended.device != v.device or attended.dtype != v.dtype):
                    raise RuntimeError("FLA gated delta returned incompatible output shape, dtype or device")
            gate = self.g_proj(hidden).reshape(*shape, value_head_dim)
            gated = self.o_norm(attended, gate).reshape(batch, length, config.num_heads * value_head_dim)
            return self.o_proj(gated)

    return GatedDeltaAttention()


@register_component(
    "attention", "gated_delta", backend="torch", dependencies=("torch",),
    operation=GATED_DELTA_OPERATION,
    modes=("training", "prefill"), devices=("cpu", "cuda"),
    contracts=_matching_contracts(
        "tierweave.attention.gated_delta_reference", modes=("training", "prefill"),
        forward_guarantees=lambda dtype: {
            "qk_normalization": "float64" if dtype == "float64" else "float32",
            "decay_gate": "float64" if dtype == "float64" else "float32",
            "beta": "float64" if dtype == "float64" else "float32",
            "recurrent_state": "float64" if dtype == "float64" else "float32",
            "output_normalization": "float64" if dtype == "float64" else "float32",
            "reduction_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees=lambda dtype: {
            "recurrence_operands": "float64" if dtype == "float64" else "float32",
            "reduction_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        constraints=("Zero initial state is internal; neither persistent state nor decode-cache ports are exposed.",)),
    dtypes=("float16", "bfloat16", "float32", "float64"), parameter_schema=_SCHEMA,
    parameter_layout_kind="direct", parameter_layout_recipe="attention.gated_delta.direct.v1",
    constraints=("Local full sequences; zero initial state; no short convolution, CP or cache",
                 "Dropout=0; explicit matching input/parameter dtypes; no autocast",
                 "L2-normalized SiLU Q/K, SiLU V, learned log decay and sigmoid beta, gated per-head RMSNorm"),
)
def gated_delta_attention(config: GPTConfig, *, head_dim: int | None = None,
                          value_head_dim: int | None = None, qk_norm_eps: float = 1e-6,
                          scale: float | None = None) -> Any:
    """Construct the PyTorch recurrence; head widths default to hidden_size/num_heads."""
    head_dim, value_head_dim, scale = _configuration(config, head_dim, value_head_dim, qk_norm_eps, scale)
    module = _build(config, head_dim=head_dim, value_head_dim=value_head_dim, qk_norm_eps=qk_norm_eps, scale=scale)
    return declare_forward_rng(declare_parameter_layout(module, "attention.gated_delta.direct.v1"), False)


@register_component(
    "attention", "fla_gated_delta", backend="fla", dependencies=("torch", "flash-linear-attention", "triton"),
    operation=GATED_DELTA_OPERATION,
    modes=("training", "prefill"), devices=("cuda",), dtypes=("float16", "bfloat16"), parameter_schema=_SCHEMA,
    parameter_layout_kind="direct", parameter_layout_recipe="attention.gated_delta.direct.v1",
    contracts=_matching_contracts(
        "tierweave.attention.fla_gated_delta", modes=("training", "prefill"), dtypes=("float16", "bfloat16"),
        forward_guarantees={"qk_normalization": "float32", "decay_gate": "float32", "beta": "float32",
                            "output_normalization": "float32", "recurrent_state": "backend_defined",
                            "kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        backward_guarantees={"kernel_accumulation": "backend_defined", "projection_arithmetic": "backend_defined"},
        constraints=("FLA chunk kernel arithmetic/state accumulation is backend-defined; zero initial state, no cache ports.",)),
    constraints=("FLA chunk_gated_delta_rule B,T,H,D API; supported NVIDIA GPU",
                 "head_dim and value_head_dim in {16,32,64,128}; input on current CUDA device",
                 "Local full sequences; zero initial state; no short convolution, CP or cache; dropout=0",
                 "Explicit matching input/parameter dtypes; no autocast; first-order autograd"),
)
def fla_gated_delta_attention(config: GPTConfig, *, head_dim: int | None = None,
                              value_head_dim: int | None = None, qk_norm_eps: float = 1e-6,
                              scale: float | None = None) -> Any:
    """Select the optional FLA chunk kernel without changing the reference parameter recipe."""
    head_dim, value_head_dim, scale = _configuration(config, head_dim, value_head_dim, qk_norm_eps, scale)
    if head_dim not in (16, 32, 64, 128) or value_head_dim not in (16, 32, 64, 128):
        raise ValueError("fla_gated_delta supports head_dim and value_head_dim in {16,32,64,128}")
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except (ImportError, OSError) as error:
        raise ImportError("fla_gated_delta requires an external compatible flash-linear-attention CUDA installation") from error
    module = _build(config, head_dim=head_dim, value_head_dim=value_head_dim,
                    qk_norm_eps=qk_norm_eps, scale=scale, kernel=chunk_gated_delta_rule)
    return declare_parameter_layout(module, "attention.gated_delta.direct.v1")


__all__ = ("gated_delta_attention", "fla_gated_delta_attention")

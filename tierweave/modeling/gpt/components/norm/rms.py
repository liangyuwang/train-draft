"""Buffer-free RMS normalization implementations.

Math family: x * rsqrt(mean(x^2, last_dim) + eps) * weight, without centering
or bias. Compare with matching eps, scale parameters and inputs; reduction and
casting policies may produce floating-point differences between backends.

Implementation index (slot: norm; all support training/prefill/decode):
    rms_norm -> rms_norm
        PyTorch reference with explicit FP32 reduction; CPU/CUDA.
    torch_rms_norm -> torch_rms_norm
        Native PyTorch RMSNorm; CPU/CUDA; native reduction/casting semantics.
    liger_rms_norm -> liger_rms_norm
        Liger/Triton RMSNorm; CUDA; matching input/weight dtype, safe backward.

No communication or persistent buffers. Liger requires plain local tensors and
first-order, one-backward-per-forward use; shared validation is in ../utils.py.
Each factory declares its complete scale vector as a direct contiguous parameter.
Exact dependencies and dtype constraints are in each register_component record.
"""
from __future__ import annotations

from typing import Any

from ...config import GPTConfig
from .....core.parameter_layout import declare_parameter_layout
from .....core.module_effects import declare_forward_rng
from ..precision_recipes import _matching_contracts
from ..registry import ComponentBenchmark, register_component
from ..utils import _validate_liger_tensors


RMS_NORM_OPERATION = "rms_norm.v1"


def rms_norm_formula(hidden, weight, eps):
    """Independent scale-vector equation with an explicit FP32 reduction."""
    values = hidden.float()
    inverse_rms = (values.square().mean(-1, keepdim=True) + eps).rsqrt()
    return (values * inverse_rms).to(hidden.dtype) * weight


def _rms_inputs(shape, *, eps=1e-5):
    from .....core.comparison import logical_bandwidth, token_rate

    def metrics(*, mode, dtype):
        batch, length, width = shape
        size = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}[dtype]
        nbytes = size * (2 * batch * length + 1) * width
        scope = "Input, output and scale bytes once"
        if mode == "training":
            nbytes *= 2
            scope += " plus their gradients once"
        return token_rate(batch * length), logical_bandwidth(nbytes, scope)

    config = GPTConfig(vocab_size=1, hidden_size=shape[-1], num_heads=1, norm_eps=eps)
    return dict(config=config, state_shapes={"weight": (config.hidden_size,)},
                formula=lambda hidden, weights: rms_norm_formula(hidden, weights["weight"], eps),
                parameter_schema="rms_norm.weight.v1", conditions={"eps": eps},
                metrics=metrics,
                timing_scope="completed local RMSNorm")


_RMS_BENCHMARK = ComponentBenchmark(
    name="rms_norm_training", workload="norm.rms", reference="rms_norm",
    modes=("training", "prefill", "decode"), inputs=_rms_inputs,
    defaults={"batch_size": 2, "sequence_length": 8, "hidden_size": 64, "mode": "training", "dtype": "float32"},
)


@register_component("norm", "rms_norm", backend="torch", dependencies=("torch",),
                    operation=RMS_NORM_OPERATION, benchmark=_RMS_BENCHMARK,
                    modes=("training", "prefill", "decode"),
                    contracts=_matching_contracts(
                        "tierweave.norm.rms_reference",
                        forward_guarantees={"normalization_operands": "float32", "mean_square": "float32",
                                            "inverse_rms": "float32", "reduction_accumulation": "backend_defined"},
                        backward_guarantees={"normalization_operands": "float32",
                                             "reduction_accumulation": "backend_defined"},
                        native_graph_backends=("cuda_graph",),
                        constraints=("Normalization explicitly converts even float64 input to float32 before casting back and applying scale.",)),
                    devices=("cpu", "cuda"), parameter_schema="rms_norm.weight.v1",
                    parameter_layout_kind="direct", parameter_layout_recipe="norm.rms.direct.v1")
def rms_norm(config: GPTConfig) -> Any:
    import torch
    from torch import nn

    class RMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(config.hidden_size))
            self.eps = config.norm_eps

        def forward(self, hidden):
            value = hidden.float()
            value = value * torch.rsqrt(value.square().mean(dim=-1, keepdim=True) + self.eps)
            return value.to(hidden.dtype) * self.weight

    return declare_forward_rng(declare_parameter_layout(RMSNorm(), "norm.rms.direct.v1"), False,
                               guard_attributes=(("", "eps"),))


@register_component(
    "norm", "torch_rms_norm", backend="torch", dependencies=("torch",),
    operation=RMS_NORM_OPERATION,
    modes=("training", "prefill", "decode"),
    contracts=_matching_contracts(
        "tierweave.norm.torch_rms", forward_guarantees={"normalization_arithmetic": "backend_defined"},
        backward_guarantees={"normalization_arithmetic": "backend_defined"}),
    devices=("cpu", "cuda"), parameter_schema="rms_norm.weight.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="norm.rms.direct.v1",
    constraints=("Requires torch.nn.RMSNorm; native reduction and casting may differ from rms_norm.",),
)
def torch_rms_norm(config: GPTConfig) -> Any:
    """Use the installed PyTorch RMSNorm implementation without changing defaults."""
    from torch import nn

    if not hasattr(nn, "RMSNorm"):
        raise ImportError("norm/torch_rms_norm requires a PyTorch version providing torch.nn.RMSNorm")
    module = declare_parameter_layout(nn.RMSNorm(config.hidden_size, eps=config.norm_eps), "norm.rms.direct.v1")
    return declare_forward_rng(module, False)


@register_component(
    "norm", "liger_rms_norm", backend="liger", dependencies=("torch", "liger-kernel", "triton"),
    operation=RMS_NORM_OPERATION,
    modes=("training", "prefill", "decode"),
    contracts=_matching_contracts(
        "tierweave.norm.liger_rms", dtypes=("float16", "bfloat16", "float32"),
        forward_guarantees={"normalization_arithmetic": "backend_defined"},
        backward_guarantees={"normalization_arithmetic": "backend_defined"},
        constraints=("Liger llama casting with zero offset; first-order autograd, one backward per forward.",)),
    devices=("cuda",), dtypes=("float16", "bfloat16", "float32"),
    parameter_schema="rms_norm.weight.v1",
    parameter_layout_kind="direct", parameter_layout_recipe="norm.rms.direct.v1",
    constraints=("Plain local strided tensors on one CUDA device; input and weight must have the same dtype.",
                 "Nonempty input with configured feature width and one-dimensional norm parameters.",
                 "Llama casting, zero weight offset; backward does not overwrite its incoming gradient.",
                 "First-order autograd; one backward per forward."),
)
def liger_rms_norm(config: GPTConfig) -> Any:
    """Liger RMSNorm with the reference weight/casting convention and safe backward."""
    try:
        from liger_kernel.transformers.rms_norm import LigerRMSNorm
    except ImportError as error:
        raise ImportError(
            "norm/liger_rms_norm could not import LigerRMSNorm; install a compatible "
            "liger-kernel with its GPU dependencies."
        ) from error

    class LocalRMSNorm(LigerRMSNorm):
        def forward(self, hidden):
            # Liger's DTensor path gathers implicitly; communication must be declared separately.
            _validate_liger_tensors("norm/liger_rms_norm", hidden, self.weight, norm_size=config.hidden_size)
            if hidden.dtype != self.weight.dtype:
                raise ValueError("norm/liger_rms_norm requires matching input and weight dtypes")
            return super().forward(hidden)

    return declare_parameter_layout(LocalRMSNorm(config.hidden_size, eps=config.norm_eps, offset=0.0,
                                                 casting_mode="llama", init_fn="ones", in_place=False),
                                    "norm.rms.direct.v1")


__all__ = ("rms_norm", "torch_rms_norm", "liger_rms_norm", "rms_norm_formula")

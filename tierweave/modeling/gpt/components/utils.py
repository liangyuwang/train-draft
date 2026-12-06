"""Optional backend integration helpers; imports do not load kernel libraries.

Symbol index (private helpers, not registered components):
    _validate_liger_tensors   Local CUDA shape/layout/dtype checks for norm/ffn.
    _validate_process_group  Explicit group membership/order for attention/ffn.
    _load_transformer_engine Lazy TE import and supported-version check.
    _check_te_precision      Reject FP8/quantized initialization and calibration.
    _check_te_tensor         Local hidden/parameter and DualChunkSwap shape checks.
    _check_te_qkv            Projected QKV dtype/device and CP stream checks.
    _parameter_check_values  Current logical or certified physical weight views.
    bind_component_kernels  Call-scoped external component implementations.
    _prepared_linear        Ordinary Linear slots with an adapted projection.
    _quantized_linear       Physical payload/scale slots and explicit input scales.
    _quantized_contracts    Independent activation, weight/scale and output ports.

Component mathematics and selection stay with their family; reusable native
computation implementations live in modeling/backends. TE asynchronous
completion belongs to training/adapters/transformer_engine.py.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from typing import Any, Callable, Iterator, Mapping

from ....core.communication import GroupSpec
from ....core.parameter_execution import get_parameter_checks
from ....communication.backends.torch_distributed import describe_group_backend
from ..config import GPTConfig


_component_kernels: ContextVar[Mapping[int, Callable[..., Any]] | None] = ContextVar(
    "tierweave_component_kernels", default=None)


@contextmanager
def bind_component_kernels(kernels: Mapping[int, Callable[..., Any]]) -> Iterator[None]:
    """Bind prepared math for this call; resource ownership stays with the caller."""
    token = _component_kernels.set(kernels)
    try:
        yield
    finally:
        _component_kernels.reset(token)


def _get_component_kernel(module: Any) -> Callable[..., Any]:
    kernels = _component_kernels.get()
    kernel = None if kernels is None else kernels.get(id(module))
    if kernel is None:
        raise RuntimeError("This component requires a prepared adapter kernel binding")
    return kernel


@lru_cache(maxsize=1)
def _prepared_linear_type():
    """Load one module type lazily; this cache retains no models or tensors."""
    import torch
    from torch import nn

    class Projection(nn.Linear):
        def forward(self, hidden, *, input_scale=None, input_global_scale=None):
            if self.training or torch.is_grad_enabled() or torch.is_autocast_enabled(hidden.device.type):
                raise RuntimeError("Prepared projections require eval, disabled gradients and explicit precision")
            if getattr(self, "projection_quantized", False):
                return _get_component_kernel(self)(
                    hidden, self.weight, self.bias, weight_scale=self.weight_scale,
                    weight_global_scale=getattr(self, "weight_global_scale", None),
                    input_scale=input_scale, input_global_scale=input_global_scale)
            if input_scale is not None or input_global_scale is not None:
                raise ValueError("This projection does not declare encoded activation inputs")
            return _get_component_kernel(self)(hidden, self.weight, self.bias)

    return Projection


def _prepared_linear(in_features: int, out_features: int, *, bias: bool, backend: str) -> Any:
    module = _prepared_linear_type()(in_features, out_features, bias=bias)
    module.projection_backend = backend
    return module


def _quantized_linear(in_features: int, out_features: int, *, bias: bool, backend: str,
                      output_dtype: str = "bfloat16", input_dtype: str | None = None) -> Any:
    """Declare ordinary physical tensor slots; native preparation is external.

    FP8 stores a scalar FP32 dequant scale. NVFP4 stores linear E4M3 group-16
    scales plus a scalar FP32 global dequant scale. Output rows are padded to
    128 in storage and cropped by the implementation to ``out_features``.
    """
    import torch
    from torch import nn

    input_dtype = output_dtype if input_dtype is None else input_dtype
    encoded_dtype = "float8_e4m3fn" if backend == "flashinfer_fp8" else "uint8"
    if output_dtype not in ("float16", "bfloat16") or input_dtype not in ("float16", "bfloat16", encoded_dtype):
        raise ValueError("Unsupported quantized projection input/output dtype")
    if in_features % 128:
        raise ValueError("Prequantized projection input width must be a multiple of 128")
    module = _prepared_linear_type()(in_features, out_features, bias=bias, device="meta")
    padded_outputs = ((out_features + 127) // 128) * 128
    fp8 = backend == "flashinfer_fp8"
    module.weight = nn.Parameter(torch.zeros(padded_outputs, in_features if fp8 else in_features // 2,
                                             dtype=torch.float8_e4m3fn if fp8 else torch.uint8), requires_grad=False)
    module.weight_scale = nn.Parameter(torch.ones((1,) if fp8 else (padded_outputs, in_features // 16),
                                                  dtype=torch.float32 if fp8 else torch.float8_e4m3fn),
                                       requires_grad=False)
    if not fp8:
        module.weight_global_scale = nn.Parameter(torch.ones(1, dtype=torch.float32), requires_grad=False)
    if bias:
        module.bias = nn.Parameter(torch.zeros(out_features, dtype=getattr(torch, output_dtype)), requires_grad=False)
    module.projection_backend = backend
    module.projection_quantized = True
    module.projection_input_dtype, module.projection_output_dtype = input_dtype, output_dtype
    module.parameter_storage_dtypes = tuple((name, str(value.dtype).removeprefix("torch."))
                                            for name, value in module.named_parameters(recurse=False))
    return module


def _quantized_contracts(recipe: str, backend: str, *, encoded_inputs: bool = True, bias: bool = True):
    """Describe physical weight/scale ports independently of activation dtypes."""
    from ....core.precision import AdapterComputePrecision
    from .contracts import ComponentContract

    fp8 = backend == "flashinfer_fp8"
    weight_dtype = "float8_e4m3fn" if fp8 else "uint8"
    result = []
    inputs = ("float16", "bfloat16", weight_dtype) if encoded_inputs else ("float16", "bfloat16")
    for input_dtype in inputs:
        for output_dtype in ("float16", "bfloat16"):
            ports = {"activation": input_dtype, "weight": weight_dtype,
                     "weight_scale": "float32" if fp8 else "float8_e4m3fn"}
            if bias:
                ports["bias"] = output_dtype
            if not fp8:
                ports["weight_global_scale"] = "float32"
            if input_dtype == weight_dtype:
                ports["input_scale"] = "float32" if fp8 else "float8_e4m3fn"
                if not fp8:
                    ports["input_global_scale"] = "float32"
            result.append(ComponentContract(
                f"{input_dtype}-{output_dtype}", ("prefill", "decode"),
                AdapterComputePrecision(f"{recipe}.forward.v1", inputs=ports,
                                        outputs={"activation": output_dtype}, guarantees={}),
                constraints=("FP8 uses scalar dequantization; NVFP4 uses linear group-16 block scales and global dequantization.",
                             "Physical output rows are padded to 128; input width is a multiple of 128.",
                             "Encoded activation scale tensors are explicit call arguments; outputs are floating tensors.")))
    return tuple(result)


def _parameter_check_values(module: Any) -> tuple[Any, ...]:
    """Use call-scoped physical coverage; standalone calls inspect every weight."""
    prepared = get_parameter_checks(module)
    return tuple(module.parameters()) if prepared is None else prepared


def _named_parameter_checks(module: Any) -> Any:
    prepared = get_parameter_checks(module)
    return module.named_parameters() if prepared is None else enumerate(prepared)


def _validate_liger_tensors(
    component: str, hidden: Any, *parameters: Any, norm_size: int | None = None,
) -> None:
    """Validate local kernel inputs before a library can dispatch communication."""
    import torch

    tensors = (hidden, *(value for value in parameters if value is not None))
    for value in tensors:
        if type(value) not in (torch.Tensor, torch.nn.Parameter):
            raise TypeError(f"{component} requires plain local torch.Tensor inputs and parameters")
        if value.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError(f"{component} supports float16, bfloat16 and float32, got {value.dtype}")
        if value.layout != torch.strided:
            raise ValueError(f"{component} requires strided inputs and parameters")
    if hidden.numel() == 0:
        raise ValueError(f"{component} requires nonempty input")
    if norm_size is not None:
        if hidden.ndim == 0 or hidden.shape[-1] != norm_size:
            raise ValueError(f"{component} requires input feature width {norm_size}")
        if any(value.shape != (norm_size,) for value in tensors[1:]):
            raise ValueError(f"{component} requires one-dimensional norm parameters of length {norm_size}")
    if any(value.device != tensors[0].device for value in tensors[1:]):
        raise ValueError(f"{component} requires inputs and parameters on the same device")
    if tensors[0].device.type != "cuda":
        raise ValueError(f"{component} requires CUDA tensors, got {tensors[0].device}")


def _validate_process_group(group: GroupSpec, process_group: Any) -> Any:
    """Check standalone component inputs and return the explicit native handle."""
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        raise RuntimeError("Initialize torch.distributed before constructing a parallel module")
    handle = dist.group.WORLD if process_group is None else process_group
    if handle is dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError("This rank is not a member of the module group")
    members = tuple(dist.get_process_group_ranks(handle))
    if members != group.ranks or dist.get_rank() not in members:
        raise ValueError("Native process-group membership/order must match the declared GroupSpec")
    describe_group_backend(dist.get_backend(handle))
    return handle


def _load_transformer_engine() -> tuple[Any, Any, str]:
    from importlib.metadata import version

    try:
        installed = version("transformer-engine")
        if installed.split(".")[:2] != ["2", "21"]:
            raise ImportError(f"Expected Transformer Engine 2.21.x, found {installed}")
        from transformer_engine.pytorch import DotProductAttention
        from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    except (ImportError, OSError) as error:
        raise ImportError(
            "te_context_parallel requires a compatible transformer-engine[pytorch]>=2.21,<2.22 CUDA installation"
        ) from error
    return DotProductAttention, FP8GlobalStateManager, installed


def _check_te_precision(manager: Any) -> None:
    if (manager.is_fp8_enabled() or manager.is_fp8_calibration()
            or manager.with_fp8_parameters()):
        raise ValueError("te_context_parallel requires FP8/quantized model initialization and calibration disabled")


def _check_te_tensor(hidden: Any, config: GPTConfig, module: Any) -> None:
    import torch

    local_types = (torch.Tensor, torch.nn.Parameter)
    if type(hidden) not in local_types or any(type(value) not in local_types for value in _parameter_check_values(module)):
        raise TypeError("te_context_parallel requires local tensors and parameters; implicit DTensor communication is unsupported")
    if (hidden.ndim != 3 or hidden.shape[-1] != config.hidden_size
            or min(hidden.shape[:2]) < 1 or hidden.shape[1] % 2
            or not hidden.is_floating_point() or hidden.layout != torch.strided):
        raise ValueError("te_context_parallel requires nonempty [batch, even_local_sequence, hidden_size] DualChunkSwap shards")


def _check_te_qkv(qkv: Any, cp_stream: Any) -> None:
    import torch

    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("te_context_parallel requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("te_context_parallel requires FP16/BF16 QKV")
    if torch.cuda.get_device_capability(qkv.device)[0] < 8:
        raise ValueError("te_context_parallel requires a supported NVIDIA GPU supported by Transformer Engine")
    if qkv.device.index != torch.cuda.current_device() or qkv.device != cp_stream.device:
        raise ValueError("te_context_parallel input, current CUDA device and CP stream must use the same device")

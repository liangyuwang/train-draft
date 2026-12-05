"""Internal FP8/NVFP4 projections with unchanged FP16/BF16 boundaries.

The inference adapter owns one backend per distinct weight/implementation. A
live execution supplies the real weight; its quantized copy is prepared once,
bounded by that matrix's geometry, and released after runtime completion.
No model parameter, activation or weight lease is retained. FlashInfer owns
its separate per-stream GEMM workspace and JIT caches.
"""
from __future__ import annotations

from importlib.metadata import version
from typing import Any
from weakref import ref


def _check_device(torch: Any, device: Any) -> None:
    if (device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device) != (10, 0)):
        raise ValueError("FlashInfer low-precision kernels currently require a supported NVIDIA GPU")


def _require_flashinfer() -> None:
    try:
        installed = version("flashinfer-python")
        if installed.split("+")[0].split(".")[:3] != ["0", "7", "6"]:
            raise ImportError(f"Expected FlashInfer 0.7.6.x, found {installed}")
    except ImportError as error:
        raise ImportError(
            "Low-precision kernels require flashinfer-python>=0.7.6,<0.7.7 "
            "and its compatible PyTorch/CUDA installation"
        ) from error


def _load_kernels(implementation: str):
    _require_flashinfer()
    try:
        if implementation == "flashinfer_fp8":
            from flashinfer.gemm import bmm_fp8

            return bmm_fp8, None, None
        from flashinfer.gemm import mm_fp4
        from flashinfer.quantization import nvfp4_quantize
        from flashinfer import SfLayout

        return mm_fp4, nvfp4_quantize, SfLayout.layout_128x4
    except (ImportError, OSError) as error:
        raise ImportError(
            "Low-precision projections require flashinfer-python>=0.7.6,<0.7.7 "
            "and its compatible PyTorch/CUDA installation"
        ) from error


def _tensor_version(value: Any) -> int | None:
    # Inference tensors have no counter. Their contents still obey the lease's
    # immutable-version contract; restore is an adapter-rebuild boundary.
    return None if value.is_inference() else value._version


class FlashInferLinearBackend:
    """A fixed projection, with one adapter-owned quantized weight allocation.

    The adapter pins the model version. Warm calls additionally reject changed
    source identity, schema or observable tensor version. A mismatch requires
    rebuilding, rather than retiring potentially in-flight buffers mid-call.
    ``nbytes`` counts our payload/scales; upstream stream workspaces are external
    library overhead and are not freed by close.
    """

    def __init__(self, implementation: str, in_features: int, out_features: int,
                 dtype: Any, device_operations: Any) -> None:
        import torch

        if implementation not in ("flashinfer_fp8", "flashinfer_nvfp4"):
            raise ValueError("Unknown low-precision projection implementation")
        if any(type(size) is not int or size < 1 for size in (in_features, out_features)):
            raise ValueError("Low-precision projection widths must be positive integers")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Low-precision projections require FP16 or BF16 input, weight and output")
        self.device, self.dtype = device_operations.device, dtype
        _check_device(torch, self.device)
        self._gemm, self._quantize, self._scale_layout = _load_kernels(implementation)
        self.implementation = implementation
        self.in_features, self.out_features = in_features, out_features
        # Kernel alignment is private geometry, not a model/checkpoint shape.
        self._input_padding = (-in_features) % 128
        self._output_padding = (-out_features) % 128
        self._source = None
        self._source_version = None
        self._weight = None
        self._scale = None
        self._global_scale = None
        self._closed = False

    @property
    def nbytes(self) -> int:
        return sum(value.numel() * value.element_size()
                   for value in (self._weight, self._scale, self._global_scale) if value is not None)

    def _encode(self, value):
        import torch

        # Scaling is implementation-owned. Compute it in FP32, including for
        # FP16 and zero tensors, without a host scalar read/synchronization.
        wide = value.float()
        amax = wide.abs().amax().clamp_min(1e-12).reshape(1)
        if self.implementation == "flashinfer_fp8":
            scale = amax / 448.0
            quantized = (wide / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            return quantized, scale, None
        global_scale = (448.0 * 6.0) / amax
        quantized, scale = self._quantize(
            value, global_scale, sfLayout=self._scale_layout, do_shuffle=False,
            sf_vec_size=16, backend="cuda", nvfp4_4over6=None)
        return quantized, scale, global_scale

    def run(self, hidden: Any, weight: Any, bias: Any = None) -> Any:
        import torch
        from torch.nn import functional as F

        if self._closed:
            raise RuntimeError("Low-precision projection backend is closed")
        if torch.is_grad_enabled() or torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("Low-precision projections require disabled gradients and autocast")
        values = (hidden, weight) if bias is None else (hidden, weight, bias)
        if any(type(value) not in (torch.Tensor, torch.nn.Parameter)
               or value.layout != torch.strided or value.device != self.device or value.dtype != self.dtype
               for value in values):
            raise ValueError("Projection inputs must be plain strided tensors with the prepared dtype and device")
        if (hidden.ndim < 1 or hidden.numel() == 0 or hidden.shape[-1] != self.in_features
                or tuple(weight.shape) != (self.out_features, self.in_features)
                or not weight.is_contiguous()
                or bias is not None and tuple(bias.shape) != (self.out_features,)):
            raise ValueError("Projection input or parameter geometry differs from the prepared backend")
        source_version = _tensor_version(weight)
        if self._source is not None and (self._source() is not weight or source_version != self._source_version):
            raise RuntimeError("Prepared projection weight changed; rebuild the inference adapter")
        # Public FlashInfer operations can initialize mutable native resources.
        # Keep those allocations independent of an outer inference_mode scope.
        with torch.inference_mode(False), torch.no_grad():
            if self._source is None:
                aligned_weight = (F.pad(weight, (0, self._input_padding, 0, self._output_padding))
                                  if self._input_padding or self._output_padding else weight)
                encoded, scale, global_scale = self._encode(aligned_weight)
                if self.implementation == "flashinfer_fp8":
                    self._weight = encoded.t().unsqueeze(0)
                    self._scale = scale
                else:
                    self._weight = encoded.t()
                    # Scale storage is opaque/swizzled; preserve the quantizer's
                    # padding and use the orientation required by mm_fp4.
                    self._scale = scale.t() if scale.ndim == 2 else scale
                self._global_scale = global_scale
                self._source, self._source_version = ref(weight), source_version
            flat = hidden.reshape(-1, self.in_features).contiguous()
            if self._input_padding:
                flat = F.pad(flat, (0, self._input_padding))
            encoded, scale, global_scale = self._encode(flat)
            if self.implementation == "flashinfer_fp8":
                result = self._gemm(encoded.unsqueeze(0), self._weight, scale, self._scale,
                                    self.dtype, backend="cutlass").squeeze(0)
            else:
                alpha = (global_scale * self._global_scale).reciprocal()
                result = self._gemm(encoded, self._weight, scale, self._scale,
                                    alpha=alpha, out_dtype=self.dtype, block_size=16,
                                    use_8x4_sf_layout=False, backend="cutlass", use_nvfp4=True)
            if self._output_padding:
                result = result[:, :self.out_features]
            if bias is not None:
                result = result + bias
            return result.reshape(*hidden.shape[:-1], self.out_features)

    def close(self) -> None:
        # The engine drains its runtime before the adapter retires resources.
        self._weight = self._scale = self._global_scale = self._source = None
        self._closed = True


__all__ = ("FlashInferLinearBackend",)

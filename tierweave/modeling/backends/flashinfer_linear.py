"""FP8/NVFP4 projections with floating or explicit prequantized tensor slots.

The caller owns one prepared backend per distinct weight/implementation. Each
execution supplies the real weight. Floating weights are quantized once;
prequantized weights retain their payload and only NVFP4 scale layout is prepared.
Encoded activations carry explicit scales; outputs are FP16/BF16. Derived storage
is bounded by the matrix geometry; the caller closes it after execution completes.
No model parameter or activation is retained. FlashInfer owns its separate
per-stream GEMM workspace and JIT caches.
"""
from __future__ import annotations

from importlib.metadata import version
from typing import Any
from weakref import ref

from .device import device_capability, kernel_device


def _check_device(torch: Any, device: Any) -> None:
    if (device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available()
            or device_capability(torch, device) != (10, 0)):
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
    # Torch inference tensors have no counter. Their caller must keep contents
    # immutable throughout this prepared backend's lifetime.
    return None if value.is_inference() else value._version


def _load_quantized_helpers():
    from flashinfer.quantization import block_scale_interleave, fp4_quantize

    return block_scale_interleave, fp4_quantize


class FlashInferLinearBackend:
    """A fixed projection with caller-owned derived weight storage.

    The caller fixes the weight version. Warm calls additionally reject changed
    source identity, schema or observable tensor version. A mismatch requires
    rebuilding, rather than retiring potentially in-flight buffers mid-call.
    ``nbytes`` counts our payload/scales; upstream stream workspaces are external
    library overhead and are not freed by close.
    """

    def __init__(self, implementation: str, in_features: int, out_features: int,
                 dtype: Any, device: Any, *, quantized: bool = False,
                 input_dtype: Any = None) -> None:
        import torch

        if implementation not in ("flashinfer_fp8", "flashinfer_nvfp4"):
            raise ValueError("Unknown low-precision projection implementation")
        if any(type(size) is not int or size < 1 for size in (in_features, out_features)):
            raise ValueError("Low-precision projection widths must be positive integers")
        if dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Low-precision projections require FP16 or BF16 output")
        if type(quantized) is not bool:
            raise TypeError("quantized must be a bool")
        if quantized and in_features % 128:
            raise ValueError("Prequantized projection input width must be a multiple of 128")
        input_dtype = dtype if input_dtype is None else input_dtype
        if isinstance(input_dtype, str):
            input_dtype = getattr(torch, input_dtype, None)
        encoded_dtype = torch.float8_e4m3fn if implementation == "flashinfer_fp8" else torch.uint8
        if input_dtype not in (torch.float16, torch.bfloat16, encoded_dtype):
            raise ValueError("Projection input dtype is unsupported by the selected implementation")
        if input_dtype == encoded_dtype and in_features % 128:
            raise ValueError("Encoded projection input width must be a multiple of 128")
        self.device, self.dtype = kernel_device(torch, device), dtype
        _check_device(torch, self.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._gemm, self._quantize, self._scale_layout = _load_kernels(implementation)
        self.implementation = implementation
        self.quantized, self.input_dtype = quantized, input_dtype
        self._interleave = self._quantize_linear = None
        if implementation == "flashinfer_nvfp4" and (quantized or input_dtype == torch.uint8):
            self._interleave, self._quantize_linear = _load_quantized_helpers()
        self.in_features, self.out_features = in_features, out_features
        # Kernel alignment is private geometry, not a model/checkpoint shape.
        self._input_padding = (-in_features) % 128
        self._output_padding = (-out_features) % 128
        self._source = None
        self._source_version = None
        self._weight = None
        self._scale = None
        self._global_scale = None
        self._quantized_sources = None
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

    def prepare_weight(self, weight: Any) -> dict[str, Any]:
        """Produce this quantized representation's physical parameter slots.

        The caller owns the returned tensors. NVFP4 uses the library quantizer,
        linear block scales and a global *dequantization* multiplier; no model
        or backend weight cache is populated by this offline conversion.
        """
        import torch
        from torch.nn import functional as F

        if self._closed or not self.quantized:
            raise RuntimeError("Weight preparation requires an open prequantized projection backend")
        if (type(weight) not in (torch.Tensor, torch.nn.Parameter) or weight.device != self.device
                or weight.dtype not in (torch.float16, torch.bfloat16) or weight.layout != torch.strided
                or tuple(weight.shape) != (self.out_features, self.in_features)):
            raise ValueError("Expected a floating logical projection weight on the prepared device")
        with torch.inference_mode(False), torch.no_grad():
            aligned = F.pad(weight, (0, 0, 0, self._output_padding)) if self._output_padding else weight.contiguous()
            if self.implementation == "flashinfer_fp8":
                payload, scale, _ = self._encode(aligned)
                return {"weight": payload, "weight_scale": scale}
            global_scale = (448.0 * 6.0) / aligned.float().abs().amax().clamp_min(1e-12).reshape(1)
            payload, scale = self._quantize_linear(
                aligned, global_scale=global_scale, sf_vec_size=16, sf_use_ue8m0=False,
                is_sf_swizzled_layout=False, nvfp4_4over6=None)
            return {"weight": payload.view(torch.uint8),
                    "weight_scale": scale.view(torch.float8_e4m3fn).reshape(aligned.shape[0], -1),
                    "weight_global_scale": global_scale.reciprocal()}

    def run(self, hidden: Any, weight: Any, bias: Any = None, *, weight_scale: Any = None,
            weight_global_scale: Any = None, input_scale: Any = None, input_global_scale: Any = None) -> Any:
        return self.calculate(*self.operands(
            hidden, weight, bias, weight_scale=weight_scale, weight_global_scale=weight_global_scale,
            input_scale=input_scale, input_global_scale=input_global_scale))

    @property
    def borrowed_inputs(self) -> tuple[int, ...]:
        """Read-only prepared weight operands; activations/scales and bias stay live."""
        import torch

        fp8 = self.implementation == "flashinfer_fp8"
        encoded = self.input_dtype in (torch.float8_e4m3fn, torch.uint8)
        start = 1 + (1 if fp8 else 2) * encoded
        return tuple(range(start, start + (2 if fp8 else 3)))

    def operands(self, hidden: Any, weight: Any, bias: Any = None, *, weight_scale: Any = None,
                 weight_global_scale: Any = None, input_scale: Any = None,
                 input_global_scale: Any = None) -> tuple[Any, ...]:
        """Validate current sources and prepare explicit native calculation operands.

        Activation scale fields precede weight fields; an optional bias is last.
        Only weight preparation is cached. The caller may capture ``calculate``
        after setup and retain the declared read-only weight operands through
        actual completion. No graph, request or runtime object is owned here.
        """
        import torch
        from torch.nn import functional as F

        if self._closed:
            raise RuntimeError("Low-precision projection backend is closed")
        if torch.is_grad_enabled() or torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("Low-precision projections require disabled gradients and autocast")
        values = (hidden, weight, bias, weight_scale, weight_global_scale, input_scale, input_global_scale)
        if any(type(value) not in (torch.Tensor, torch.nn.Parameter)
               or value.layout != torch.strided or value.device != self.device
               for value in values if value is not None):
            raise ValueError("Projection inputs must be plain strided tensors on the prepared device")
        fp8 = self.implementation == "flashinfer_fp8"
        encoded_input = self.input_dtype in (torch.float8_e4m3fn, torch.uint8)
        input_width = self.in_features // 2 if self.input_dtype == torch.uint8 else self.in_features
        if (hidden.dtype != self.input_dtype or hidden.ndim < 1 or hidden.numel() == 0
                or hidden.shape[-1] != input_width or not weight.is_contiguous()
                or bias is not None and (tuple(bias.shape) != (self.out_features,) or bias.dtype != self.dtype)):
            raise ValueError("Projection input or parameter geometry differs from the prepared backend")
        padded_outputs = self.out_features + self._output_padding
        if self.quantized:
            expected = (padded_outputs, self.in_features if fp8 else self.in_features // 2)
            if (weight.dtype != (torch.float8_e4m3fn if fp8 else torch.uint8) or tuple(weight.shape) != expected
                    or weight_scale is None or not weight_scale.is_contiguous()
                    or weight_scale.dtype != (torch.float32 if fp8 else torch.float8_e4m3fn)
                    or tuple(weight_scale.shape) != ((1,) if fp8 else (padded_outputs, self.in_features // 16))
                    or fp8 and weight_global_scale is not None
                    or not fp8 and (weight_global_scale is None or weight_global_scale.dtype != torch.float32
                                    or tuple(weight_global_scale.shape) != (1,))):
                raise ValueError("Prequantized weight payload and scale slots differ from the declared representation")
            sources = (weight, weight_scale) if fp8 else (weight, weight_scale, weight_global_scale)
            if self._quantized_sources is not None and any(
                    source() is not value or version != _tensor_version(value)
                    for (source, version), value in zip(self._quantized_sources, sources)):
                raise RuntimeError("Prepared projection weight changed; rebuild the prepared backend")
        else:
            if (weight.dtype != self.dtype or tuple(weight.shape) != (self.out_features, self.in_features)
                    or weight_scale is not None or weight_global_scale is not None):
                raise ValueError("Dense projection weight differs from the prepared dtype or geometry")
            source_version = _tensor_version(weight)
            if self._source is not None and (self._source() is not weight or source_version != self._source_version):
                raise RuntimeError("Prepared projection weight changed; rebuild the prepared backend")
        if encoded_input:
            rows = hidden.numel() // input_width
            if (input_scale is None or not input_scale.is_contiguous()
                    or input_scale.dtype != (torch.float32 if fp8 else torch.float8_e4m3fn)
                    or tuple(input_scale.shape) != ((1,) if fp8 else (rows, self.in_features // 16))
                    or fp8 and input_global_scale is not None
                    or not fp8 and (input_global_scale is None or input_global_scale.dtype != torch.float32
                                    or tuple(input_global_scale.shape) != (1,))):
                raise ValueError("Encoded activation requires explicit matching block/global dequantization scales")
        elif input_scale is not None or input_global_scale is not None:
            raise ValueError("Floating projection inputs do not take encoded activation scales")
        # Public FlashInfer operations can initialize mutable native resources.
        # Keep those allocations independent of an outer inference_mode scope.
        with torch.inference_mode(False), torch.no_grad():
            if self.quantized:
                if self._quantized_sources is None:
                    if not fp8:
                        self._scale = self._interleave(weight_scale.view(torch.uint8))
                    self._quantized_sources = tuple((ref(value), _tensor_version(value)) for value in sources)
                native_weight = weight.t().unsqueeze(0) if fp8 else weight.t()
                native_scale = weight_scale if fp8 else self._scale
                native_global = weight_global_scale
            elif self._source is None:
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
            if not self.quantized:
                native_weight, native_scale = self._weight, self._scale
                native_global = self._global_scale
            activation_scales = ((input_scale,) if fp8 else (input_scale, input_global_scale)) if encoded_input else ()
            weights = (native_weight, native_scale) if fp8 else (native_weight, native_scale, native_global)
            return (hidden, *activation_scales, *weights, *((bias,) if bias is not None else ()))

    def calculate(self, hidden: Any, *operands: Any) -> Any:
        """Prepared local math; every tensor read is an explicit operand.

        The adapter owns geometry selection, native graph resources and source
        version admission. Calling ``operands`` first preserves those checks for
        ordinary execution as well as replay. Native warmup/autotuning precedes
        capture; this method never creates or changes a derived weight cache.
        """
        import torch
        from torch.nn import functional as F

        if self._closed:
            raise RuntimeError("Low-precision projection backend is closed")
        fp8 = self.implementation == "flashinfer_fp8"
        encoded_input = self.input_dtype in (torch.float8_e4m3fn, torch.uint8)
        input_width = self.in_features // 2 if self.input_dtype == torch.uint8 else self.in_features
        scale_count = (1 if fp8 else 2) if encoded_input else 0
        weight_count = 2 if fp8 else 3
        count = scale_count + weight_count
        if len(operands) not in (count, count + 1):
            raise ValueError("Prepared projection operand fields changed")
        input_scale = operands[0] if encoded_input else None
        input_global_scale = operands[1] if encoded_input and not fp8 else None
        native_weight, native_scale = operands[scale_count:scale_count + 2]
        native_global = operands[scale_count + 2] if not fp8 else None
        bias = operands[-1] if len(operands) == count + 1 else None
        with torch.inference_mode(False), torch.no_grad():
            flat = hidden.reshape(-1, input_width).contiguous()
            if encoded_input:
                encoded, scale, global_scale = flat, input_scale, input_global_scale
                if not fp8:
                    scale = self._interleave(scale.view(torch.uint8))
            else:
                if self._input_padding:
                    flat = F.pad(flat, (0, self._input_padding))
                encoded, scale, quant_scale = self._encode(flat)
                global_scale = None if fp8 else quant_scale.reciprocal()
            if fp8:
                result = self._gemm(encoded.unsqueeze(0), native_weight, scale, native_scale,
                                    self.dtype, backend="cutlass").squeeze(0)
            else:
                alpha = ((quant_scale * native_global).reciprocal()
                         if not self.quantized and not encoded_input else
                         global_scale * (native_global if self.quantized else native_global.reciprocal()))
                result = self._gemm(encoded, native_weight, scale, native_scale,
                                    alpha=alpha, out_dtype=self.dtype, block_size=16,
                                    use_8x4_sf_layout=False, backend="cutlass", use_nvfp4=True)
            if self._output_padding:
                result = result[:, :self.out_features]
            if bias is not None:
                result = result + bias
            return result.reshape(*hidden.shape[:-1], self.out_features)

    def close(self) -> None:
        # The caller waits for execution completion before retiring resources.
        self._weight = self._scale = self._global_scale = self._source = None
        self._quantized_sources = None
        self._closed = True


__all__ = ("FlashInferLinearBackend",)

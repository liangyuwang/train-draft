"""Prepared local SwiGLU experts using FlashInfer's complete routed MoE kernels.

Public preparation helpers own quantization and native weight layouts. This
backend owns just one version-bound prepared view. The flat execution APIs use
invocation-local runners/workspaces, unlike MoELayer's routing-input cache; JIT
and tactic caches remain external library overhead. Original weights and
activation tensors are borrowed only for the current call.
"""
from __future__ import annotations

from typing import Any
from weakref import ref

from .device import kernel_device
from .flashinfer_linear import _check_device, _require_flashinfer, _tensor_version


def _load_moe_api(implementation: str):
    _require_flashinfer()
    try:
        from flashinfer.fused_moe import QuantConfig, QuantFormat

        if implementation == "flashinfer_fp8_moe":
            from flashinfer.fused_moe import TrtllmFp8BlockConfig, trtllm_fp8_block_scale_routed_moe

            quant = QuantConfig(weight=QuantFormat.DeepSeekFp8, activation=QuantFormat.DeepSeekFp8)
            return TrtllmFp8BlockConfig, quant, trtllm_fp8_block_scale_routed_moe, None
        from flashinfer.fused_moe import TrtllmFp4Config, trtllm_fp4_block_scale_routed_moe
        from flashinfer.quantization.nvfp4_quantization_utils import resolve_nvfp4_4over6

        quant = QuantConfig(weight=QuantFormat.NVFP4, activation=QuantFormat.NVFP4, nvfp4_4over6=None)
        return TrtllmFp4Config, quant, trtllm_fp4_block_scale_routed_moe, resolve_nvfp4_4over6
    except (ImportError, OSError) as error:
        raise ImportError("Low-precision MoE requires the FlashInfer 0.7.6.x routed MoE APIs "
                          "and their compatible PyTorch/CUDA installation") from error


def _load_nvfp4_layout():
    """Public, lossless checkpoint-to-kernel row/scale layout conversion."""
    try:
        from flashinfer.fused_moe import reorder_rows_for_gated_act_gemm
        from flashinfer import shuffle_matrix_a, shuffle_matrix_sf_a

        return reorder_rows_for_gated_act_gemm, shuffle_matrix_a, shuffle_matrix_sf_a
    except (ImportError, OSError) as error:
        raise ImportError("Prequantized NVFP4 MoE requires FlashInfer's public weight layout helpers") from error


class FlashInferMoEBackend:
    """Local BF16-boundary SwiGLU experts with internal FP8 or NVFP4 compute.

    ``expert_weights`` contains each expert's gate, up, down matrices in order,
    or the declared prequantized group slots when ``quantized=True``. FP8 groups
    borrow their native view only for the current call; NVFP4 groups retain only
    a lossless layout conversion and copied global scales, never the sources.
    The caller fixes the weight version; identity and observable tensor-version
    checks reject changes to those sources. Prepared storage is bounded by the
    expert geometry. ``nbytes`` counts unique prepared allocations, not native
    per-call workspace or process-wide JIT/tactic caches. The caller closes this
    backend after execution completes, releasing its entire prepared view.
    """

    def __init__(self, implementation: str, hidden_size: int, intermediate_size: int,
                 num_experts: int, top_k: int, dtype: Any, device: Any, *, quantized: bool = False) -> None:
        import torch

        if implementation not in ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe"):
            raise ValueError("Unknown low-precision MoE implementation")
        if any(type(size) is not int or size < 1 or size % 128
               for size in (hidden_size, intermediate_size)):
            raise ValueError("Low-precision MoE hidden and intermediate widths must be positive multiples of 128")
        if type(num_experts) is not int or num_experts < 1 or type(top_k) is not int or not 1 <= top_k <= num_experts:
            raise ValueError("Low-precision MoE requires positive num_experts and 1 <= top_k <= num_experts")
        if dtype != torch.bfloat16:
            raise ValueError("Low-precision MoE requires BF16 input and output")
        if type(quantized) is not bool:
            raise TypeError("quantized must be a bool")
        self.device, self.dtype = kernel_device(torch, device), dtype
        _check_device(torch, self.device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self._prepare, self._quant, self._kernel, self._recipe = _load_moe_api(implementation)
        self._check_recipe()
        self.implementation = implementation
        self._native_fields = ("gemm1_weights", "gemm2_weights", "gemm1_weights_scale", "gemm2_weights_scale")
        if implementation == "flashinfer_nvfp4_moe":
            self._native_fields += ("output1_scale_scalar", "output1_scale_gate_scalar",
                                    "output2_scale_scalar", "gemm1_alpha")
        self.quantized = quantized
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.num_experts, self.top_k = num_experts, top_k
        self._shapes = ((intermediate_size, hidden_size), (intermediate_size, hidden_size),
                        (hidden_size, intermediate_size)) * num_experts
        self._dtypes = (dtype,) * len(self._shapes)
        self._repack = None
        if quantized:
            fp8 = implementation == "flashinfer_fp8_moe"
            self._shapes = ((num_experts, 2 * intermediate_size, hidden_size if fp8 else hidden_size // 2),
                            (num_experts, hidden_size, intermediate_size if fp8 else intermediate_size // 2),
                            (num_experts, 2 * intermediate_size // 128, hidden_size // 128) if fp8 else
                            (num_experts, 2 * intermediate_size, hidden_size // 16),
                            (num_experts, hidden_size // 128, intermediate_size // 128) if fp8 else
                            (num_experts, hidden_size, intermediate_size // 16))
            self._dtypes = ((torch.float8_e4m3fn,) * 2 + (torch.float32,) * 2 if fp8 else
                            (torch.uint8,) * 2 + (torch.float8_e4m3fn,) * 2)
            if not fp8:
                self._shapes += ((num_experts, 2), (num_experts,))
                self._dtypes += (torch.float32,) * 2
                self._repack = _load_nvfp4_layout()
        self._sources = None
        self._prepared = None
        self._nbytes = 0
        self._closed = False

    def _check_recipe(self) -> None:
        # 0.7.6's public NVFP4 prepare helpers read this ambient recipe but do
        # not accept an override. Reject it rather than change process state
        # or let input/weight preparation disagree with the pinned epilogue.
        if self._recipe is not None and self._recipe() is not None:
            raise ValueError("FlashInfer NVFP4 MoE requires FLASHINFER_NVFP4_4OVER6 to be disabled")

    @property
    def nbytes(self) -> int:
        return self._nbytes

    def prepare_weight_group(self, matrices: list[Any]) -> dict[str, Any]:
        """Encode expert-major projections without populating the execution cache."""
        from contextlib import closing
        import torch

        from .flashinfer_linear import FlashInferLinearBackend

        if self._closed or not self.quantized:
            raise RuntimeError("Weight preparation requires an open prequantized MoE backend")
        if len(matrices) not in (self.num_experts, 2 * self.num_experts):
            raise ValueError("Expected one or two matrices per expert")
        rows, cols = self.hidden_size, self.intermediate_size
        if len(matrices) == 2 * self.num_experts:
            rows, cols = cols, rows
        if any(type(value) not in (torch.Tensor, torch.nn.Parameter) or value.device != self.device
               or value.shape != (rows, cols) or value.layout != torch.strided or value.dtype != self.dtype
               for value in matrices):
            raise ValueError("Expected logical expert weights matching the prepared projections")
        if self.implementation == "flashinfer_fp8_moe":
            # Each 128x128 block has an independent FP32 dequantization multiplier.
            blocks = torch.stack(matrices).detach().float().reshape(self.num_experts, -1, 128, cols // 128, 128)
            scales = blocks.abs().amax((2, 4)).clamp_min_(1e-12).div_(448.)
            blocks.div_(scales[:, :, None, :, None]).clamp_(-448., 448.)
            return {"weight": blocks.to(torch.float8_e4m3fn).reshape(self.num_experts, -1, cols), "scale": scales}
        with closing(FlashInferLinearBackend("flashinfer_nvfp4", cols, rows, self.dtype,
                                             self.device, quantized=True)) as encoder:
            packed = [encoder.prepare_weight(value) for value in matrices]
        return {field: torch.stack([part[key] for part in packed])
                for key, field in (("weight", "weight"), ("weight_scale", "scale"),
                                   ("weight_global_scale", "global_scale"))}

    def _prepare_weights(self, expert_weights) -> None:
        import torch

        if self.quantized:
            # Preparation-only checks may read the scale values. Warm calls use
            # the guarded identities/versions, never re-scan scales or routing.
            for scale in expert_weights[2:]:
                values = scale.float()
                if not bool(torch.isfinite(values).all()) or not bool((values >= 0).all()):
                    raise ValueError("Prequantized MoE scales must be finite and nonnegative")
            if self.implementation == "flashinfer_fp8_moe":
                self._sources = tuple((ref(weight), _tensor_version(weight)) for weight in expert_weights)
                return  # Native canonical FP8 tensors remain borrowed for this call.
            if any(not bool((scale > 0).all()) for scale in expert_weights[4:]):
                raise ValueError("NVFP4 global dequant scales must be positive")
            prepared = self._repack_nvfp4(expert_weights)
        else:
            prepared = self._quantize_weights(expert_weights)
        # Scales may share storage (NVFP4's expert scalars do). Enumerate only
        # during preparation; warm nbytes and execution do not inspect packs.
        allocations = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                       for value in prepared.values() if isinstance(value, torch.Tensor)}
        self._nbytes = sum(allocations.values())
        self._prepared = prepared
        self._sources = tuple((ref(weight), _tensor_version(weight)) for weight in expert_weights)

    def _quantize_weights(self, expert_weights):
        import torch

        # Canonical FlashInfer order is [up, gate], not our logical [gate, up].
        w1 = torch.stack(tuple(torch.cat((expert_weights[index + 1], expert_weights[index]), dim=0)
                               for index in range(0, len(expert_weights), 3)))
        w2 = torch.stack(expert_weights[2::3])
        options = {} if self.implementation == "flashinfer_fp8_moe" else {"permute_cache": {}}
        return self._prepare.prepare_weights(
            w1, w2, quant=self._quant, num_local_experts=self.num_experts,
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            device=self.device, **options)

    def _repack_nvfp4(self, expert_weights):
        import torch

        w13, w2, s13, s2, g13, g2 = expert_weights
        reorder, shuffle, shuffle_scale = self._repack
        # The public scale helper includes the native 128x4 interleave. Do not
        # interleave again or quantize already encoded checkpoint values.
        first = torch.stack([shuffle(reorder(weight), 128) for weight in w13])
        second = torch.stack([shuffle(weight, 128) for weight in w2])
        first_scale = torch.stack([shuffle_scale(reorder(scale.view(torch.uint8)), 128)
                                   for scale in s13]).reshape(s13.shape).view(torch.float8_e4m3fn)
        second_scale = torch.stack([shuffle_scale(scale.view(torch.uint8), 128)
                                    for scale in s2]).reshape(s2.shape).view(torch.float8_e4m3fn)
        return {"gemm1_weights": first, "gemm2_weights": second,
                "gemm1_weights_scale": first_scale, "gemm2_weights_scale": second_scale,
                "output1_scale_scalar": g13[:, 0].clone(memory_format=torch.contiguous_format),
                "output1_scale_gate_scalar": g13[:, 1].clone(memory_format=torch.contiguous_format),
                "output2_scale_scalar": g2.clone(),
                "gemm1_alpha": torch.ones(self.num_experts, dtype=torch.float32, device=self.device)}

    def run(self, hidden_flat: Any, expert_ids: Any, gates: Any, expert_weights: tuple[Any, ...]) -> Any:
        return self.calculate(*self.operands(hidden_flat, expert_ids, gates, expert_weights))

    @property
    def borrowed_inputs(self) -> tuple[int, ...]:
        """Read-only prepared expert operands; routing and activation stay live."""
        return tuple(range(3, 3 + len(self._native_fields)))

    def operands(self, hidden_flat: Any, expert_ids: Any, gates: Any,
                 expert_weights: tuple[Any, ...]) -> tuple[Any, ...]:
        """Validate source versions and expose the native math's tensor operands.

        Weight quantization/layout preparation occurs here, before capture.
        Callers own any graph and retain the native weight operands through
        actual completion; this backend never receives a runtime or request.
        """
        import torch

        if self._closed:
            raise RuntimeError("Low-precision MoE backend is closed")
        if torch.is_grad_enabled() or torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("Low-precision MoE requires disabled gradients and autocast")
        self._check_recipe()
        if type(expert_weights) is not tuple or len(expert_weights) != len(self._shapes):
            raise ValueError("MoE physical weight fields differ from the prepared backend")
        if any(type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided
               or value.device != self.device or value.dtype != expected
               for value, expected in zip((hidden_flat, *expert_weights), (self.dtype, *self._dtypes))):
            raise ValueError("MoE inputs and weights must match their declared strided dtype/device slots")
        if (hidden_flat.ndim != 2 or hidden_flat.shape[0] < 1 or hidden_flat.shape[1] != self.hidden_size
                or any(tuple(weight.shape) != shape or not weight.is_contiguous()
                       for weight, shape in zip(expert_weights, self._shapes))):
            raise ValueError("MoE input or expert geometry differs from the prepared backend")
        if (type(expert_ids) is not torch.Tensor or type(gates) is not torch.Tensor
                or expert_ids.layout != torch.strided or gates.layout != torch.strided
                or expert_ids.device != self.device or gates.device != self.device
                or expert_ids.dtype not in (torch.int32, torch.int64) or gates.dtype != torch.float32
                or tuple(expert_ids.shape) != (hidden_flat.shape[0], self.top_k)
                or gates.shape != expert_ids.shape):
            raise ValueError("MoE routing requires [tokens, top_k] integer IDs and FP32 gates on the prepared device")
        if self._sources is not None and any(
                source() is not weight or version != _tensor_version(weight)
                for (source, version), weight in zip(self._sources, expert_weights)):
            raise RuntimeError("Prepared MoE weight changed; rebuild the prepared backend")
        with torch.inference_mode(False), torch.no_grad():
            if self._sources is None:
                self._prepare_weights(expert_weights)
            prepared = self._prepared
            if self.quantized and self.implementation == "flashinfer_fp8_moe":
                w13, w2, s13, s2 = expert_weights
                prepared = {"gemm1_weights": w13, "gemm2_weights": w2,
                            "gemm1_weights_scale": s13, "gemm2_weights_scale": s2}
            return (hidden_flat, expert_ids, gates, *(prepared[name] for name in self._native_fields))

    def calculate(self, hidden_flat: Any, expert_ids: Any, gates: Any, *weights: Any) -> Any:
        """Prepared routed computation with explicit weight and routing tensors.

        Native warmup precedes capture. The current hidden states, expert IDs
        and gates remain device inputs, including changed routing/empty experts;
        no weight conversion or source validation is hidden in the graph.
        """
        import torch

        if self._closed:
            raise RuntimeError("Low-precision MoE backend is closed")
        if len(weights) != len(self._native_fields):
            raise ValueError("Prepared MoE operand fields changed")
        prepared = dict(zip(self._native_fields, weights))
        with torch.inference_mode(False), torch.no_grad():
            quantized, scale = self._prepare.prepare_activations(hidden_flat.contiguous(), quant=self._quant)
            options = ({"use_shuffled_weight": False} if self.implementation == "flashinfer_fp8_moe"
                       else {"gemm1_bias": None, "gemm1_beta": None, "gemm1_clamp_limit": None,
                             "gemm2_bias": None, "nvfp4_4over6": None})
            result = self._kernel(
                topk_ids=(expert_ids.to(torch.int32).contiguous(), gates.contiguous()), routing_bias=None,
                hidden_states=quantized, hidden_states_scale=scale,
                num_experts=self.num_experts, top_k=self.top_k, n_group=None, topk_group=None,
                intermediate_size=self.intermediate_size, local_expert_offset=0,
                local_num_experts=self.num_experts, routed_scaling_factor=None, do_finalize=True,
                **prepared, **options)
            return result if self.implementation == "flashinfer_fp8_moe" else result[0]

    def close(self) -> None:
        self._prepared = self._sources = None
        self._repack = None
        self._nbytes = 0
        self._closed = True


__all__ = ("FlashInferMoEBackend",)

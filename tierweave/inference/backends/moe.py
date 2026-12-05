"""Prepared local SwiGLU experts using FlashInfer's complete routed MoE kernels.

Public preparation helpers own quantization and native weight layouts. This
backend owns just one version-bound prepared view. The flat execution APIs use
invocation-local runners/workspaces, unlike MoELayer's routing-input cache; JIT
and tactic caches remain external library overhead. No request tensor, original
weight, or weight lease is retained across calls.
"""
from __future__ import annotations

from typing import Any
from weakref import ref

from .low_precision import _check_device, _require_flashinfer, _tensor_version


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


class FlashInferMoEBackend:
    """Local BF16-boundary SwiGLU experts with internal FP8 or NVFP4 compute.

    ``expert_weights`` contains each expert's gate, up, down matrices in order.
    The adapter pins the model version; identity and observable tensor-version
    checks reject changes to those sources. Prepared storage is bounded by the
    expert geometry. ``nbytes`` counts unique prepared allocations, not native
    per-call workspace or process-wide JIT/tactic caches. Close follows runtime
    completion and releases this backend's entire prepared view.
    """

    def __init__(self, implementation: str, hidden_size: int, intermediate_size: int,
                 num_experts: int, top_k: int, dtype: Any, device_operations: Any) -> None:
        import torch

        if implementation not in ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe"):
            raise ValueError("Unknown low-precision MoE implementation")
        if any(type(size) is not int or size < 1 or size % 128
               for size in (hidden_size, intermediate_size)):
            raise ValueError("Low-precision MoE hidden and intermediate widths must be positive multiples of 128")
        if type(num_experts) is not int or num_experts < 1 or type(top_k) is not int or not 1 <= top_k <= num_experts:
            raise ValueError("Low-precision MoE requires positive num_experts and 1 <= top_k <= num_experts")
        if dtype != torch.bfloat16:
            raise ValueError("Low-precision MoE requires BF16 input, expert weights and output")
        self.device, self.dtype = device_operations.device, dtype
        _check_device(torch, self.device)
        self._prepare, self._quant, self._kernel, self._recipe = _load_moe_api(implementation)
        self._check_recipe()
        self.implementation = implementation
        self.hidden_size, self.intermediate_size = hidden_size, intermediate_size
        self.num_experts, self.top_k = num_experts, top_k
        self._shapes = ((intermediate_size, hidden_size), (intermediate_size, hidden_size),
                        (hidden_size, intermediate_size)) * num_experts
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

    def _prepare_weights(self, expert_weights) -> None:
        import torch

        # Canonical FlashInfer order is [up, gate], not our logical [gate, up].
        w1 = torch.stack(tuple(torch.cat((expert_weights[index + 1], expert_weights[index]), dim=0)
                               for index in range(0, len(expert_weights), 3)))
        w2 = torch.stack(expert_weights[2::3])
        options = {} if self.implementation == "flashinfer_fp8_moe" else {"permute_cache": {}}
        prepared = self._prepare.prepare_weights(
            w1, w2, quant=self._quant, num_local_experts=self.num_experts,
            hidden_size=self.hidden_size, intermediate_size=self.intermediate_size,
            device=self.device, **options)
        # Scales may share storage (NVFP4's expert scalars do). Enumerate only
        # during preparation; warm nbytes and execution do not inspect packs.
        allocations = {value.untyped_storage().data_ptr(): value.untyped_storage().nbytes()
                       for value in prepared.values() if isinstance(value, torch.Tensor)}
        self._nbytes = sum(allocations.values())
        self._prepared = prepared
        self._sources = tuple((ref(weight), _tensor_version(weight)) for weight in expert_weights)

    def run(self, hidden_flat: Any, expert_ids: Any, gates: Any, expert_weights: tuple[Any, ...]) -> Any:
        import torch

        if self._closed:
            raise RuntimeError("Low-precision MoE backend is closed")
        if torch.is_grad_enabled() or torch.is_autocast_enabled(self.device.type):
            raise RuntimeError("Low-precision MoE requires disabled gradients and autocast")
        self._check_recipe()
        if type(expert_weights) is not tuple or len(expert_weights) != len(self._shapes):
            raise ValueError("Expected each expert's gate, up and down weights in order")
        if any(type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided
               or value.device != self.device or value.dtype != self.dtype
               for value in (hidden_flat, *expert_weights)):
            raise ValueError("MoE inputs and weights must be plain strided BF16 tensors on the prepared device")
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
            raise RuntimeError("Prepared MoE weight changed; rebuild the inference adapter")
        with torch.inference_mode(False), torch.no_grad():
            if self._prepared is None:
                self._prepare_weights(expert_weights)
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
                **self._prepared, **options)
            return result if self.implementation == "flashinfer_fp8_moe" else result[0]

    def close(self) -> None:
        self._prepared = self._sources = None
        self._nbytes = 0
        self._closed = True


__all__ = ("FlashInferMoEBackend",)

"""Native Transformer Engine context-parallel attention integration.

The model owns projection parameters and the returned attention child. This
preparation records native requirements and the declared CP stream; calls receive
the current child and tensors explicitly. Training completion and failed-phase
cleanup remain with its execution adapter. Optional dependencies load only on
construction.
"""
from __future__ import annotations

from typing import Any

from .device import device_capability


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


def _check_qkv(qkv: Any, cp_stream: Any) -> None:
    import torch

    if qkv.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("te_context_parallel requires NVIDIA CUDA tensors")
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("te_context_parallel requires FP16/BF16 QKV")
    if device_capability(torch, qkv.device)[0] < 8:
        raise ValueError("te_context_parallel requires a supported NVIDIA GPU supported by Transformer Engine")
    if qkv.device.index != torch.cuda.current_device() or qkv.device != cp_stream.device:
        raise ValueError("te_context_parallel input, current CUDA device and CP stream must use the same device")


class TransformerEngineCPBackend:
    """Prepare native CP resources separately from model parameter construction."""

    def __init__(self, process_group: Any, group_ranks: tuple[int, ...], *,
                 cp_comm_type: str, cp_stream: Any = None) -> None:
        import torch
        import torch.distributed as dist

        if dist.get_backend(process_group) != "nccl":
            raise ValueError("te_context_parallel requires an NCCL process group")
        self._attention_type, self._precision_manager, self.version = _load_transformer_engine()
        self.check_precision()
        self.stream = torch.cuda.Stream() if cp_stream is None else cp_stream
        self.process_group = process_group
        self.group_ranks = group_ranks
        self.cp_comm_type = cp_comm_type

    def check_precision(self) -> None:
        manager = self._precision_manager
        if (manager.is_fp8_enabled() or manager.is_fp8_calibration()
                or manager.with_fp8_parameters()):
            raise ValueError("te_context_parallel requires FP8/quantized model initialization and calibration disabled")

    def build_attention(self, *, num_heads: int, head_size: int) -> Any:
        """Return the native child without changing its state-dict identity."""
        attention = self._attention_type(
            num_attention_heads=num_heads, kv_channels=head_size,
            attention_dropout=0.0, qkv_format="bshd", attn_mask_type="causal",
            tp_size=1, sequence_parallel=False, cp_group=self.process_group,
            cp_global_ranks=list(self.group_ranks), cp_stream=self.stream,
            cp_comm_type=self.cp_comm_type,
        )
        if list(attention.parameters()) or list(attention.buffers()):
            raise ValueError("TE CP core must have no parameters or registered buffers in this precision mode")
        return attention

    def run(self, attention: Any, qkv: Any) -> Any:
        import torch

        _check_qkv(qkv, self.stream)
        q, k, v = (value.contiguous() for value in qkv.unbind(2))
        # Preserve the complete native CP operation. Its declared auxiliary
        # stream must join before the model consumes the output; the training
        # adapter additionally owns failed-phase cleanup and task completion.
        try:
            return attention(q, k, v, attn_mask_type="causal")
        finally:
            torch.cuda.current_stream(qkv.device).wait_stream(self.stream)

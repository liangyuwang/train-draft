"""Numerical and completed-wall-time comparisons of local RMSNorm modules."""
from __future__ import annotations

from .....benchmarking.runner import BenchmarkCase
from ...config import GPTConfig
from .._benchmark import activation_shape, local_module_case, operation_candidates
from ..registry import COMPONENT_MODES
from .rms import RMS_NORM_OPERATION


def rms_norm_candidates() -> tuple[str, ...]:
    """Discover implementations declaring the RMSNorm operation, including the reference."""
    return operation_candidates("norm", RMS_NORM_OPERATION)


def rms_norm_case(*, shape: tuple[int, int, int] = (2, 8, 64), dtype: str = "float32",
                  device: str = "cpu", mode: str = "training", eps: float = 1e-5,
                  seed: int = 2026, rtol: float | None = None, atol: float | None = None) -> BenchmarkCase:
    """Compare RMSNorm output and, during training, input and scale gradients."""
    shape = activation_shape(shape)
    if mode not in COMPONENT_MODES or (mode == "decode" and shape[1] != 1):
        raise ValueError("mode must be training, prefill or decode; decode requires query length one")
    config = GPTConfig(vocab_size=1, hidden_size=shape[-1], num_heads=1, norm_eps=eps)
    return local_module_case(
        kind="norm", operation=RMS_NORM_OPERATION, reference="rms_norm", config=config,
        shape=shape, dtype=dtype, device=device, mode=mode, seed=seed, rtol=rtol, atol=atol,
        parameter_schema="rms_norm.weight.v1", state_shapes={"weight": (config.hidden_size,)},
        conditions={"eps": eps},
        timing_scope="completed local RMSNorm " + ("forward and backward" if mode == "training" else "forward"),
    )


__all__ = ("rms_norm_candidates", "rms_norm_case")

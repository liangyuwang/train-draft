"""Single-stage FP32 gradient statistics and global clipping acceptance.

The tensor routines run on their graph's CPU or device statistics lane.
Clipping SUMs local squared norms and nonfinite flags without max-abs scaling.
Finite-only validation does neither magnitude nor norm work. Statistics never
modify the gradients; the accepted coefficient belongs to FP32 optimizer math.
"""
from __future__ import annotations

import math
from typing import Any, Iterable


def finite_statistics(gradients: Iterable[Any], *, device: Any) -> Any:
    """Return one FP32 nonfinite flag, suitable for a MAX collective."""
    import torch

    result = torch.zeros(1, dtype=torch.float32, device=device)
    for gradient in gradients:
        result[0].copy_(torch.maximum(result[0], (~torch.isfinite(gradient)).any().to(torch.float32)))
    return result


def squared_norm_statistics(gradients: Iterable[Any], *, device: Any) -> Any:
    """Return FP32 [sum_of_squares, nonfinite_flag], combined globally by SUM.

    Norm reduction requests FP32 arithmetic even for BF16 gradient storage.
    Only its scalar result is squared: no explicit full-size cast or squared
    gradient buffer is created. As in Megatron's L2 path, sufficiently large
    finite gradients can overflow the FP32 squared norm; acceptance rejects
    these statistics rather than applying a zero clipping coefficient.

    The flag is local boolean metadata. Its SUM need not remain boolean: any
    positive value means at least one participant observed a nonfinite input.
    """
    import torch

    result = torch.zeros(2, dtype=torch.float32, device=device)
    for gradient in gradients:
        result[1].copy_(torch.maximum(result[1], (~torch.isfinite(gradient)).any().to(torch.float32)))
        norm = torch.linalg.vector_norm(gradient, ord=2, dtype=torch.float32)
        result[0].add_(norm.square())
    return result


def merge_statistics(statistics: Iterable[Any], *, device: Any, clipping: bool) -> Any:
    """Combine completed local summaries without changing any partial input.

    Each input is already on the destination device: transfers are separate
    graph tasks. Clipping SUMs FP32 [squared_norm, nonfinite_flag]; finite-only
    checking MAXs one FP32 flag. Empty owners contribute a fresh zero summary.
    Callers provide a stable input order for deterministic local association.
    """
    import torch

    if not isinstance(clipping, bool):
        raise TypeError("clipping must be a bool")
    result = torch.zeros(2 if clipping else 1, dtype=torch.float32, device=device)
    for partial in statistics:
        if (not isinstance(partial, torch.Tensor) or partial.shape != result.shape
                or partial.dtype != result.dtype or partial.device != result.device):
            raise ValueError("Partial statistics must match the FP32 summary shape and destination device")
        if clipping:
            result.add_(partial)
        else:
            torch.maximum(result, partial, out=result)
    return result


def accepted_coefficient(
    nonfinite: float, *, maximum: float | None = None,
    squared_norm: float = 0.0,
) -> float:
    """Validate host scalars and return Megatron's epsilon-adjusted factor.

    Tensor statistics stay FP32; the final scalar uses ordinary Python math.
    A nonfinite squared norm is rejected even when each gradient was finite.
    The caller applies this factor in optimizer arithmetic, not by rounding a
    clipped gradient back into BF16 storage.
    """
    if nonfinite:
        raise FloatingPointError("Nonfinite global gradients; no authoritative optimizer update was committed")
    if not math.isfinite(squared_norm) or squared_norm < 0:
        raise FloatingPointError("Nonfinite or invalid global gradient norm statistics; "
                                 "no authoritative optimizer update was committed")
    if maximum is None:
        return 1.0
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("Gradient norm bound must be positive and finite")
    return min(1.0, maximum / (math.sqrt(squared_norm) + 1.0e-6))

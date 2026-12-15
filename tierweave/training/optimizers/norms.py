"""Single-stage FP32 gradient statistics and global clipping acceptance.

The tensor routines run on their graph's CPU or device statistics lane.
Clipping SUMs local squared norms and nonfinite flags without max-abs scaling.
Finite-only validation does neither magnitude nor norm work. Statistics never
modify the gradients; the accepted coefficient belongs to FP32 optimizer math.
"""
from __future__ import annotations

import math
from typing import Any, Iterable

from ...core.comparison import logical_bandwidth, parameter_rate
from .contracts import OptimizerBenchmark


def _statistics_inputs(*, matrices, rows, columns, dtype, mode, flags="auto"):
    """Measure local gradient statistics or the merge of already-completed summaries."""
    if any(type(size) is not int or size < 1 for size in (matrices, rows, columns)):
        raise ValueError("matrices, rows and columns must be positive integers")
    if dtype not in ("float32", "bfloat16"):
        raise ValueError("Gradient storage requires float32 or bfloat16")
    if mode not in ("finite", "squared_norm", "merge_max", "merge_sum"):
        raise ValueError("mode must be finite, squared_norm, merge_max or merge_sum")
    if flags not in ("auto", "clear"):
        raise ValueError("flags must be auto or clear")
    merge = mode in ("merge_max", "merge_sum")
    clipping = mode in ("squared_norm", "merge_sum")
    output_shape = (2,) if clipping else (1,)
    inject = flags == "auto" and mode == "finite"
    # Interior flags expose an implementation that just returns the first or last partial.
    start = min(1, matrices - 1)
    marked = range(start, start + (matrices + 1) // 2) if merge and flags == "auto" else ()

    def input_shapes():
        if merge:
            return {f"partial_{i}": (output_shape, "float32") for i in range(matrices)}
        return {f"gradient_{i}": ((rows, columns), dtype) for i in range(matrices)}

    def operands(torch, generator):
        values = {}
        for i in range(matrices):
            if mode == "merge_max":
                values[f"partial_{i}"] = torch.tensor([i in marked], dtype=torch.float32, device="cpu")
                continue
            gradient = torch.randn((rows, columns), generator=generator, dtype=torch.float32, device="cpu")
            gradient = gradient.to(getattr(torch, dtype))
            if merge:
                # Synthetic flags distinguish SUM from MAX without nonfinite arithmetic.
                flag = gradient.new_tensor([i in marked], dtype=torch.float32)
                norm = gradient.double().square().sum().float().view(1)
                values[f"partial_{i}"] = torch.cat((norm, flag))
            else:
                if inject and i == matrices - 1:
                    gradient[-1, -1] = math.inf
                values[f"gradient_{i}"] = gradient
        return values

    def unpack(summary):
        if summary.shape != output_shape:
            raise ValueError(f"Expected a gradient summary with shape {output_shape}")
        if clipping:
            return {"squared_norm": summary[:1], "nonfinite": summary[1:]}
        return {"nonfinite": summary}

    def reference(values, dtype):
        import torch

        stacked = torch.stack(tuple(values.values()))
        if merge:
            stacked = stacked.to(dtype)
            return unpack(stacked.sum(0) if clipping else stacked.amax(0))
        flag = (~stacked.isfinite()).any().to(dtype).view(1)
        if clipping:
            return {"squared_norm": stacked.to(dtype).square().sum().view(1), "nonfinite": flag}
        return {"nonfinite": flag}

    def formula(values, dtype):
        import torch

        result = next(iter(values.values())).new_zeros(2 if clipping else 1, dtype=dtype)
        for value in values.values():
            if merge:
                result = result + value.to(dtype) if clipping else torch.maximum(result, value.to(dtype))
            else:
                flag = (value.isnan() | value.isinf()).any()
                result[-1] = torch.maximum(result[-1], flag.to(dtype))
                if clipping:
                    flat = value.to(dtype).flatten()
                    result[0] += flat.dot(flat)
        return unpack(result)

    def prepare(name, values):
        if name != "eager":
            raise ValueError(f"Unknown gradient statistics implementation {name!r}")
        tensors = tuple(values.values())
        device = tensors[0].device
        if merge:
            return lambda: merge_statistics(tensors, device=device, clipping=clipping)
        calculate = squared_norm_statistics if clipping else finite_statistics
        return lambda: calculate(tensors, device=device)

    # Relative error only applies to the magnitude. A flag or a count must match exactly.
    rtol = {"squared_norm": 1e-5, "nonfinite": 0.0} if clipping else {"nonfinite": 0.0}
    summary_bytes = 4 * output_shape[0]
    if merge:
        metrics = (logical_bandwidth((matrices + 1) * summary_bytes, "FP32 input partials and merged summary"),)
    else:
        count = matrices * rows * columns
        nbytes = count * (4 if dtype == "float32" else 2) + summary_bytes
        metrics = (parameter_rate(count, "Gradient elements inspected per call"),
                   logical_bandwidth(nbytes, "Input gradient bytes once and one FP32 summary"))
    return dict(
        operands=operands, input_shapes=input_shapes, allow_nonfinite_inputs=mode == "finite",
        reference=reference, formula=formula, prepare=prepare, observe=lambda sample, device: unpack(sample),
        metrics=metrics, outputs=dict.fromkeys(rtol, (1,)), rtol=rtol, atol=0.0,
        timing_scope=f"local {mode} over {'FP32 partials' if merge else 'gradients'}, excluding communication",
        conditions={"mode": mode, "matrices": matrices, "rows": rows, "columns": columns,
                    "gradient_dtype": dtype, "input_dtype": "float32" if merge else dtype,
                    "synthetic_flags": merge, "last_gradient_has_inf": inject},
    )


STATISTICS_BENCHMARK = OptimizerBenchmark(
    name="gradient_statistics", workload="optimizer.gradient_statistics", operation="gradient_statistics.v1",
    defaults={"matrices": 4, "rows": 32, "columns": 64, "dtype": "float32", "mode": "squared_norm",
              "flags": "auto"},
    candidates=("eager",), inputs=_statistics_inputs,
)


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

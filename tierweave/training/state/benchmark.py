"""Measure persistent gradient storage using the real per-contribution update."""
from __future__ import annotations

from contextlib import contextmanager
import math

from ...benchmarking.runner import BenchmarkCase, BenchmarkUnavailable, PreparedBenchmark, compare_tensors
from ...benchmarking.torch_support import device_metadata, target_device, validate_device
from ..optimizers.config import OptimizerConfig
from ..policy.precision import get_precision_registry
from .records import ParameterSpec
from .store import ParameterStore


def gradient_accumulation_case(*, elements: int = 4096, contributions: int = 8,
                               device: str = "cpu", seed: int = 2026,
                               rtol: float = 0.0, atol: float = 0.01) -> BenchmarkCase:
    """Compare device-resident FP32 and BF16 gradient storage on a single rank.

    Each input is FP32 and bounded by 1/contributions. Check both storage
    recipes exactly and apply the caller's tolerance only to the difference
    between the two final gradients in FP32 coordinates.
    """
    if any(type(n) is not int or n < 1 for n in (elements, contributions)):
        raise ValueError("elements and contributions must be positive integers")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    validate_device(device)
    option = "precision.grad_storage_dtype"
    configuration = get_precision_registry().describe_changes({option: "float32"}, {option: "bfloat16"})
    if configuration["changes"] is None:
        raise ValueError("Gradient storage policies failed validation")

    def inputs(torch):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        values = torch.empty((contributions, elements), dtype=torch.float32, device="cpu")
        return values.uniform_(-1 / contributions, 1 / contributions, generator=generator)

    @contextmanager
    def prepare(name):
        if name not in ("float32", "bfloat16"):
            raise ValueError(f"Unknown gradient storage policy {name!r}")
        try:
            import torch
        except ImportError as exc:
            raise BenchmarkUnavailable(str(exc)) from exc

        target = target_device(torch, device)
        values = inputs(torch).to(target).unbind()
        store = ParameterStore(device=target)
        complete = store.device_operations.complete_external_event

        def synchronize():
            if complete is not None:
                complete(resources=(store, values))

        def retire():
            # A failed submission can still have work on the current device stream.
            synchronize()
            store.close()

        try:
            spec = ParameterSpec("weight", optimizer=OptimizerConfig(kind="adamw"), dtype="float32",
                                 gradient_residency="device", grad_storage_dtype=name)
            store.register(spec, torch.zeros(elements, dtype=torch.float32, device="cpu"))
            gradient = store.gradient("weight")
            metadata = {**device_metadata(torch, target), "gradient_dtype": str(gradient.dtype),
                        "gradient_bytes": gradient.numel() * gradient.element_size()}

            def run():
                for value in values:
                    store.accumulate("weight", value)
                return gradient

            yield PreparedBenchmark(run=run, before_each=lambda: store.begin_step(0), synchronize=synchronize,
                                    snapshot=lambda result: result.detach().to("cpu", copy=True), metadata=metadata)
        except BaseException as error:
            try:
                retire()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            retire()

    def compare(reference, actual):
        import torch

        # Independent out-of-place CPU arithmetic makes rounding once at the
        # end distinguishable from rounding after every contribution.
        fp32 = torch.zeros(elements, dtype=torch.float32, device="cpu")
        bf16 = fp32.bfloat16()
        for value in inputs(torch):
            fp32 = fp32 + value
            bf16 = (bf16.float() + value).bfloat16()
        return (
            compare_tensors("float32_recipe", fp32, reference, rtol=0, atol=0),
            compare_tensors("bfloat16_recipe", bf16, actual, rtol=0, atol=0),
            compare_tensors("drift_vs_float32", reference.float(), actual.float(), rtol=rtol, atol=atol),
        )

    return BenchmarkCase(
        name="training.gradient_accumulation", reference="float32", variable=option,
        conditions={"configuration": configuration, "elements": elements, "contributions": contributions,
                    "inputs": "uniform FP32 in [-1/contributions, 1/contributions]", "seed": seed,
                    "device": device, "gradient_residency": "device", "rtol": rtol, "atol": atol},
        timing_scope="one ordered sequence of ParameterStore.accumulate calls through device completion, "
                     "excluding allocation, input transfer, reset, reduction and optimizer update",
        prepare=prepare, compare=compare,
    )


__all__ = ("gradient_accumulation_case",)

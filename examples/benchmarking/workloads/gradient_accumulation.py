"""Measure persistent gradient storage using the real per-contribution update."""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
import math

from tierweave.core.comparison import parameter_rate
from tierweave.benchmarking import BenchmarkCase, BenchmarkUnavailable, PreparedBenchmark, compare_tensors
from tierweave.benchmarking.backends.torch import device_metadata, target_device, validate_device
from tierweave.training import OptimizerConfig, ParameterSpec, ParameterStore, get_precision_registry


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

    def expected(torch, dtype, values):
        # Round after each addition, independently of the device accumulator.
        total = torch.zeros(elements, dtype=dtype, device="cpu")
        for value in values:
            total = (total.float() + value).to(dtype)
        return total

    @contextmanager
    def prepare(name, *, accuracy=True):
        if name not in ("float32", "bfloat16"):
            raise ValueError(f"Unknown gradient storage policy {name!r}")
        try:
            import torch
        except ImportError as exc:
            raise BenchmarkUnavailable(str(exc)) from exc

        target = target_device(torch, device)
        host_values = inputs(torch)
        dtype = getattr(torch, name)
        reference = expected(torch, dtype, host_values) if accuracy else None
        values = host_values.to(target).unbind()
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
            with torch.inference_mode(False):
                store.register(spec, torch.zeros(elements, dtype=torch.float32, device="cpu"))
            gradient = store.gradient("weight")
            metadata = {**device_metadata(torch, target), "gradient_dtype": str(gradient.dtype),
                        "gradient_bytes": gradient.numel() * gradient.element_size()}
            reset_version = None

            def reset():
                nonlocal reset_version
                store.begin_step(0)
                reset_version = gradient._version

            def run():
                for value in values:
                    store.accumulate("weight", value)
                return gradient

            def validate_sample(result):
                if (result is not gradient or result is not store.gradient("weight")
                        or result.dtype != dtype or result.device != target):
                    raise RuntimeError("Incorrect gradient storage or result")
                # A skipped addition can round to the same value in BF16.
                if result._version - reset_version < contributions:
                    raise RuntimeError("Missing gradient contribution")
                if accuracy and not torch.equal(result.detach().cpu(), reference):
                    raise RuntimeError(f"Timed gradient differs from the {name} accumulation recipe")

            yield PreparedBenchmark(run=run, before_each=reset, synchronize=synchronize,
                                    validate_sample=validate_sample,
                                    snapshot=lambda result: result.detach().to("cpu", copy=True), metadata=metadata,
                                    resource_bytes=lambda: {"observed": {"tensor.gradient": gradient.nbytes}})
        except BaseException as error:
            try:
                retire()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        else:
            retire()

    def compare_reference(reference, actual):
        return (compare_tensors("float32_repeat", reference, actual, rtol=0, atol=0),)

    def compare(reference, actual):
        import torch

        values = inputs(torch)
        fp32 = expected(torch, torch.float32, values)
        bf16 = expected(torch, torch.bfloat16, values)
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
        metrics=(parameter_rate(elements * contributions, "Gradient elements across all accumulation inputs"),),
        timing_scope="one ordered sequence of ParameterStore.accumulate calls through device completion, "
                     "excluding allocation, input transfer, reset, reduction and optimizer update",
        prepare=prepare, prepare_timing=partial(prepare, accuracy=False),
        compare=compare, compare_reference=compare_reference,
    )


__all__ = ("gradient_accumulation_case",)

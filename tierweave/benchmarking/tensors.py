"""Compare named tensor results from one immutable set of logical operands."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from functools import cache
import math

from .runner import BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark, compare_tensors
from .torch_support import device_metadata, target_device, validate_device


def _tolerances(values, outputs):
    if not isinstance(values, Mapping):
        values = dict.fromkeys(outputs, values)
    if values.keys() != outputs.keys() or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values.values()):
        raise ValueError("Expected finite nonnegative tolerances for every named result")
    return dict(values)


def _check_tensors(torch, values, schema, *, device=None, finite=True):
    if not isinstance(values, Mapping) or values.keys() != schema.keys():
        raise ValueError("Tensor names differ from the declared schema")
    for key, (shape, dtype) in schema.items():
        value = values[key]
        if (type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided
                or value.device.type not in ("cpu", "cuda") or (device is not None and value.device != device)
                or value.shape != shape or value.dtype != getattr(torch, dtype)):
            raise ValueError(f"{key} requires a dense {dtype} tensor with shape {shape} on the expected device")
        if finite and not value.detach().isfinite().all().item():
            raise ValueError(f"Nonfinite {key}")


def _input_layout(value):
    return (value.device, value.dtype, value.shape, value.stride(), value.storage_offset(), value.data_ptr())


def tensor_case(*, operation, baseline, candidates, seed, device, reference_dtype, performance_baseline,
                operands, input_shapes, outputs, reference, formula, prepare, conditions, timing_scope,
                rtol, atol, devices=("cpu", "cuda"), output_dtype="float32", observe=None,
                allow_nonfinite_inputs=False, reference_exclusion=None, logical_operands=None,
                requires_bfloat16=False, metrics=()):
    """Run a pure tensor calculation or reset private output buffers before each sample.

    Input generation, device transfers, output materialization and validation
    are all outside timing. Each preparation gets a separate copy. Only the
    accuracy reference runs on CPU regardless of the measurement device.
    """
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if reference_dtype not in ("float32", "float64"):
        raise ValueError("reference_dtype must be float32 or float64")
    if not outputs or not all(callable(fn) for fn in (operands, prepare, formula, reference)):
        raise ValueError("A tensor comparison requires named results and callable calculations")
    anchor = f"{baseline}.{reference_dtype}"
    if anchor in candidates:
        raise ValueError(f"Reference label {anchor!r} conflicts with an implementation")
    rtol, atol = _tolerances(rtol, outputs), _tolerances(atol, outputs)

    @cache
    def canonical():
        import torch

        schema = input_shapes() if callable(input_shapes) else input_shapes
        values = logical_operands
        if values is None:
            values = operands(torch, torch.Generator(device="cpu").manual_seed(seed))
        _check_tensors(torch, values, schema, finite=not allow_nonfinite_inputs)
        return {key: values[key].detach().to("cpu", copy=True) for key in schema}

    def check_outputs(torch, values, target, dtype):
        _check_tensors(torch, values, {k: (shape, dtype) for k, shape in outputs.items()}, device=target)

    @contextmanager
    def open_case(name):
        if name not in (anchor, baseline, *candidates):
            raise ValueError(f"Unknown implementation {name!r} for {operation}")
        high = name == anchor
        if not high and device.split(":")[0] not in devices:
            raise BenchmarkNotApplicable(f"{operation} requires one of {devices}")
        if name == baseline and reference_exclusion:
            raise BenchmarkNotApplicable(reference_exclusion)
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, "cpu" if high else device)
        precision = reference_dtype if high else output_dtype
        cuda = target.type == "cuda"
        with (torch.cuda.device(target) if cuda else nullcontext(), torch.inference_mode(False),
              torch.no_grad(), torch.autocast(target.type, enabled=False)):
            originals = {k: v.to(target) for k, v in canonical().items()}
            bf16 = requires_bfloat16 or any(v.dtype == torch.bfloat16 for v in originals.values())
            if cuda and bf16 and not torch.cuda.is_bf16_supported():
                raise BenchmarkUnavailable(f"{target} does not support bfloat16")
            values = {k: v.clone() for k, v in originals.items()}
            # Preparation may bind views. A later copy_ must still target the same storage and layout.
            bindings = {k: (v, _input_layout(v)) for k, v in values.items()}

            def check_bindings():
                if values.keys() != bindings.keys():
                    raise ValueError("Input tensor names changed during execution")
                for key, (value, layout) in bindings.items():
                    if values[key] is not value or value.layout != torch.strided or _input_layout(value) != layout:
                        raise ValueError(f"Modified input binding or layout for {key}")

            reset = None
            if high or name == baseline:
                def run():
                    return reference(values, getattr(torch, precision))
            else:
                prepared = prepare(name, values)
                if isinstance(prepared, str):
                    raise BenchmarkNotApplicable(prepared)
                if isinstance(prepared, tuple):
                    run, reset = prepared
                else:
                    run = prepared

            checked = None

            def before_each():
                nonlocal checked
                checked = None
                check_bindings()
                for key, value in originals.items():
                    values[key].copy_(value)
                if reset is not None:
                    reset()
                    check_bindings()

            def validate(sample):
                nonlocal checked
                check_bindings()
                for key, original in originals.items():
                    unchanged = (torch.allclose(values[key], original, rtol=0, atol=0, equal_nan=True)
                                 if allow_nonfinite_inputs else torch.equal(values[key], original))
                    if not unchanged:
                        raise ValueError(f"Modified input {key}")
                result = observe(sample, target) if observe is not None and not high and name != baseline else sample
                check_outputs(torch, result, target, precision)
                checked = sample, result

            def snapshot(sample):
                # A separate untimed observation has not passed through validate_sample.
                if checked is None or checked[0] is not sample:
                    validate(sample)
                return {k: v.detach().to("cpu", copy=True) for k, v in checked[1].items()}

            def resource_bytes():
                return {"observed": {f"tensor.{role}.{key}": value.nbytes
                                     for role, tensors in (("input", values), ("output", checked[1]))
                                     for key, value in tensors.items()}}

            metadata = {**device_metadata(torch, target), "implementation": name, "output_dtype": precision}
            sync = (lambda: torch.cuda.synchronize(target)) if cuda else (lambda: None)
            yield PreparedBenchmark(run, before_each=before_each, snapshot=snapshot, validate_sample=validate,
                                    synchronize=sync, metadata=metadata, resource_bytes=resource_bytes)

    def compare(expected, actual):
        return tuple(compare_tensors(k, expected[k], actual[k], rtol=rtol[k], atol=atol[k],
                                     allow_mixed_dtype=reference_dtype != output_dtype) for k in outputs)

    def compare_reference(expected, actual):
        import torch

        cpu = torch.device("cpu")
        with torch.inference_mode(False), torch.no_grad(), torch.autocast("cpu", enabled=False):
            independent = formula({k: v.clone() for k, v in canonical().items()}, getattr(torch, reference_dtype))
            check_outputs(torch, independent, cpu, reference_dtype)
        # A low-precision candidate's error budget must never weaken the accuracy anchor.
        relative, absolute = (1e-9, 1e-11) if reference_dtype == "float64" else (3e-4, 3e-5)
        return tuple(compare_tensors(f"formula.{k}", independent[k], actual[k],
                                     rtol=min(rtol[k], relative), atol=min(atol[k], absolute)) for k in outputs)

    return BenchmarkCase(
        name=operation, variable="implementation", reference=anchor, timed_reference=baseline,
        conditions={**conditions, "device": device, "seed": seed, "reference_dtype": reference_dtype,
                    "reference_implementation": baseline, "output_dtype": output_dtype, "rtol": rtol, "atol": atol},
        metrics=metrics, timing_scope=timing_scope, prepare=open_case, prepare_reference=lambda: open_case(anchor),
        compare=compare, compare_reference=compare_reference, performance_baseline=performance_baseline,
    )

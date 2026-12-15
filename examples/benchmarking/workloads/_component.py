"""Comparison fixtures for local GPT computations with canonical operands and gradients."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from functools import cache
from importlib.metadata import PackageNotFoundError, version
import math
import re
from typing import Any

from tierweave.benchmarking import (
    BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark, compare_tensors,
)
from tierweave.benchmarking.torch_support import device_metadata, target_device, validate_device
from tierweave.core.parameter_layout import get_parameter_layout_contract
from tierweave.modeling.gpt import (
    COMPONENT_MODES, ComponentContract, ComponentInfo, GPTBuilder, GPTComponents, GPTConfig, bind_component_contract,
    build_transformer_block, get_component_info, list_components,
)


_StateShapes = Mapping[str, tuple[int, ...]]


def operation_candidates(kind: str, operation: str) -> tuple[str, ...]:
    return tuple(info.name for info in list_components(kind) if info.operation == operation)


def activation_shape(shape: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("shape must contain three positive integers (batch, query, hidden)")
    return tuple(shape)


def _local_contract(info: ComponentInfo, mode: str, dtype: str, *, index_dtype: str | None = None) -> ComponentContract:
    inputs = {"activation": index_dtype or dtype, "weight": dtype}
    outputs = {"activation": dtype}
    contracts = [item for item in info.find_contracts(mode=mode, inputs=inputs, outputs=outputs)
                 if not item.communication and item.autocast == "disabled"
                 and item.forward.inputs == inputs and item.forward.outputs == outputs]
    if mode == "training":
        gradients = {"weight_gradient": dtype}
        if index_dtype is None:
            gradients["input_gradient"] = dtype
        contracts = [item for item in contracts if item.backward is not None
                     and item.backward.inputs == {**inputs, "output_gradient": dtype}
                     and item.backward.outputs == gradients]
    if len(contracts) != 1:
        raise BenchmarkNotApplicable("Requires one matching local precision contract with autocast disabled")
    return contracts[0]


def _metadata(info: ComponentInfo, contract: ComponentContract, torch: Any, target: Any) -> dict[str, Any]:
    dependencies = {}
    for requirement in info.dependencies:
        distribution = re.match(r"[A-Za-z0-9_.-]+", requirement)
        if distribution:
            try:
                dependencies[distribution.group()] = version(distribution.group())
            except PackageNotFoundError:
                dependencies[distribution.group()] = None
    return {**device_metadata(torch, target), "backend": info.backend, "contract": contract.to_dict(),
            "dependency_versions": dependencies}


def local_module_case(
    *, kind: str, operation: str, reference: str, config: GPTConfig, shape: tuple[int, int, int],
    dtype: str, device: str, mode: str, seed: int, rtol: float | None, atol: float | None,
    parameter_schema: str, state_shapes: _StateShapes | Callable[[], _StateShapes], timing_scope: str,
    formula: Callable[[Any, Mapping[str, Any]], Any],
    conditions: Mapping[str, Any], parameter_layout_recipe: str | None = None,
    parameter_layout_kind: str = "direct",
    weight_scale: float | Callable[[str], float] = 1.0,
    index_dtype: str | None = None, output_shape: tuple[int, ...] | None = None,
    functional: Callable[[Any, Any, Mapping[str, Any]], Any] | None = None,
    local_modules: Mapping[str, Callable[[GPTConfig], Any]] | None = None,
    build_module: Callable[[GPTBuilder], tuple[Any, Any]] | None = None,
    case_name: str | None = None, variable: str = "implementation",
) -> BenchmarkCase:
    """Use canonical state_dict keys for identical operands and named parameter gradients.

    A functional baseline runs on the target independently of the CPU formula.
    Workload-local compositions share the same state checks as registered modules.
    A composite builder returns the measured module and the varied component.
    """
    if mode not in COMPONENT_MODES or (mode == "decode" and shape[1] != 1):
        raise ValueError("mode must be training, prefill or decode; decode requires query length one")
    local_modules = dict(local_modules or {})
    local_names = set(local_modules)
    if functional is not None:
        if reference in local_names:
            raise ValueError(f"Duplicate functional baseline {reference!r}")
        local_names.add(reference)
    if local_names.intersection(operation_candidates(kind, operation)):
        raise ValueError("Local implementation conflicts with a registered implementation")
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("dtype must be float16, bfloat16, float32 or float64")
    validate_device(device)
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    loose = dtype in ("float16", "bfloat16")
    rtol = (0.03 if loose else 3e-4) if rtol is None else rtol
    atol = (0.03 if loose else 3e-5) if atol is None else atol
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    training = mode == "training"

    @cache
    def geometry():
        # Listing a manifest must not enumerate every expert and gradient.
        parameters = state_shapes() if callable(state_shapes) else state_shapes
        results = {"output": output_shape or shape}
        if training:
            if index_dtype is None:
                results["input_gradient"] = shape
            results.update((f"{key}_gradient", size) for key, size in parameters.items())
        return parameters, results

    def gradient_inputs(inputs, parameters):
        return (inputs, *parameters) if index_dtype is None else tuple(parameters)

    @cache
    def operands():
        import torch

        parameters, expected_shapes = geometry()
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def draw(size, scale=1.0):
            value = torch.randn(size, device="cpu", dtype=torch.float32, generator=generator)
            return value.mul_(scale).to(getattr(torch, dtype))

        inputs = (draw(shape) if index_dtype is None else
                  torch.randint(config.vocab_size, shape[:2], generator=generator, device="cpu",
                                dtype=getattr(torch, index_dtype)))
        weights = {key: draw(size, weight_scale(key) if callable(weight_scale) else weight_scale)
                   for key, size in parameters.items()}
        return inputs, weights, draw(expected_shapes["output"]) if training else None

    @cache
    def formula_outputs():
        """Differentiate the evaluator's CPU formula on the canonical, unmodified inputs."""
        import torch

        fixture, weights, cotangent = operands()
        with torch.set_grad_enabled(training), torch.autocast("cpu", enabled=False):
            inputs = fixture.clone().requires_grad_(training and index_dtype is None)
            parameters = {key: value.clone().requires_grad_(training) for key, value in weights.items()}
            output = formula(inputs, parameters)
            targets = gradient_inputs(inputs, parameters.values())
            gradients = torch.autograd.grad(output, targets, cotangent) if training else ()
            return (output.detach(), *gradients)

    device_type = device.split(":")[0]

    def registration(name):
        info = get_component_info(kind, name)
        if info.operation != operation or info.parameter_schema != parameter_schema:
            raise BenchmarkNotApplicable(f"Requires operation {operation} with parameter schema {parameter_schema}")
        if parameter_layout_recipe is not None and (
                info.parameter_layout_kind != parameter_layout_kind
                or info.parameter_layout_recipe != parameter_layout_recipe):
            raise BenchmarkNotApplicable(
                f"Requires {parameter_layout_kind} parameter layout {parameter_layout_recipe}")
        if device_type not in info.devices:
            raise BenchmarkNotApplicable(f"{name} has no declared {device_type} implementation")
        return info, _local_contract(info, mode, dtype, index_dtype=index_dtype)

    def build(name, torch, target, contract):
        # Factories may randomly initialize their parameters before loading canonical weights.
        devices = [target.index] if device_type == "cuda" else []
        with torch.random.fork_rng(devices=devices), torch.device("cpu"):
            torch.default_generator.manual_seed(seed)
            if device_type == "cuda":
                torch.cuda.manual_seed(seed)
            try:
                if name in local_modules:
                    module = local_modules[name](config)
                else:
                    builder = GPTBuilder(config, GPTComponents(**{kind: name}), build_transformer_block)
                    if build_module is None:
                        module = component = builder.component(kind)
                    else:
                        module, component = build_module(builder)
            except ImportError as error:
                raise BenchmarkUnavailable(str(error)) from error
        if contract is not None:
            if parameter_layout_recipe is not None and get_parameter_layout_contract(component) is None:
                raise BenchmarkNotApplicable(
                    f"Module does not declare {parameter_layout_recipe} for this configuration")
            bind_component_contract(component, contract.name, mode=mode)
        return module.to(device=target, dtype=getattr(torch, dtype)).train(training)

    @contextmanager
    def prepare(name):
        selected = None if name in local_names else registration(name)
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        with (torch.cuda.device(target) if device_type == "cuda" else nullcontext()), torch.inference_mode(False):
            if device_type == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise BenchmarkUnavailable(f"{target} does not support bfloat16")
            fixture, weights, gradient = operands()
            _, expected_shapes = geometry()
            inputs = fixture.to(target, copy=True).requires_grad_(training and index_dtype is None)
            cotangent = gradient.to(target, copy=True) if training else None
            metadata = (_metadata(*selected, torch, target) if selected is not None
                        else {**device_metadata(torch, target), "backend": "torch"})
            if functional is not None and name == reference:
                parameters = {key: value.to(target, copy=True).requires_grad_(training)
                              for key, value in weights.items()}
                parameter_bytes = sum(p.nbytes for p in parameters.values())

                def forward(value):
                    return functional(torch, value, parameters)
            else:
                forward = build(name, torch, target, selected[1] if selected is not None else None)
                with torch.no_grad():
                    forward.load_state_dict({key: value.clone() for key, value in weights.items()})
                # A forward-only implementation can store frozen weights as buffers.
                parameters = {key: forward.get_parameter(key) for key in weights} if training else {}
                parameter_bytes = sum(p.nbytes for p in forward.parameters())
            targets = gradient_inputs(inputs, parameters.values()) if training else ()
            metadata["tensor_bytes"] = {
                "input": inputs.nbytes, "parameters": parameter_bytes,
                "cotangent": cotangent.nbytes if training else 0,
            }

            def run():
                output = forward(inputs)
                if training:
                    gradients = torch.autograd.grad(output, targets, cotangent)
                    return (output, *gradients)
                return (output,)

            def validate_sample(values):
                if not isinstance(values, tuple) or len(values) != len(expected_shapes):
                    raise ValueError(f"Expected {len(expected_shapes)} tensors for {mode}")
                for (field, size), value in zip(expected_shapes.items(), values):
                    if (not isinstance(value, torch.Tensor) or value.shape != size
                            or value.device != target or value.dtype != getattr(torch, dtype)):
                        raise ValueError(f"{field} must be a {dtype} tensor of shape {size} on {target}")
                # Transfer one flag per result in a single device-to-host synchronization.
                finite = torch.stack([value.detach().isfinite().all() for value in values]).tolist()
                for field, valid in zip(expected_shapes, finite):
                    if not valid:
                        raise ValueError(f"{field} contains nonfinite values")

            def snapshot(values):
                metadata["tensor_bytes"].update({key: value.nbytes
                                                 for key, value in zip(expected_shapes, values, strict=True)})
                return tuple(value.detach().to("cpu", copy=True) for value in values)

            sync = (lambda: torch.cuda.synchronize(target)) if device_type == "cuda" else (lambda: None)
            with torch.set_grad_enabled(training), torch.autocast(device_type, enabled=False):
                yield PreparedBenchmark(run=run, synchronize=sync, validate_sample=validate_sample,
                                        snapshot=snapshot, metadata=metadata)

    def compare(reference_output, actual, *, prefix=""):
        _, expected_shapes = geometry()
        return tuple(compare_tensors(prefix + field, left, right, rtol=rtol, atol=atol)
                     for field, left, right in zip(expected_shapes, reference_output, actual, strict=True))

    def compare_reference(anchor, actual):
        # The runner uses the untimed anchor for all subsequent candidates.
        # Verify it and every timed baseline independently of the target registry.
        expected = formula_outputs()
        return (*compare(expected, anchor, prefix="anchor."),
                *compare(expected, actual, prefix="formula."),
                *compare(anchor, actual))

    return BenchmarkCase(name=case_name or operation, reference=reference, variable=variable,
                         conditions={**conditions, "shape": list(shape), "dtype": dtype, "device": device,
                                     "mode": mode, "seed": seed, "rtol": rtol, "atol": atol},
                         timing_scope=timing_scope, prepare=prepare, compare=compare,
                         compare_reference=compare_reference)

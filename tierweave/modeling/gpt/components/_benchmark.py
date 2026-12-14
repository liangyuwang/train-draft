"""Comparison fixtures for local GPT modules with floating activations and weights."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from functools import cache
from importlib.metadata import PackageNotFoundError, version
import math
import platform
import re
from typing import Any

from ....benchmarking.runner import (
    BenchmarkCase, BenchmarkNotApplicable, BenchmarkUnavailable, PreparedBenchmark, compare_tensors,
)
from ....core.parameter_layout import get_parameter_layout_contract
from ..composition import GPTBuilder
from ..config import GPTComponents, GPTConfig
from ..model import build_transformer_block
from .contracts import ComponentContract
from .registry import ComponentInfo, bind_component_contract, get_component_info, list_components


def operation_candidates(kind: str, operation: str) -> tuple[str, ...]:
    return tuple(info.name for info in list_components(kind) if info.operation == operation)


def activation_shape(shape: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(shape, (tuple, list)) or len(shape) != 3 or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError("shape must contain three positive integers (batch, query, hidden)")
    return tuple(shape)


def _local_contract(info: ComponentInfo, mode: str, dtype: str) -> ComponentContract:
    inputs = {"activation": dtype, "weight": dtype}
    outputs = {"activation": dtype}
    contracts = [item for item in info.find_contracts(mode=mode, inputs=inputs, outputs=outputs)
                 if not item.communication and item.autocast == "disabled"
                 and item.forward.inputs == inputs and item.forward.outputs == outputs]
    if mode == "training":
        contracts = [item for item in contracts if item.backward is not None
                     and item.backward.inputs == {**inputs, "output_gradient": dtype}
                     and item.backward.outputs == {"input_gradient": dtype, "weight_gradient": dtype}]
    if len(contracts) != 1:
        raise BenchmarkNotApplicable("Requires one matching local precision contract with autocast disabled")
    return contracts[0]


def _target_device(torch: Any, device: str) -> Any:
    if device == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise BenchmarkUnavailable(f"CUDA device {device} is unavailable")
    # Check the requested index before torch.device can narrow oversized ordinals.
    index = int(device.split(":")[1]) if ":" in device else torch.cuda.current_device()
    if index >= torch.cuda.device_count():
        raise BenchmarkUnavailable(f"CUDA device {device} is unavailable")
    target = torch.device("cuda", index)
    if target.index != index:
        raise BenchmarkUnavailable(f"PyTorch cannot address CUDA device {index}")
    return target


def _metadata(info: ComponentInfo, contract: ComponentContract, torch: Any, target: Any) -> dict[str, Any]:
    dependencies = {}
    for requirement in info.dependencies:
        distribution = re.match(r"[A-Za-z0-9_.-]+", requirement)
        if distribution:
            try:
                dependencies[distribution.group()] = version(distribution.group())
            except PackageNotFoundError:
                dependencies[distribution.group()] = None
    return {"backend": info.backend, "contract": contract.to_dict(), "device": str(target),
            "device_name": torch.cuda.get_device_name(target) if target.type == "cuda" else platform.machine(),
            "platform": platform.platform(), "torch_version": str(torch.__version__),
            "dependency_versions": dependencies, "cuda_version": torch.version.cuda,
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "torch_num_threads": torch.get_num_threads()}


def local_module_case(
    *, kind: str, operation: str, reference: str, config: GPTConfig, shape: tuple[int, int, int],
    dtype: str, device: str, mode: str, seed: int, rtol: float | None, atol: float | None,
    parameter_schema: str, state_shapes: Mapping[str, tuple[int, ...]], timing_scope: str,
    conditions: Mapping[str, Any], parameter_layout_recipe: str | None = None, weight_scale: float = 1.0,
) -> BenchmarkCase:
    """Use canonical state_dict keys for identical operands and named parameter gradients."""
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("dtype must be float16, bfloat16, float32 or float64")
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("device must be cpu, cuda or cuda:<index>")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    loose = dtype in ("float16", "bfloat16")
    rtol = (0.03 if loose else 3e-4) if rtol is None else rtol
    atol = (0.03 if loose else 3e-5) if atol is None else atol
    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (rtol, atol)):
        raise ValueError("rtol and atol must be finite and nonnegative")
    training = mode == "training"
    fields = ("output", "input_gradient", *(f"{key}_gradient" for key in state_shapes)) if training else ("output",)

    @cache
    def operands():
        import torch

        generator = torch.Generator(device="cpu").manual_seed(seed)

        def draw(size, scale=1.0):
            value = torch.randn(size, device="cpu", dtype=torch.float32, generator=generator)
            return value.mul_(scale).to(getattr(torch, dtype))

        hidden = draw(shape)
        weights = {key: draw(size, weight_scale) for key, size in state_shapes.items()}
        return hidden, weights, draw(shape) if training else None

    @contextmanager
    def prepare(name):
        info = get_component_info(kind, name)
        if info.operation != operation or info.parameter_schema != parameter_schema:
            raise BenchmarkNotApplicable(f"Requires operation {operation} with parameter schema {parameter_schema}")
        if parameter_layout_recipe is not None and (
                info.parameter_layout_kind != "direct" or info.parameter_layout_recipe != parameter_layout_recipe):
            raise BenchmarkNotApplicable(f"Requires direct parameter layout {parameter_layout_recipe}")
        device_type = device.split(":")[0]
        if device_type not in info.devices:
            raise BenchmarkNotApplicable(f"{name} has no declared {device_type} implementation")
        contract = _local_contract(info, mode, dtype)
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = _target_device(torch, device)
        with (torch.cuda.device(target) if device_type == "cuda" else nullcontext()), torch.inference_mode(False):
            if device_type == "cuda" and dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
                raise BenchmarkUnavailable(f"{target} does not support bfloat16")
            try:
                builder = GPTBuilder(config, GPTComponents(**{kind: name}), build_transformer_block)
                # Factories may randomly initialize their parameters before loading canonical weights.
                devices = [target.index] if device_type == "cuda" else []
                with torch.random.fork_rng(devices=devices), torch.device("cpu"):
                    torch.default_generator.manual_seed(seed)
                    if device_type == "cuda":
                        torch.cuda.manual_seed(seed)
                    module = builder.component(kind)
            except ImportError as error:
                raise BenchmarkUnavailable(str(error)) from error
            # GPTBuilder permits factories to declare an unknown layout for a specific configuration.
            if parameter_layout_recipe is not None and get_parameter_layout_contract(module) is None:
                raise BenchmarkNotApplicable(f"Module does not declare {parameter_layout_recipe} for this configuration")
            bind_component_contract(module, contract.name, mode=mode)
            module.to(device=target, dtype=getattr(torch, dtype)).train(training)
            fixture, weights, gradient = operands()
            with torch.no_grad():
                module.load_state_dict(weights)
                hidden = fixture.to(target, copy=True).requires_grad_(training)
                cotangent = gradient.to(target, copy=True) if training else None
            parameters = tuple(module.get_parameter(key) for key in weights) if training else ()

            def run():
                output = module(hidden)
                if training:
                    gradients = torch.autograd.grad(output, (hidden, *parameters), cotangent)
                    return (output, *gradients)
                return (output,)

            def snapshot(values):
                return tuple(value.detach().to("cpu", copy=True) for value in values)

            sync = (lambda: torch.cuda.synchronize(target)) if device_type == "cuda" else (lambda: None)
            with torch.set_grad_enabled(training), torch.autocast(device_type, enabled=False):
                yield PreparedBenchmark(run=run, synchronize=sync, snapshot=snapshot,
                                        metadata=_metadata(info, contract, torch, target))

    def compare(reference_output, actual):
        return tuple(compare_tensors(field, left, right, rtol=rtol, atol=atol)
                     for field, left, right in zip(fields, reference_output, actual, strict=True))

    return BenchmarkCase(name=operation, reference=reference, variable="implementation",
                         conditions={**conditions, "shape": list(shape), "dtype": dtype, "device": device,
                                     "mode": mode, "seed": seed, "rtol": rtol, "atol": atol},
                         timing_scope=timing_scope, prepare=prepare, compare=compare)

"""Compare local modules with canonical operands, independent formulas and named gradients."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from functools import cache
from importlib.metadata import PackageNotFoundError, version
import math
import re
from typing import Any, Protocol

from ..core.parameter_layout import get_parameter_layout_contract
from .backends.torch import (
    TORCH_DEVICES, device_metadata, device_scope, module_rng, require_bfloat16, target_device, validate_device,
)
from .errors import BenchmarkNotApplicable, BenchmarkUnavailable
from .runner import BenchmarkCase, PreparedBenchmark, compare_tensors


class ModuleSource(Protocol):
    """Construction and contract operations supplied by a component registry."""

    COMPONENT_MODES: tuple[str, ...]

    def list_components(self, kind: str | None = None) -> tuple[Any, ...]: ...
    def get_component_info(self, kind: str, selection: str) -> Any: ...
    def component_builder(self, config: Any, kind: str, name: str) -> Any: ...
    def bind_component_contract(self, module: Any, contract: str, *, mode: str) -> Any: ...


_StateShapes = Mapping[str, tuple[int, ...]]


def _tensor_arguments(torch, value, path="kwargs"):
    """Find tensor leaves even when a module groups arguments into containers."""
    if torch.is_tensor(value):
        yield path, value
    elif isinstance(value, Mapping):
        for key, child in value.items():
            yield from _tensor_arguments(torch, child, f"{path}[{key!r}]")
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from _tensor_arguments(torch, child, f"{path}[{index}]")


def _logical_operands(values, shape, parameters, output_shape, *, dtype, index_dtype, index_limit, training):
    """Validate complete caller-owned operands and isolate them from autograd and module mutations."""
    import torch

    inputs, weights, gradient = values
    if not isinstance(weights, Mapping) or weights.keys() != parameters.keys():
        raise ValueError("Logical weights must match the declared state keys exactly")
    if (gradient is not None) != training:
        raise ValueError("Supply an output_gradient exactly for training")

    def copy_tensor(name, tensor, size, *, indices=False):
        if (type(tensor) not in (torch.Tensor, torch.nn.Parameter) or tensor.layout != torch.strided
                or tensor.device.type not in TORCH_DEVICES or tensor.shape != size):
            raise ValueError(f"{name} requires a complete dense tensor of shape {size}")
        if indices:
            if tensor.dtype != getattr(torch, index_dtype):
                raise ValueError(f"{name} requires {index_dtype} indices")
        elif not tensor.is_floating_point():
            raise ValueError(f"{name} requires floating point values")
        value = tensor.detach().to(device="cpu", dtype=getattr(torch, index_dtype if indices else dtype), copy=True)
        if indices:
            if value.min().item() < 0 or value.max().item() >= index_limit:
                raise ValueError(f"{name} indices are out of bounds")
        elif not value.isfinite().all().item():
            raise ValueError(f"{name} must be finite")
        return value

    inputs = copy_tensor("inputs", inputs, shape, indices=index_dtype is not None)
    state = {key: copy_tensor(key, weights[key], size) for key, size in parameters.items()}
    cotangent = copy_tensor("output_gradient", gradient, output_shape) if training else None
    return inputs, state, cotangent


def operation_candidates(source: ModuleSource, kind: str, operation: str, *, mode: str | None = None) -> tuple[str, ...]:
    return tuple(info.name for info in source.list_components(kind)
                 if info.operation == operation and (mode is None or mode in info.modes))


def activation_shape(shape: tuple[int, ...], *, rank: int = 3) -> tuple[int, ...]:
    if not isinstance(shape, (tuple, list)) or len(shape) != rank or any(type(n) is not int or n < 1 for n in shape):
        raise ValueError(f"shape must contain {rank} positive integers")
    return tuple(shape)


def local_contract(info: Any, mode: str, dtype: str, *, index_dtype: str | None = None) -> Any:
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


def _metadata(info: Any, contract: Any, torch: Any, target: Any) -> dict[str, Any]:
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
    source: ModuleSource, *, kind: str, operation: str, reference: str, config: Any,
    shape: tuple[int, ...],
    dtype: str, device: str, mode: str, seed: int, rtol: float | None, atol: float | None,
    parameter_schema: str, state_shapes: _StateShapes | Callable[[], _StateShapes], timing_scope: str,
    formula: Callable[[Any, Mapping[str, Any]], Any],
    conditions: Mapping[str, Any], parameter_layout_recipe: str | None = None,
    parameter_layout_kind: str = "direct",
    weight_scale: float | Callable[[str], float] = 1.0,
    index_dtype: str | None = None, index_limit: int | None = None,
    input_shape: tuple[int, ...] | None = None, output_shape: tuple[int, ...] | None = None,
    functional: Callable[[Any, Any, Mapping[str, Any]], Any] | None = None,
    prepare_kwargs: Callable[[Any, Any], Mapping[str, Any]] | None = None,
    local_modules: Mapping[str, Callable[[Any, Callable[[str, str], Any]], Any]] | None = None,
    check_candidate: Callable[[str, Any], tuple[str, str] | None] | None = None,
    build_module: Callable[[Any], tuple[Any, Any]] | None = None,
    case_name: str | None = None, variable: str = "implementation", metrics=(), describe_operands=None,
    reference_dtype: str | None = None, performance_baseline: str | None = None,
    logical_operands: tuple[Any, Mapping[str, Any], Any] | None = None,
) -> BenchmarkCase:
    """Use canonical state_dict keys for identical operands and named parameter gradients.

    A functional baseline runs on the target independently of the CPU formula.
    Local compositions receive the configuration and a factory for contract-bound submodules.
    Optional implementation checks run on the selected device before allocating operands.
    A composite builder returns the measured module and the varied component.
    """
    if mode not in source.COMPONENT_MODES:
        raise ValueError(f"Expected one of the declared component modes {source.COMPONENT_MODES}")
    if input_shape is None:
        input_shape = shape
    local_modules = dict(local_modules or {})
    local_names = set(local_modules)
    if functional is not None:
        if reference in local_names:
            raise ValueError(f"Duplicate functional baseline {reference!r}")
        local_names.add(reference)
    if local_names and local_names.intersection(operation_candidates(source, kind, operation)):
        raise ValueError("Local implementation conflicts with a registered implementation")
    if dtype not in ("float16", "bfloat16", "float32", "float64"):
        raise ValueError("dtype must be float16, bfloat16, float32 or float64")
    if reference_dtype is None:
        reference_dtype = dtype
    if reference_dtype != dtype and reference_dtype not in ("float32", "float64"):
        raise ValueError("reference_dtype must match dtype or be float32 or float64")
    if dtype == "float64" and reference_dtype != dtype:
        raise ValueError("reference_dtype cannot be less precise than float64 inputs")
    separate = reference_dtype != dtype
    anchor_name = f"{reference}.{reference_dtype}" if separate else reference
    if separate and (anchor_name in local_names or anchor_name in operation_candidates(source, kind, operation)):
        raise ValueError(f"The logical reference label {anchor_name!r} conflicts with a timed implementation")
    if index_dtype is not None and (index_dtype not in ("int32", "int64")
                                    or type(index_limit) is not int or index_limit < 1):
        raise ValueError("Indexed inputs require an integer dtype and a positive upper bound")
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
                results["input_gradient"] = input_shape
            results.update((f"{key}_gradient", size) for key, size in parameters.items())
        return parameters, results

    def gradient_inputs(inputs, parameters):
        return (inputs, *parameters) if index_dtype is None else tuple(parameters)

    @cache
    def operands():
        import torch

        parameters, expected_shapes = geometry()
        if logical_operands is not None:
            return _logical_operands(logical_operands, input_shape, parameters, expected_shapes["output"],
                                     dtype=dtype, index_dtype=index_dtype, index_limit=index_limit, training=training)
        generator = torch.Generator(device="cpu").manual_seed(seed)

        def draw(size, scale=1.0):
            value = torch.randn(size, device="cpu", dtype=torch.float32, generator=generator)
            return value.mul_(scale).to(getattr(torch, dtype))

        inputs = (draw(input_shape) if index_dtype is None else
                  torch.randint(index_limit, input_shape, generator=generator, device="cpu",
                                dtype=getattr(torch, index_dtype)))
        weights = {key: draw(size, weight_scale(key) if callable(weight_scale) else weight_scale)
                   for key, size in parameters.items()}
        return inputs, weights, draw(expected_shapes["output"]) if training else None

    @cache
    def reference_operands():
        # Promote the actual measured operands. Regenerating or re-rounding weights
        # would also change the inputs to routing decisions and gradient checks.
        import torch

        fixture, weights, cotangent = operands()
        precision = getattr(torch, reference_dtype)
        return (fixture if index_dtype else fixture.to(precision),
                {key: value.to(precision) for key, value in weights.items()},
                cotangent.to(precision) if training else None)

    @cache
    def formula_outputs():
        """Differentiate the evaluator's CPU formula on the canonical, unmodified inputs."""
        import torch

        fixture, weights, cotangent = reference_operands()
        with torch.set_grad_enabled(training), torch.autocast("cpu", enabled=False):
            inputs = fixture.clone().requires_grad_(training and index_dtype is None)
            parameters = {key: value.clone().requires_grad_(training) for key, value in weights.items()}
            kwargs = prepare_kwargs(torch, inputs.device) if prepare_kwargs is not None else {}
            output = formula(inputs, parameters, **kwargs)
            targets = gradient_inputs(inputs, parameters.values())
            gradients = torch.autograd.grad(output, targets, cotangent) if training else ()
            return (output.detach(), *gradients)

    device_type = device.split(":")[0]

    def registration(name, precision):
        info = source.get_component_info(kind, name)
        if info.operation != operation or info.parameter_schema != parameter_schema:
            raise BenchmarkNotApplicable(f"Requires operation {operation} with parameter schema {parameter_schema}")
        if parameter_layout_recipe is not None and (
                info.parameter_layout_kind != parameter_layout_kind
                or info.parameter_layout_recipe != parameter_layout_recipe):
            raise BenchmarkNotApplicable(
                f"Requires {parameter_layout_kind} parameter layout {parameter_layout_recipe}")
        if device_type not in info.devices:
            raise BenchmarkNotApplicable(f"{name} has no declared {device_type} implementation")
        return info, local_contract(info, mode, precision, index_dtype=index_dtype)

    def build_component(slot, implementation):
        info = source.get_component_info(slot, implementation)
        if device_type not in info.devices:
            raise BenchmarkNotApplicable(f"{implementation} has no declared {device_type} implementation")
        contract = local_contract(info, mode, dtype)
        module = source.component_builder(config, slot, implementation).component(slot)
        source.bind_component_contract(module, contract.name, mode=mode)
        return module

    def build(name, torch, target, contract, precision):
        # Factories may randomly initialize their parameters before loading canonical weights.
        with module_rng(torch, target, seed):
            try:
                if name in local_modules:
                    module = local_modules[name](config, build_component)
                else:
                    builder = source.component_builder(config, kind, name)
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
            source.bind_component_contract(component, contract.name, mode=mode)
        return module.to(device=target, dtype=getattr(torch, precision)).train(training)

    @contextmanager
    def prepare(name):
        precision = reference_dtype if name == anchor_name else dtype
        if name == anchor_name:
            name = reference
        selected = None if name in local_names else registration(name, precision)
        try:
            import torch
        except ImportError as error:
            raise BenchmarkUnavailable(str(error)) from error
        target = target_device(torch, device)
        with device_scope(torch, target) as sync, torch.inference_mode(False):
            if precision == "bfloat16":
                require_bfloat16(torch, target)
            if selected is not None and check_candidate is not None:
                issue = check_candidate(name, torch)
                if issue is not None:
                    status, reason = issue
                    if status == "not_applicable":
                        raise BenchmarkNotApplicable(reason)
                    if status == "unavailable":
                        raise BenchmarkUnavailable(reason)
                    raise ValueError(f"Unknown candidate status {status!r}")
            fixture, weights, gradient = reference_operands() if precision != dtype else operands()
            _, expected_shapes = geometry()
            inputs = fixture.to(target, copy=True).requires_grad_(training and index_dtype is None)
            cotangent = gradient.to(target, copy=True) if training else None
            metadata = (_metadata(*selected, torch, target) if selected is not None
                        else {**device_metadata(torch, target), "backend": "torch"})
            metadata["dtype"] = precision
            if describe_operands is not None:
                metadata.update(describe_operands(fixture, weights))
            kwargs = prepare_kwargs(torch, target) if prepare_kwargs is not None else None
            use_functional = functional is not None and name == reference
            if use_functional:
                parameters = {key: value.to(target, copy=True).requires_grad_(training)
                              for key, value in weights.items()}
                parameter_bytes = sum(p.nbytes for p in parameters.values())

                def forward(value, **options):
                    return functional(torch, value, parameters, **options)
            else:
                forward = build(name, torch, target, selected[1] if selected is not None else None, precision)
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

            def bound_operands():
                yield "input", inputs
                if training:
                    yield "cotangent", cotangent
                if kwargs:
                    yield from _tensor_arguments(torch, kwargs)
                if use_functional:
                    yield from parameters.items()
                else:
                    yield from forward.named_parameters()
                    yield from ((k, v) for k, v in forward.named_buffers() if k in weights)

            # Check both replacement and in-place writes without copying operands or reading device data.
            versions = tuple((key, value, value._version) for key, value in bound_operands())

            def check_operands():
                current = bound_operands()
                for key, value, version in versions:
                    field, tensor = next(current, (None, None))
                    if field != key or tensor is not value or value._version != version:
                        raise RuntimeError(f"Modified module operand {key}")
                if next(current, None) is not None:
                    raise RuntimeError("Modified module operand bindings")

            def run():
                output = forward(inputs) if kwargs is None else forward(inputs, **kwargs)
                if training:
                    gradients = torch.autograd.grad(output, targets, cotangent)
                    return (output, *gradients)
                return (output,)

            def validate_sample(values):
                check_operands()
                if not isinstance(values, tuple) or len(values) != len(expected_shapes):
                    raise ValueError(f"Expected {len(expected_shapes)} tensors for {mode}")
                for (field, size), value in zip(expected_shapes.items(), values):
                    if (not isinstance(value, torch.Tensor) or value.shape != size
                            or value.device != target or value.dtype != getattr(torch, precision)):
                        raise ValueError(f"{field} must be a {precision} tensor of shape {size} on {target}")
                # Transfer one flag per result in a single device-to-host synchronization.
                finite = torch.stack([value.detach().isfinite().all() for value in values]).tolist()
                for field, valid in zip(expected_shapes, finite):
                    if not valid:
                        raise ValueError(f"{field} contains nonfinite values")
                # Performance and resource passes validate results without taking a CPU snapshot.
                if "output" not in metadata["tensor_bytes"]:
                    metadata["tensor_bytes"].update({key: value.nbytes
                                                     for key, value in zip(expected_shapes, values, strict=True)})

            def snapshot(values):
                check_operands()
                return tuple(value.detach().to("cpu", copy=True) for value in values)

            with torch.set_grad_enabled(training), torch.autocast(device_type, enabled=False):
                yield PreparedBenchmark(run=run, synchronize=sync, before_each=check_operands,
                                        validate_sample=validate_sample,
                                        snapshot=snapshot, metadata=metadata)

    def compare(reference_output, actual, *, prefix="", validating_reference=False):
        import torch

        _, expected_shapes = geometry()
        strict = separate and validating_reference
        checks = []
        for field, left, right in zip(expected_shapes, reference_output, actual, strict=True):
            if separate and not validating_reference and right.dtype != getattr(torch, dtype):
                raise ValueError(f"{field} must use the measured dtype {dtype}")
            checks.append(compare_tensors(prefix + field, left, right,
                                          rtol=min(rtol, 3e-4) if strict else rtol,
                                          atol=min(atol, 3e-5) if strict else atol,
                                          allow_mixed_dtype=separate and not validating_reference))
        return tuple(checks)

    def compare_reference(anchor, actual):
        # The runner uses the untimed anchor for all subsequent candidates.
        # Verify it and every timed baseline independently of the target registry.
        expected = formula_outputs()
        if logical_operands is not None:
            return compare(expected, anchor, validating_reference=True)
        if separate:
            return compare(expected, anchor, prefix="formula.", validating_reference=True)
        return (*compare(expected, anchor, prefix="anchor."),
                *compare(expected, actual, prefix="formula."),
                *compare(anchor, actual))

    return BenchmarkCase(name=case_name or operation, variable=variable,
                         reference=anchor_name, prepare_reference=(lambda: prepare(anchor_name)) if separate else None,
                         timed_reference=reference if separate else None,
                         performance_baseline=performance_baseline,
                         conditions={**conditions, "shape": list(shape), "dtype": dtype, "device": device,
                                     "reference_dtype": reference_dtype, "reference_implementation": reference,
                                     "mode": mode, "seed": seed, "rtol": rtol, "atol": atol},
                         timing_scope=timing_scope, prepare=prepare, compare=compare,
                         metrics=metrics(mode=mode, dtype=dtype) if callable(metrics) else metrics,
                         compare_reference=compare_reference)

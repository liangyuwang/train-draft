"""Eager calculation within a ready, single-owner optimizer bucket."""
from __future__ import annotations

from typing import Any

from ...core.cache import VersionedDict
from ...core.step_context import scalar_signature
from .base import candidate_intervals, disjoint_candidates
from .config import OptimizerConfig
from .registry import builtin_calculation, get_optimizer
from .runtime import RuntimeOptimizerConfig


_CONFIG_FIELDS = tuple(OptimizerConfig.__dataclass_fields__)


def _calculate(request: tuple, mode: str, coefficient: Any) -> tuple:
    value, state, config, step = request
    algorithm = get_optimizer(config)
    if mode == "finish":
        return algorithm.finish(value, config, step), {}
    calculate = algorithm.prepare if mode == "prepare" else algorithm.update_direction
    return calculate(algorithm.scale_gradient(value, coefficient), state, config, step)


def _request_spec(request, destination, byte_limit, coefficient, mode, checked):
    """Return (device, batch key) for a pure request, or None for an ordering barrier."""
    import torch

    value, state, config, step = request
    if type(config) not in (OptimizerConfig, RuntimeOptimizerConfig) or type(config.kind) is not str:
        return None
    if config.kind not in checked:
        calculation = builtin_calculation(config.kind)
        checked[config.kind] = calculation.algorithm if calculation is not None and calculation.matches() else None
    algorithm = checked[config.kind]
    if (algorithm is None or type(value) is not torch.Tensor or value.layout != torch.strided or not value.numel()
            or value.dtype not in (torch.float32, torch.bfloat16) or value.device.type not in ("cpu", "cuda")
            or (destination is not None and not value.is_contiguous()) or value.has_names() or value.requires_grad
            or torch.is_autocast_enabled(value.device.type)):
        return None
    if (type(step) is not int or step < 1 or type(state) not in (dict, VersionedDict)
            or any(type(name) is not str for name in state)
            or (type(coefficient) not in (float, int) and (
                type(coefficient) is not torch.Tensor or coefficient.ndim or coefficient.device != value.device
                or coefficient.layout != torch.strided or coefficient.requires_grad))):
        return None
    outputs = ()
    if destination is not None:
        target, target_state = destination
        if (type(target_state) is not dict or any(type(name) is not str for name in target_state)
                or state.keys() != target_state.keys()):
            return None
        outputs = (target, *target_state.values())
    if any(type(tensor) is not torch.Tensor or tensor.layout != torch.strided
           or tensor.shape != value.shape or tensor.device != value.device
           or tensor.dtype != torch.float32 or not tensor.is_contiguous() or tensor.has_names() or tensor.requires_grad
           for tensor in (*state.values(), *outputs)):
        return None
    # Only validated built-in calculations can move across each other. A
    # malformed request must fail at its original position, before later work.
    try:
        settings = tuple(scalar_signature(getattr(config, field)) for field in _CONFIG_FIELDS)
        plan = algorithm.plan(tuple(value.shape), config)
    except (TypeError, ValueError):
        return None
    if mode == "finish":
        if (not plan.has_cpu_transform or state
                or value.dtype != getattr(torch, plan.phases[plan.cpu_offload_boundary].input_dtype)):
            return None
    elif state.keys() != plan.state_name_set:
        return None
    cost = algorithm.eager_matrix_batch_bytes_per_element(config)
    limit = byte_limit // (cost * value.numel()) if cost else 0
    key = ((limit, value.shape, value.dtype, settings, step, tuple(state))
           if value.ndim >= 2 and limit >= 2 and algorithm.supports_independent_matrix_batches else None)
    return value.device, key


def _write_batch(items: tuple, mode: str, coefficient: Any) -> None:
    import torch

    # Only store-owned candidate buffers escape the chunk. Stacks, intermediates
    # and split results have no ownership of transfer slots or optimizer state.
    with torch.no_grad():
        requests, destinations = zip(*items)
        gradients, states, _, _ = zip(*requests)
        _, state, config, step = requests[0]
        values = torch.stack(gradients)
        packed_state = {name: torch.stack([member[name] for member in states]) for name in state}
        directions, new_states = _calculate((values, packed_state, config, step), mode, coefficient)
        for index, (target, target_state) in enumerate(destinations):
            target.copy_(directions[index])
            for name, updated in new_states.items():
                target_state[name].copy_(updated[index])


def _run_span(requests, destinations, start, stop, groups, mode, coefficient):
    # Check every crossed request, including singletons and AdamW, before a
    # write can move ahead of its original position. Do no address analysis
    # for spans that cannot form a batch.
    import torch

    chunks = {}
    packed = set()
    if any(len(indices) > 1 for indices in groups.values()):
        # Managed tasks allocate independent destinations only once their
        # chunk is admitted. Bucket destinations are existing writable views.
        safe = destinations[start] is None
        if not safe:
            gradients, states, _, _ = zip(*requests[start:stop])
            safe = disjoint_candidates(candidate_intervals(gradients, states, destinations[start:stop],
                                       coefficient if type(coefficient) is torch.Tensor else None))
        if safe:
            for key, indices in groups.items():
                limit = key[0]
                for offset in range(0, len(indices), limit):
                    chunk = indices[offset:offset + limit]
                    if len(chunk) > 1:
                        chunks[chunk[0]] = chunk
                        packed.update(chunk)

    for index in range(start, stop):
        if index in chunks:
            indices = chunks[index]
            if destinations[index] is None:
                for i in indices:
                    value, state, _, _ = requests[i]
                    destinations[i] = (torch.empty_like(value, dtype=torch.float32),
                                       {name: torch.empty_like(tensor) for name, tensor in state.items()})
            _write_batch(tuple((requests[i], destinations[i]) for i in indices), mode, coefficient)
        yield destinations[index] if index in packed else _calculate(requests[index], mode, coefficient)


def _grouped_math(requests, destinations, byte_limit, mode, coefficient):
    start, device, groups, checked = 0, None, {}, {}
    for index, (request, destination) in enumerate(zip(requests, destinations, strict=True)):
        spec = _request_spec(request, destination, byte_limit, coefficient, mode, checked)
        if spec is None or (device is not None and device != spec[0]):
            yield from _run_span(requests, destinations, start, index, groups, mode, coefficient)
            groups.clear()
            if spec is None:
                yield _calculate(request, mode, coefficient)
                # The opaque computation may change optimizers or dispatch.
                if not _ordinary_dispatch():
                    for later in requests[index + 1:]:
                        yield _calculate(later, mode, coefficient)
                    return
                checked.clear()
                start, device = index + 1, None
                continue
            start = index
        device, key = spec
        if key is not None:
            groups.setdefault(key, []).append(index)
    yield from _run_span(requests, destinations, start, len(requests), groups, mode, coefficient)


def _ordinary_dispatch():
    import torch

    # Dispatch modes can observe each operation even on ordinary Tensors.
    dispatch_depth = getattr(torch._C, "_len_torch_dispatch_stack", None)
    function_mode = getattr(torch._C, "_is_torch_function_mode_enabled", None)
    return (dispatch_depth and function_mode and not dispatch_depth() and not function_mode()
            and torch.get_float32_matmul_precision() == "highest")


def can_stage_task_batch(operands, byte_limit):
    """Prove that staging this microgroup's independent inputs together is observable only as pure math.

    Unknown callbacks can inspect a previous candidate or change a later CPU
    state before its upload. Keep their original per-task preparation order.
    """
    import torch

    if not _ordinary_dispatch():
        return False
    checked, shapes = {}, set()
    repeated = False
    for gradient, state, config, math_shape in operands:
        if (type(config) not in (OptimizerConfig, RuntimeOptimizerConfig)
                or any(type(getattr(config, name)) not in (bool, int, float, str) for name in _CONFIG_FIELDS)
                or type(state) is not dict or any(type(name) is not str for name in state)
                or any(type(value) is not torch.Tensor for value in (gradient, *state.values()))):
            return False
        if config.kind not in checked:
            calc = builtin_calculation(config.kind)
            if calc is None or not calc.matches():
                return False
            checked[config.kind] = calc
        cost = checked[config.kind].algorithm.eager_matrix_batch_bytes_per_element(config)
        if cost and 2 * cost * gradient.numel() <= byte_limit:
            hint = (config.kind, math_shape, gradient.dtype, gradient.device)
            repeated |= hint in shapes
            shapes.add(hint)
    return repeated


def _has_repeated_matrix(requests, byte_limit):
    import torch

    # Most ordinary buckets contain unrelated shapes or only one matrix.
    # This metadata-only prefilter never calls an optimizer or looks at data.
    seen = set()
    for value, _, config, _ in requests:
        if type(config) in (OptimizerConfig, RuntimeOptimizerConfig) and type(config.kind) is str:
            calculation = builtin_calculation(config.kind)
            if (calculation is not None and calculation.element_bytes and type(value) is torch.Tensor
                    and value.layout == torch.strided and value.ndim >= 2
                    and value.numel() * 2 * calculation.element_bytes <= byte_limit):
                hint = (config.kind, value.device, value.shape, value.dtype)
                if hint in seen:
                    return True
                seen.add(hint)
    return False


def eager_optimizer_math(requests: tuple, mode: str, coefficient: Any, destinations: tuple | list | None,
                         matrix_batch_bytes: int):
    if (matrix_batch_bytes and len(requests) > 1 and destinations is not None and mode in ("update", "finish")
            and _ordinary_dispatch() and _has_repeated_matrix(requests, matrix_batch_bytes)):
        yield from _grouped_math(requests, destinations, matrix_batch_bytes, mode, coefficient)
        return
    for request in requests:
        yield _calculate(request, mode, coefficient)

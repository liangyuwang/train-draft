"""Runtime admission of byte-bounded independent optimizer matrices.

Both native and eager calculations consume the same eligibility and alias
proofs. No tensor, control value or storage address is cached across steps.
"""
from __future__ import annotations

from ...core.cache import VersionedDict
from ...core.step_context import scalar_signature
from .base import candidate_intervals, disjoint_candidates
from .config import OptimizerConfig
from .registry import builtin_calculation
from .runtime import RuntimeOptimizerConfig


_CONFIG_FIELDS = tuple(OptimizerConfig.__dataclass_fields__)


def _request_spec(request, destination, byte_limit, coefficient, mode, checked, *, cpu_state_inputs=False):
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
        if (cpu_state_inputs or type(target_state) is not dict or any(type(name) is not str for name in target_state)
                or state.keys() != target_state.keys()):
            return None
        outputs = (target, *target_state.values())
    state_device = torch.device("cpu") if cpu_state_inputs else value.device
    if any(type(tensor) is not torch.Tensor or tensor.layout != torch.strided
           or tensor.shape != value.shape or tensor.device != state_device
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


def _span_chunks(requests, destinations, start, stop, groups, coefficient):
    # Check every crossed request, including singletons and AdamW, before a
    # write can move ahead of its original position. Do no address analysis
    # for spans that cannot form a batch.
    import torch

    if not any(len(indices) > 1 for indices in groups.values()):
        return ()
    if destinations is not None:
        targets = destinations[start:stop]
        if any(target is not None for target in targets):
            gradients, states, _, _ = zip(*requests[start:stop])
            if any(target is None for target in targets) or not disjoint_candidates(candidate_intervals(
                    gradients, states, targets, coefficient if type(coefficient) is torch.Tensor else None)):
                return ()
    chunks = []
    for key, indices in groups.items():
        limit = key[0]
        for offset in range(0, len(indices), limit):
            chunk = indices[offset:offset + limit]
            if len(chunk) > 1:
                chunks.append(tuple(chunk))
    return tuple(chunks)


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


def matrix_batch_spans(requests, mode, coefficient, destinations, byte_limit, *, cpu_state_inputs=False):
    """Yield a range and its admitted chunks. None marks an observable barrier."""
    if (not byte_limit or len(requests) < 2 or mode not in ("update", "finish")
            or not _ordinary_dispatch() or not _has_repeated_matrix(requests, byte_limit)):
        yield 0, len(requests), ()
        return
    start, device, groups, checked = 0, None, {}, {}
    for index, request in enumerate(requests):
        target = None if destinations is None else destinations[index]
        spec = _request_spec(request, target, byte_limit, coefficient, mode, checked,
                             cpu_state_inputs=cpu_state_inputs)
        if spec is None or (device is not None and device != spec[0]):
            if start < index:
                yield start, index, _span_chunks(requests, destinations, start, index, groups, coefficient)
            groups.clear()
            if spec is None:
                yield index, index + 1, None
                if not _ordinary_dispatch():
                    yield index + 1, len(requests), ()
                    return
                checked.clear()
                start, device = index + 1, None
                continue
            start = index
        device, key = spec
        if key is not None:
            groups.setdefault(key, []).append(index)
    if start < len(requests):
        yield start, len(requests), _span_chunks(requests, destinations, start, len(requests), groups, coefficient)


def matrix_batch_chunks(requests, mode, coefficient, destinations, byte_limit, *, cpu_state_inputs=False):
    """Select a specialization from live inputs.

    A TP group with private outputs may preflight its declared CPU state before
    staging. Its FP32 contiguous tensors preserve their geometry on transfer.
    """
    chunks = []
    for _, _, admitted in matrix_batch_spans(requests, mode, coefficient, destinations, byte_limit,
                                              cpu_state_inputs=cpu_state_inputs):
        if admitted is None:
            # A callback can change dispatch or later inputs. Eager resumes
            # checking after it executes; a prepared graph cannot assume this.
            break
        chunks.extend(admitted)
    return tuple(chunks)

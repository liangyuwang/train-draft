"""Map complete logical tensors to one module's declared local coordinates."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..core.parameter_sharding import collect_parameter_sharding
from .backends.torch import TORCH_DEVICES


def _tensor(value, key):
    import torch

    if (type(value) not in (torch.Tensor, torch.nn.Parameter) or value.layout != torch.strided
            or value.device.type not in TORCH_DEVICES or not value.is_floating_point()):
        raise ValueError(f"{key} must be a plain strided floating CPU or CUDA tensor")
    return value.detach()


def _parameters(module, values, suffix):
    import torch

    declarations = collect_parameter_sharding(module)
    local = {}
    for key, parameter in module.named_parameters(remove_duplicate=False):
        field = key + suffix
        if field not in values:
            raise ValueError(f"Missing logical tensor {field!r}")
        tensor = _tensor(values[field], field)
        shard = declarations[key][1] if key in declarations else None
        expected = shard.global_shape if shard is not None else tuple(parameter.shape)
        if tuple(tensor.shape) != expected:
            raise ValueError(f"{field} requires logical shape {expected}")
        if shard is None or shard.axis is None:
            local[field] = tensor.clone()
        else:
            parts = [tensor.narrow(shard.axis, start, stop - start) for start, stop in shard.ranges]
            local[field] = torch.cat(parts, dim=shard.axis)
    return local


def project_parameters(module: Any, weights: Mapping[str, Any]) -> dict[str, Any]:
    """Copy local weights using declared shards and globally named whole parameters.

    Each local name must exist in the complete mapping. This also handles
    expert ownership when a module contains only a subset of global names.
    """
    if not isinstance(weights, Mapping):
        raise TypeError("weights must map logical parameter names to tensors")
    return _parameters(module, weights, "")


def _tokens(tensor, tokens):
    import torch

    length = tensor.shape[1]
    if tokens is None:
        return tensor.clone()
    if isinstance(tokens, slice):
        start = 0 if tokens.start is None else tokens.start
        stop = length if tokens.stop is None else tokens.stop
        step = 1 if tokens.step is None else tokens.step
        if (any(type(i) is not int for i in (start, stop, step))
                or not 0 <= start <= stop <= length or step <= 0):
            raise ValueError("Token slice must be ordered and in bounds with a positive step")
        return tensor[:, tokens].clone()
    if not isinstance(tokens, tuple):
        raise TypeError("tokens must be a slice or tuple of token indices")
    if any(type(i) is not int or not 0 <= i < length for i in tokens) or len(set(tokens)) != len(tokens):
        raise ValueError("Token indices must be distinct integers in bounds")
    return tensor.index_select(1, torch.tensor(tokens, device=tensor.device, dtype=torch.long))


def project_reference(module: Any, outputs: Mapping[str, Any], *,
                      tokens: slice | tuple[int, ...] | None = None) -> dict[str, Any]:
    """Copy expected local observables from a full forward or forward/backward.

    Token positions select the output and optional input gradient along axis
    one. Parameter gradients already include all logical token contributions.
    Compare replicas after completing the candidate's required reductions.
    This projection performs no communication, dtype conversion or timing.
    """
    if not isinstance(outputs, Mapping) or "output" not in outputs:
        raise ValueError("Expected a reference mapping containing output")
    if any(not isinstance(key, str) or (key != "output" and not key.endswith("_gradient")) for key in outputs):
        raise ValueError("Expected output and named reference gradients")
    output = _tensor(outputs["output"], "output")
    if output.ndim != 3:
        raise ValueError("Reference output must have shape [batch, sequence, width]")
    local = {"output": _tokens(output, tokens)}
    if "input_gradient" in outputs:
        gradient = _tensor(outputs["input_gradient"], "input_gradient")
        if gradient.ndim != 3 or gradient.shape[:2] != output.shape[:2]:
            raise ValueError("Reference input and output must share batch and sequence dimensions")
        local["input_gradient"] = _tokens(gradient, tokens)
    if len(outputs) > 1:
        local.update(_parameters(module, outputs, "_gradient"))
    return local


__all__ = ("project_parameters", "project_reference")

"""Load canonical computation parameters into a new runtime WeightStore.

Model recipes own checkpoint envelopes, architecture, names and tied aliases.
This entry point consumes an exact unique-parameter mapping, never training
state or an arbitrary module state_dict containing buffers and duplicate aliases.
"""
from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any

from ..runtime.weights import WeightSpec, WeightStore
from .contracts import InferenceAdapter


def load_weights(adapter: InferenceAdapter, source: Mapping[str, Any] | str | PathLike[str],
                 *, device: Any = "cpu") -> WeightStore:
    """Validate all parameters, then allocate an independent version-zero store.

    ``source`` maps the adapter's unique model parameter names to dense CPU
    floating tensors, or names a file containing exactly that mapping. Files use
    Torch's weights-only CPU loader. ``parameter_names`` translates model names
    to runtime keys; model aliases remain the adapter's responsibility. Values
    are copied and converted to the adapter's explicit compute dtype by runtime.

    The caller owns the returned store. An engine borrowing it does not clear
    its weights on close. Buffers must already be configured on the model before
    adapting it; they are not WeightStore entries. Loading does not mutate the
    model, source tensors or an existing store, and provides no online update.
    """
    import torch

    adapter.check()
    if adapter.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Compute weights require float16, bfloat16 or float32")
    parameters, names = dict(adapter.parameters), dict(adapter.parameter_names)
    keys = tuple(adapter.parameter_keys)
    if (not parameters or set(names) != set(parameters)
            or any(type(name) is not str or not name or name.strip() != name
                   for name in (*parameters, *names.values()))
            or len(set(names.values())) != len(names)
            or len(keys) != len(names) or set(keys) != set(names.values())):
        raise ValueError("Adapter must map unique parameter names to distinct weight keys")
    if isinstance(source, (str, PathLike)):
        source = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(source, Mapping):
        raise TypeError("Weight source must be a canonical parameter mapping or a file containing one")
    values = dict(source)
    if any(type(name) is not str for name in values):
        raise TypeError("Weight names must be strings")
    if values.keys() != parameters.keys():
        missing, unexpected = sorted(parameters.keys() - values.keys()), sorted(values.keys() - parameters.keys())
        raise ValueError(f"Weight names differ from canonical parameters: missing={missing}, unexpected={unexpected}")
    for name, value in values.items():
        if (not isinstance(value, torch.Tensor) or value.is_nested or value.layout != torch.strided
                or value.device.type != "cpu" or not value.is_floating_point()
                or value.is_quantized or value.numel() == 0):
            raise ValueError(f"Weight {name!r} must be a nonempty dense CPU floating tensor")
        if tuple(value.shape) != tuple(parameters[name].shape):
            raise ValueError(f"Weight {name!r} shape differs from the model parameter")
    # No target allocation occurs until the entire input schema has passed.
    store = WeightStore(device=device)
    try:
        dtype = str(adapter.dtype).removeprefix("torch.")
        for name, value in values.items():
            store.register(WeightSpec(names[name], dtype=dtype), value.detach())
        return store
    except BaseException:
        # Registration is synchronous and has no execution readers or leases.
        store.entries.clear()
        raise


__all__ = ("load_weights",)

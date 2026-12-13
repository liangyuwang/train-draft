"""Load canonical computation parameters into a new runtime WeightStore.

Model recipes own checkpoint envelopes, architecture, names and tied aliases.
This entry point consumes an exact unique-parameter mapping, never training
state or an arbitrary module state_dict containing buffers and duplicate aliases.
"""
from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Any

from ..core.weights import WEIGHT_STORAGE_DTYPES
from ..resharding.layout import Layout
from ..runtime.weights import WeightSpec, WeightStore
from .contracts import InferenceAdapter
from .weight_source import WeightReader, WeightSource, _check_conversion, _cpu_tensor, planned_values


def load_weights(adapter: InferenceAdapter, source: WeightReader | Mapping[str, Any] | str | PathLike[str],
                 *, device: Any = "cpu", target_layout: Layout | None = None,
                 target_participant: int | None = None) -> WeightStore:
    """Validate all parameters, then allocate an independent version-zero store.

    ``source`` maps the adapter's unique model parameter names to dense CPU
    tensors, or names a file containing exactly that mapping. Files use
    Torch's weights-only CPU loader. ``parameter_names`` translates model names
    to runtime keys; model aliases remain the adapter's responsibility. Values
    are copied to each parameter's declared dtype. Ordinary floating weights may
    be converted; slots with raw FP8/integer storage must already match exactly.

    Supply a WeightReader to redistribute an explicitly described source into this
    adapter's local partitions. A target_layout can select custom logical IDs and
    rectangles; its local slot keys must be canonical model parameter names.
    With an explicit target, a plain mapping or Torch file denotes complete global
    tensors. target_participant defaults to the adapter's global rank, or zero.

    The caller owns the returned store. An engine borrowing it does not clear
    its weights on close. Buffers must already be configured on the model before
    adapting it; they are not WeightStore entries. Loading does not mutate the
    model, source tensors or an existing store, and provides no online update.
    """
    import torch

    adapter.check()
    parameters, names = dict(adapter.parameters), dict(adapter.parameter_names)
    dtypes = dict(adapter.parameter_dtypes)
    keys = tuple(adapter.parameter_keys)
    if (not parameters or set(names) != set(parameters) or set(dtypes) != set(parameters)
            or any(type(name) is not str or not name or name.strip() != name
                   for name in (*parameters, *names.values()))
            or len(set(names.values())) != len(names)
            or len(keys) != len(names) or set(keys) != set(names.values())):
        raise ValueError("Adapter must map unique parameter names to distinct weight keys")
    if any(not isinstance(value, torch.dtype) or str(value).removeprefix("torch.") not in WEIGHT_STORAGE_DTYPES
           for value in dtypes.values()):
        raise ValueError("Unsupported parameter storage dtype")
    reader = source if isinstance(source, WeightReader) else None
    if reader is None and target_layout is not None:
        reader = WeightSource.from_full(source)
    if reader is not None:
        items = planned_values(adapter, reader, target_layout, target_participant)
    else:
        if target_participant is not None:
            raise ValueError("target_participant requires a WeightSource or an explicit target_layout")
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
            _cpu_tensor(value)
            _check_conversion(str(value.dtype).removeprefix("torch."), str(dtypes[name]).removeprefix("torch."))
            if tuple(value.shape) != tuple(parameters[name].shape):
                raise ValueError(f"Weight {name!r} shape differs from the model parameter")
        items = values.items()
    # No target allocation occurs until the entire input schema has passed.
    store = WeightStore(device=device)
    try:
        for name, value in items:
            store.register(WeightSpec(names[name], dtype=str(dtypes[name]).removeprefix("torch.")), value.detach())
            del value  # Drop any assembled local tensor before requesting the next one.
        return store
    except BaseException:
        # Registration is synchronous and has no execution readers or leases.
        store.entries.clear()
        raise


__all__ = ("load_weights",)

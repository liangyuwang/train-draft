"""Pure byte/element admission model for reusable training transfer slots."""
from __future__ import annotations

from typing import Mapping, Sequence

from ..core.layout import BucketLayout


def buffer_slot_layouts(
    parameters: Mapping[str, tuple[int, str, str, tuple[str, ...]]],
    buckets: Sequence[BucketLayout], rank: int, prefetch_depth: int, optimizer_window: int,
    invocation_keys: Sequence[Sequence[str]] = (), *, retained_keys: Sequence[str] = (),
) -> tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]:
    """Parameter values are (numel, compute dtype, residency, owner state names).

    Maxima are per dtype because every slot reserves all its typed subregions.
    Mixed-state buckets reserve union(state names) * bucket.numel elements.
    These are transfer buffers, excluding persistent tensors and kernel workspace.
    Publication slots conservatively cover both directions on every rank even
    when an owner or singleton path skips one or both transfers.
    Streamed keys needed by retained autograd graphs share one step-long cache,
    independently of the transient prefetch window and microbatch count.
    """
    for count in (prefetch_depth, optimizer_window):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Slot windows must be positive integers")
    if isinstance(retained_keys, (str, bytes)):
        raise ValueError("Retained weight keys must identify local parameters")
    retained_keys = tuple(retained_keys)
    if any(key not in parameters for key in retained_keys):
        raise ValueError("Retained weight keys must identify local parameters")
    retained = {key for key in retained_keys if parameters[key][2] == "streamed"}
    retained_sizes: dict[str, int] = {}
    for key in retained:
        numel, dtype, _, _ = parameters[key]
        retained_sizes[dtype] = retained_sizes.get(dtype, 0) + numel
    calls = tuple(tuple(dict.fromkeys(keys)) for keys in invocation_keys) or (tuple(parameters),)
    weights: dict[str, int] = {}
    for keys in calls:
        sizes: dict[str, int] = {}
        for key in keys:
            numel, dtype, residency, _ = parameters[key]
            if residency == "streamed" and key not in retained:
                sizes[dtype] = sizes.get(dtype, 0) + numel
        for dtype, numel in sizes.items():
            weights[dtype] = max(weights.get(dtype, 0), numel)
    opt_in = opt_out = 0
    publications: dict[str, int] = {}
    for bucket in buckets:
        publications[bucket.dtype] = max(publications.get(bucket.dtype, 0), bucket.numel)
        if bucket.owner_rank == rank:
            names = set().union(*(parameters[key][3] for key in bucket.keys))
            opt_in = max(opt_in, bucket.numel * len(names))
            opt_out = max(opt_out, bucket.numel * (len(names) + 1))
    host = {
        "weights": (weights, prefetch_depth),
        "optimizer_in": ({"float32": opt_in}, optimizer_window),
        "optimizer_out": ({"float32": opt_out}, optimizer_window),
        "publication_in": (publications, optimizer_window),
        "publication_out": (publications, optimizer_window),
    }
    if retained_sizes:
        host["retained_weights"] = (retained_sizes, 1)
    device = {name: value for name, value in host.items() if name != "publication_out"}
    device["publication"] = device.pop("publication_in")
    return host, device


def buffer_slot_bytes(layouts: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
    widths = {"float32": 4, "bfloat16": 2, "float16": 2}
    return sum(count * sum(widths[dtype] * numel for dtype, numel in capacities.items())
               for capacities, count in layouts.values())

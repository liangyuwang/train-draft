"""Pure byte/element admission model for reusable training transfer slots."""
from __future__ import annotations

from typing import Mapping, Sequence

from ..core.layout import BucketLayout


# Optimizer scratch is scoped to completed transfer leases, not the lifetime
# of the engine. Authoritative device-resident master/state is separate.
TEMPORARY_DEVICE_SLOT_GROUPS = frozenset({
    "optimizer_in", "optimizer_out", "component_in", "component_out",
    "cpu_muon_in", "cpu_muon_out",
})


def buffer_slot_layouts(
    parameters: Mapping[str, tuple[int, str, str, tuple[str, ...]]],
    buckets: Sequence[BucketLayout], rank: int, prefetch_depth: int, optimizer_window: int,
    invocation_keys: Sequence[Sequence[str]] = (), *, retained_keys: Sequence[str] = (),
    gradient_residencies: Mapping[str, str] | None = None, grad_transfer_window: int = 2,
) -> tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]:
    """Parameter values are (numel, compute dtype, residency, owner state names).

    Maxima are per dtype because every slot reserves all its typed subregions.
    Mixed-state buckets reserve union(state names) * bucket.numel elements.
    These are transfer buffers, excluding persistent tensors and kernel workspace.
    GPU reductions retain the existing publication slots. CPU reductions only
    stage publication H2D for resident weights; streamed CPU backing needs no
    GPU publication round trip.
    Streamed keys needed by retained autograd graphs share one step-long cache,
    independently of the transient prefetch window and microbatch count.
    Gradient receives reserve each produced compute dtype plus FP32, without a
    GPU casting/packing buffer. An adapter may produce FP32 weight gradients
    even when its compute weights are low precision.
    """
    for count in (prefetch_depth, optimizer_window, grad_transfer_window):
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
    planned_gradients = {key: bucket.gradient_residency for bucket in buckets for key in bucket.keys}
    gradient_residencies = dict(planned_gradients if gradient_residencies is None else gradient_residencies)
    if set(gradient_residencies) - parameters.keys() or any(
        value not in {"device", "cpu"} for value in gradient_residencies.values()
    ):
        raise ValueError("Gradient residencies must map local keys to device or cpu")
    if any(gradient_residencies.get(key, "device") != value for key, value in planned_gradients.items()):
        raise ValueError("Gradient transfer placement differs from its bucket layout")
    gradient_receives: dict[str, int] = {}
    weights: dict[str, int] = {}
    for keys in calls:
        sizes: dict[str, int] = {}
        gradient_sizes: dict[str, int] = {}
        for key in keys:
            numel, dtype, residency, _ = parameters[key]
            if residency == "streamed" and key not in retained:
                sizes[dtype] = sizes.get(dtype, 0) + numel
            if gradient_residencies.get(key, "device") == "cpu":
                for produced_dtype in {dtype, "float32"}:
                    gradient_sizes[produced_dtype] = gradient_sizes.get(produced_dtype, 0) + numel
        for dtype, numel in sizes.items():
            weights[dtype] = max(weights.get(dtype, 0), numel)
        for dtype, numel in gradient_sizes.items():
            gradient_receives[dtype] = max(gradient_receives.get(dtype, 0), numel)
    opt_in = opt_out = cpu_muon = 0
    component_in: dict[str, int] = {}
    component_host_out: dict[str, int] = {}
    component_device_out: dict[str, int] = {}
    publications_in: dict[str, int] = {}
    publications_out: dict[str, int] = {}
    for bucket in buckets:
        cpu_gradient = bucket.gradient_residency == "cpu"
        if not cpu_gradient or bucket.residency == "resident":
            publications_in[bucket.dtype] = max(publications_in.get(bucket.dtype, 0), bucket.numel)
        if not cpu_gradient:
            publications_out[bucket.dtype] = max(publications_out.get(bucket.dtype, 0), bucket.numel)
        if bucket.owner_rank == rank:
            names = set().union(*(parameters[key][3] for key in bucket.keys))
            if bucket.master_weight_residency == "device" or bucket.optimizer_state_residency == "device":
                states = sum(parameters[key][0] * len(parameters[key][3]) for key in bucket.keys)
                cpu_states = states if bucket.optimizer_state_residency == "cpu" else 0
                incoming = cpu_states + (bucket.numel if cpu_gradient else 0)
                component_in["float32"] = max(component_in.get("float32", 0), incoming)
                host_out = {"float32": cpu_states + (bucket.numel if bucket.master_weight_residency == "cpu" else 0)}
                device_out = {"float32": states + bucket.numel}
                if bucket.master_weight_residency == "device":
                    host_out[bucket.dtype] = host_out.get(bucket.dtype, 0) + bucket.numel
                    device_out[bucket.dtype] = device_out.get(bucket.dtype, 0) + bucket.numel
                for dtype, numel in host_out.items():
                    component_host_out[dtype] = max(component_host_out.get(dtype, 0), numel)
                for dtype, numel in device_out.items():
                    component_device_out[dtype] = max(component_device_out.get(dtype, 0), numel)
                continue
            if cpu_gradient:
                if "momentum" in names:
                    cpu_muon = max(cpu_muon, bucket.numel)
            else:
                opt_in = max(opt_in, bucket.numel * len(names))
                opt_out = max(opt_out, bucket.numel * (len(names) + 1))
    host = {
        "weights": (weights, prefetch_depth),
        "optimizer_in": ({"float32": opt_in}, optimizer_window),
        "optimizer_out": ({"float32": opt_out}, optimizer_window),
        "publication_in": (publications_in, optimizer_window),
        "publication_out": (publications_out, optimizer_window),
    }
    if retained_sizes:
        host["retained_weights"] = (retained_sizes, 1)
    device = {name: value for name, value in host.items() if name != "publication_out"}
    device.pop("publication_in")
    device["publication"] = (publications_out, optimizer_window)
    if component_device_out:
        host["component_in"] = (component_in, optimizer_window)
        device["component_in"] = (component_in, optimizer_window)
        host["component_out"] = (component_host_out, optimizer_window)
        device["component_out"] = (component_device_out, optimizer_window)
    if cpu_muon:
        host["cpu_muon_in"] = ({"float32": cpu_muon, "bfloat16": cpu_muon}, optimizer_window)
        host["cpu_muon_out"] = ({"float32": cpu_muon}, optimizer_window)
        device["cpu_muon_in"] = host["cpu_muon_in"]
        device["cpu_muon_out"] = host["cpu_muon_out"]
    if gradient_receives:
        host["gradients"] = (gradient_receives, grad_transfer_window)
    return host, device


def buffer_slot_bytes(layouts: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
    widths = {"float32": 4, "bfloat16": 2, "float16": 2}
    return sum(count * sum(widths[dtype] * numel for dtype, numel in capacities.items())
               for capacities, count in layouts.values())

"""Pure byte/element admission model for reusable training transfer slots."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ...core.parameter_layout import ParameterPack, parameter_transfer_blocks
from .layout import DEFAULT_OPTIMIZER_GROUP_BYTES, BucketLayout
from .records import logical_shape
from .sliced import SlicedPlan
from .optimizer_buckets import (
    GROUPED_TRANSFORM, GROUPED_TRANSFORM_INPUT, CpuOptimizerBucket, cpu_adamw_split, plan_cpu_optimizer_work,
)
from ..optimizers.config import OptimizerConfig
from ..optimizers.contracts import OptimizerPlan
from ..optimizers.distributed import DistributedOptimizerPlan
from ..optimizers.registry import get_optimizer


# Optimizer scratch is scoped to completed transfer leases, not the lifetime
# of the engine. Authoritative device-resident master/state is separate.
TEMPORARY_DEVICE_SLOT_GROUPS = frozenset({
    "optimizer_in", "optimizer_out", "component_in", "component_out",
    "optimizer_transform_in", "optimizer_transform_out",
    GROUPED_TRANSFORM_INPUT, f"{GROUPED_TRANSFORM}_out",
    "optimizer_task_compute", "sliced_optimizer_units", "sharded_weights", "sharded_gradients",
    "sharded_retained_weights",
})


def _transfer_sizes(
    parameters: Mapping[str, tuple[int, str]], layouts: Sequence[ParameterPack],
) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for _, numel, dtype in parameter_transfer_blocks(parameters, layouts):
        sizes[dtype] = sizes.get(dtype, 0) + numel
    return sizes


SlotLayouts = tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]


@dataclass(frozen=True)
class BufferSlotPlan:
    layouts: SlotLayouts
    optimizer_work: tuple[CpuOptimizerBucket, ...]


def buffer_plan_metadata(
    entries: Mapping[str, Any], optimizer_plan: DistributedOptimizerPlan | None, *, compiled_optimizer: bool,
) -> dict[str, Any]:
    """Project local entries and TP ownership into the slot planner's metadata."""
    managed = () if optimizer_plan is None else optimizer_plan.tasks_by_key.keys()
    parameters, gradient_residencies, optimizer_plans = {}, {}, {}
    optimizer_configs = None if compiled_optimizer else {}
    for key, entry in entries.items():
        spec = entry.spec
        shape = logical_shape(entry)
        parameters[key] = (math.prod(shape), spec.dtype, spec.residency.value, tuple(entry.optimizer_state))
        gradient_residencies[key] = spec.gradient_residency
        if key not in managed:
            optimizer_plans[key] = get_optimizer(spec.optimizer).plan(shape, spec.optimizer)
        if optimizer_configs is not None:
            optimizer_configs[key] = spec.optimizer
    return {
        "parameters": parameters,
        "gradient_residencies": gradient_residencies,
        "optimizer_plans": optimizer_plans,
        "optimizer_configs": optimizer_configs,
        "optimizer_task_keys": managed,
        "optimizer_task_plan": optimizer_plan,
    }


def plan_buffer_slots(
    parameters: Mapping[str, tuple[int, str, str, tuple[str, ...]]],
    buckets: Sequence[BucketLayout], rank: int, prefetch_depth: int, optimizer_window: int,
    invocation_keys: Sequence[Sequence[str]], *, max_pinned_bytes: int,
    optimizer_configs: Mapping[str, OptimizerConfig] | None,
    optimizer_group_bytes: int = DEFAULT_OPTIMIZER_GROUP_BYTES,
    installed_work: tuple[CpuOptimizerBucket, ...] | None = None, **options: Any,
) -> BufferSlotPlan:
    """Choose matching work and scratch layouts inside the hard pinned budget."""
    def estimate(work: tuple[CpuOptimizerBucket, ...]) -> BufferSlotPlan:
        layouts = buffer_slot_layouts(parameters, buckets, rank, prefetch_depth, optimizer_window,
            invocation_keys, optimizer_configs=optimizer_configs, cpu_optimizer_work=work,
            optimizer_group_bytes=optimizer_group_bytes, **options)
        return BufferSlotPlan(layouts, work)

    if options.get("sliced_plan") is not None:
        return estimate(())
    if installed_work is not None:
        return estimate(installed_work)
    if optimizer_configs is None:
        return estimate(())

    def make_work(transform_limit: int) -> tuple[CpuOptimizerBucket, ...]:
        return plan_cpu_optimizer_work(buckets, rank, optimizer_configs.get,
            target_bytes=optimizer_group_bytes, muon_target_bytes=transform_limit)

    plan = estimate(make_work(optimizer_group_bytes))
    host = plan.layouts[0]
    total = buffer_slot_bytes(host)
    if total <= max_pinned_bytes or not any(work.route == "transform" for work in plan.optimizer_work):
        return plan

    # Only grouped transform scratch grows with the eager work bucket. Leave
    # forward/backward storage, publication, TP and extension windows intact.
    group = GROUPED_TRANSFORM if GROUPED_TRANSFORM_INPUT in host else "optimizer_transform"
    scratch = {name: host[name] for name in (f"{group}_in", f"{group}_out")}
    available = max_pinned_bytes - (total - buffer_slot_bytes(scratch))
    # Each slot reserves per-dtype maxima across all work buckets. A whole
    # matrix may exceed the target, so measure the exact resulting layout.
    dtype_count = sum(len(capacities) for capacities, _ in scratch.values())
    limit = max(1, min(optimizer_group_bytes, available // (optimizer_window * dtype_count)))
    for target in dict.fromkeys((limit, 1)):
        smaller = estimate(make_work(target))
        if buffer_slot_bytes(smaller.layouts[0]) <= max_pinned_bytes:
            return smaller
    # An extension may need these same buffers. The original per-source
    # pipeline serializes their use within one shared optimizer window.
    return estimate(())


def buffer_slot_layouts(
    parameters: Mapping[str, tuple[int, str, str, tuple[str, ...]]],
    buckets: Sequence[BucketLayout], rank: int, prefetch_depth: int, optimizer_window: int,
    invocation_keys: Sequence[Sequence[str]] = (), *, retained_keys: Sequence[str] = (),
    gradient_residencies: Mapping[str, str] | None = None, grad_transfer_window: int = 2,
    optimizer_plans: Mapping[str, OptimizerPlan] | None = None,
    optimizer_configs: Mapping[str, OptimizerConfig] | None = None,
    optimizer_group_bytes: int = DEFAULT_OPTIMIZER_GROUP_BYTES,
    cpu_optimizer_work: tuple[CpuOptimizerBucket, ...] | None = None,
    parameter_layouts: Sequence[ParameterPack] = (),
    optimizer_task_keys: Sequence[str] = (),
    optimizer_task_plan: Any = None,
    sliced_plan: SlicedPlan | None = None,
    retained_invocations: frozenset[int] = frozenset(),
) -> tuple[dict[str, tuple[dict[str, int], int]], dict[str, tuple[dict[str, int], int]]]:
    """Parameter values are (numel, compute dtype, residency, owner state names).

    Maxima are per dtype because every slot reserves all its typed subregions.
    Mixed-state buckets reserve union(state names) * bucket.numel elements.
    These are transfer buffers, excluding persistent tensors and kernel workspace.
    Direct resident device publication reserves no weight mirror/transfer slots.
    Host-based GPU reduction paths retain publication slots. CPU reductions only
    stage publication H2D for resident weights; streamed CPU backing needs no
    GPU publication round trip.
    Streamed keys needed by retained autograd graphs share one step-long cache,
    independently of the transient prefetch window and microbatch count.
    Gradient receives reserve each produced compute dtype plus FP32, without a
    GPU casting/packing buffer. An adapter may produce FP32 weight gradients
    even when its compute weights are low precision.
    Transfer capacities include physical-pack alignment padding in the exact
    invocation/retained-key order used by the runtime's typed slot allocator.
    CPU-gradient owners with CPU master/state require explicit optimizer plans.
    A declared state-free transform tail reserves only its actual input/output
    payloads; state field names never select a computation or device transfer.
    Distributed optimizer task CPU leases are budgeted separately. Their known
    device payload uses a conservative window reserve, excluding math workspace;
    CPU-gradient device-master mirrors remain live through publication.
    """
    for count in (prefetch_depth, optimizer_window, grad_transfer_window):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Slot windows must be positive integers")
    if isinstance(retained_keys, (str, bytes)):
        raise ValueError("Retained weight keys must identify local parameters")
    retained_keys = tuple(retained_keys)
    if any(key not in parameters for key in retained_keys):
        raise ValueError("Retained weight keys must identify local parameters")
    retained = tuple(key for key in dict.fromkeys(retained_keys) if parameters[key][2] == "streamed")
    retained_sizes = _transfer_sizes({key: parameters[key][:2] for key in retained}, parameter_layouts)
    retained_set = set(retained)
    calls = tuple(tuple(dict.fromkeys(keys)) for keys in invocation_keys) or (tuple(parameters),)
    planned_gradients = {key: bucket.gradient_residency for bucket in buckets for key in bucket.keys}
    gradient_residencies = dict(planned_gradients if gradient_residencies is None else gradient_residencies)
    if set(gradient_residencies) - parameters.keys() or any(
        value not in {"device", "cpu"} for value in gradient_residencies.values()
    ):
        raise ValueError("Gradient residencies must map local keys to device or cpu")
    if any(gradient_residencies.get(key, "device") != value for key, value in planned_gradients.items()):
        raise ValueError("Gradient transfer placement differs from its bucket layout")
    if optimizer_plans is not None and not isinstance(optimizer_plans, Mapping):
        raise TypeError("optimizer_plans must map parameter keys to OptimizerPlan values")
    optimizer_plans = {} if optimizer_plans is None else optimizer_plans
    managed = frozenset(optimizer_task_keys)
    if any(parameters[key][3] for key in managed if key in parameters):
        raise ValueError("Optimizer task parameters cannot retain local optimizer state")
    if set(optimizer_plans) - parameters.keys():
        raise ValueError("Optimizer plans reference unknown local parameters")
    if any(not isinstance(plan, OptimizerPlan) for plan in optimizer_plans.values()):
        raise TypeError("optimizer_plans must contain OptimizerPlan values")
    gradient_receives: dict[str, int] = {}
    weights: dict[str, int] = {}
    for keys in calls:
        weight_templates: dict[str, tuple[int, str]] = {}
        gradient_templates: dict[str, tuple[int, str]] = {}
        cpu_keys = set()
        for key in keys:
            numel, dtype, residency, _ = parameters[key]
            if residency == "streamed" and key not in retained_set:
                weight_templates[key] = numel, dtype
            if gradient_residencies.get(key, "device") == "cpu":
                cpu_keys.add(key)
                for produced_dtype in {dtype, "float32"}:
                    gradient_templates[f"{key}:{produced_dtype}"] = numel, produced_dtype
        gradient_layouts = []
        for layout in parameter_layouts:
            if set(layout.keys).issubset(cpu_keys):
                for dtype in {parameters[layout.keys[0]][1], "float32"}:
                    gradient_layouts.append(layout.bind(
                        {key: f"{key}:{dtype}" for key in layout.keys}, name=f"{layout.name}:{dtype}"))
        sizes = _transfer_sizes(weight_templates, parameter_layouts)
        gradient_sizes = _transfer_sizes(gradient_templates, gradient_layouts)
        for dtype, numel in sizes.items():
            weights[dtype] = max(weights.get(dtype, 0), numel)
        for dtype, numel in gradient_sizes.items():
            gradient_receives[dtype] = max(gradient_receives.get(dtype, 0), numel)
    opt_in = opt_out = 0
    owner_gradients: dict[str, int] = {}
    reduction_receives: dict[str, int] = {}
    transform_in: dict[str, int] = {}
    transform_out: dict[str, int] = {}
    work = cpu_optimizer_work if sliced_plan is None else ()
    if work is None:
        work = (plan_cpu_optimizer_work(buckets, rank, optimizer_configs.get, target_bytes=optimizer_group_bytes)
                if optimizer_configs is not None else ())
    work_sources = {source for group in work for source in group.source_buckets}
    component_in: dict[str, int] = {}
    component_host_out: dict[str, int] = {}
    component_device_out: dict[str, int] = {}
    publications_in: dict[str, int] = {}
    publications_out: dict[str, int] = {}
    # Sliced updates publish via AG into resident views even with CPU masters.
    # Their rank-local slots are sized from valid segments below.
    for bucket in buckets if sliced_plan is None else ():
        cpu_gradient = bucket.gradient_residency == "cpu"
        if bucket.host_gradient_reduction:
            dtype = bucket.grad_storage_dtype
            reduction_receives[dtype] = max(reduction_receives.get(dtype, 0), bucket.numel)
        if not bucket.device_publication and (not cpu_gradient or bucket.residency == "resident"):
            publications_in[bucket.dtype] = max(publications_in.get(bucket.dtype, 0), bucket.numel)
        if not cpu_gradient and not bucket.device_publication:
            publications_out[bucket.dtype] = max(publications_out.get(bucket.dtype, 0), bucket.numel)
        if bucket.owner_for(rank) == rank:
            if any(key in managed for key in bucket.keys):
                if not all(key in managed for key in bucket.keys):
                    raise ValueError("Optimizer task parameters require independent buckets")
                continue
            for key in bucket.keys:
                plan = optimizer_plans.get(key)
                if plan is not None and any(
                        state.shape != plan.parameter_shape or state.dtype != "float32" for state in plan.states):
                    raise ValueError("Local optimizer transfer storage requires same-shape FP32 state")
            if bucket.master_weight_residency == "device" or bucket.optimizer_state_residency == "device":
                states = sum(parameters[key][0] * len(parameters[key][3]) for key in bucket.keys)
                cpu_states = states if bucket.optimizer_state_residency == "cpu" else 0
                incoming = cpu_states + (bucket.numel if cpu_gradient else 0)
                component_in["float32"] = max(component_in.get("float32", 0), incoming)
                host_out = {"float32": cpu_states + (bucket.numel if bucket.master_weight_residency == "cpu" else 0)}
                device_out = {"float32": states + bucket.numel}
                if bucket.master_weight_residency == "device" and not bucket.device_publication:
                    host_out[bucket.dtype] = host_out.get(bucket.dtype, 0) + bucket.numel
                    device_out[bucket.dtype] = device_out.get(bucket.dtype, 0) + bucket.numel
                for dtype, numel in host_out.items():
                    component_host_out[dtype] = max(component_host_out.get(dtype, 0), numel)
                for dtype, numel in device_out.items():
                    component_device_out[dtype] = max(component_device_out.get(dtype, 0), numel)
                continue
            if cpu_gradient or bucket.host_gradient_reduction:
                incoming, outgoing = {}, {}
                shapes = {region.key: region.shape for region in bucket.regions}
                for key in bucket.keys:
                    if key not in optimizer_plans:
                        raise ValueError(f"CPU optimizer transfer planning requires an explicit plan for {key}")
                    plan = optimizer_plans[key]
                    if set(plan.state_names) != set(parameters[key][3]):
                        raise ValueError(f"Optimizer plan state schema differs from local metadata: {key}")
                    if plan.parameter_shape != shapes[key]:
                        raise ValueError(f"Optimizer plan parameter shape differs from its bucket region: {key}")
                    if plan.has_cpu_transform and bucket.id not in work_sources:
                        numel = parameters[key][0]
                        source, destination = plan.transform_input_dtype, plan.transform_output_dtype
                        incoming[source] = incoming.get(source, 0) + numel
                        outgoing[destination] = outgoing.get(destination, 0) + numel
                for dtype, numel in incoming.items():
                    transform_in[dtype] = max(transform_in.get(dtype, 0), numel)
                for dtype, numel in outgoing.items():
                    transform_out[dtype] = max(transform_out.get(dtype, 0), numel)
            else:
                fused, other = (cpu_adamw_split(bucket, optimizer_configs.get)
                                if optimizer_configs is not None else (None, bucket))
                if fused is not None:
                    dtype = bucket.grad_storage_dtype
                    owner_gradients[dtype] = max(owner_gradients.get(dtype, 0), fused.numel)
                if other is not None:
                    names = set().union(*(parameters[key][3] for key in other.keys))
                    opt_in = max(opt_in, other.numel * len(names))
                    opt_out = max(opt_out, other.numel * (len(names) + 1))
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
    if reduction_receives:
        host["gradient_reduction"] = (reduction_receives, grad_transfer_window)
    if owner_gradients:
        host["optimizer_gradient"] = (owner_gradients, optimizer_window)
    if component_device_out:
        host["component_in"] = (component_in, optimizer_window)
        device["component_in"] = (component_in, optimizer_window)
        host["component_out"] = (component_host_out, optimizer_window)
        device["component_out"] = (component_device_out, optimizer_window)
    transform_groups = {"optimizer_transform": (transform_in, transform_out)} if transform_in else {}
    grouped_in, grouped_out = {}, {}
    for group in work:
        if group.route != "transform":
            continue
        incoming, outgoing = {}, {}
        for key in group.keys:
            plan = optimizer_plans[key]
            if plan.has_cpu_transform:
                numel = parameters[key][0]
                src, dst = plan.transform_input_dtype, plan.transform_output_dtype
                incoming[src] = incoming.get(src, 0) + numel
                outgoing[dst] = outgoing.get(dst, 0) + numel
        for dtype, numel in incoming.items():
            grouped_in[dtype] = max(grouped_in.get(dtype, 0), numel)
        for dtype, numel in outgoing.items():
            grouped_out[dtype] = max(grouped_out.get(dtype, 0), numel)
    if grouped_in:
        name = GROUPED_TRANSFORM if transform_groups else "optimizer_transform"
        transform_groups[name] = grouped_in, grouped_out
    for name, (incoming, outgoing) in transform_groups.items():
        for direction, sizes in (("in", incoming), ("out", outgoing)):
            group_name = f"{name}_{direction}"
            host[group_name] = device[group_name] = (sizes, optimizer_window)
    if gradient_receives:
        host["gradients"] = (gradient_receives, grad_transfer_window)
    if sliced_plan is not None and sliced_plan.weight_partition == "sharded":
        # A retained invocation owns its forward lease through backward.
        # Count repeated keys once per lease, including their wire padding.
        sizes = tuple(sum(item.padded_numel for item in map(sliced_plan.for_key, keys))
                      for keys in calls)
        retained = sum(sizes[i] for i in retained_invocations)
        transient = max((n for i, n in enumerate(sizes) if i not in retained_invocations), default=0)
        if retained:
            device["sharded_retained_weights"] = ({"float32": retained}, 1)
        if transient:
            device["sharded_weights"] = ({"float32": transient}, 1)
        if any(sizes):
            device["sharded_gradients"] = ({"float32": max(sizes)}, 1)
    valid = sliced_plan.valid_numel(rank) if sliced_plan is not None else 0
    if valid:
        # One update across local chunks. Copies in opposite directions
        # reuse a pinned slot after the previous transfer has completed.
        cpu_master, cpu_moments = sliced_plan.cpu_master(rank), sliced_plan.cpu_moments(rank)
        # AdamW direction + two moments, or Muon momentum + input + direction.
        compute = 3 * valid
        if cpu_master:
            host["sliced_update"] = ({"float32": valid}, 1)
            # CPU AdamW needs only the publication master on device. With
            # device moments, candidates retire before loading that master.
            if cpu_moments:
                compute = valid
        elif cpu_moments:
            host["sliced_update"] = ({"float32": 2 * valid}, 1)
            compute += 2 * valid  # loaded moments alongside the candidates
        device["optimizer_task_compute"] = ({"float32": compute}, 1)
    if sliced_plan is not None and sliced_plan.optimizer_tasks is not None:
        units = sliced_plan.optimizer_tasks
        peak = units.transient_bytes_by_rank[rank]
        if peak:
            # The two transport buffers reverse roles for the return trip.
            # Complete inputs and directions stay live through group compute.
            slots = {i % optimizer_window for i, group in enumerate(units.microgroups)
                     if group.transient_bytes_by_rank.get(rank)}
            device["sliced_optimizer_units"] = ({"float32": peak // 4}, len(slots))
    if optimizer_task_plan is not None:
        by_key = {key: bucket for bucket in buckets for key in bucket.keys}
        state_elements = state_slots = direction_elements = compute_elements = 0
        mirror_sizes: dict[str, int] = {}
        persistent_mirrors: set[str] = set()
        transient_mirror_slots = 0
        for group in optimizer_task_plan.microgroups:
            if rank not in group.group.ranks:
                continue
            hosted = tuple(task for task in group.tasks if task.host_rank == rank)
            cpu_states = tuple(task for task in hosted if task.state_residency == "cpu" and task.math_plan.states)
            state_slots = max(state_slots, len(cpu_states))
            for task in cpu_states:
                state_elements = max(state_elements, sum(math.prod(state.shape) for state in task.math_plan.states))
            owned = {shard.key for task in group.tasks for shard in task.shards if shard.owner_rank == rank}
            direction_elements = max(direction_elements, sum(parameters[key][0] for key in owned
                if by_key[key].master_weight_residency == "cpu"))
            short_mirrors = 0
            for key in owned:
                bucket = by_key[key]
                if bucket.master_weight_residency != "device" or bucket.device_publication:
                    continue
                mirror_sizes[bucket.dtype] = max(mirror_sizes.get(bucket.dtype, 0), parameters[key][0])
                if bucket.gradient_residency == "cpu":
                    persistent_mirrors.add(key)
                else:
                    short_mirrors += 1
            transient_mirror_slots = max(transient_mirror_slots, short_mirrors)
            transfer_elements = 0
            if not group.is_local:
                transfer = group.rank_transfers[rank]
                transfer_elements = 2 * (transfer.send_numel + transfer.receive_numel)
            # Conservative known device payload: exchanges when needed, complete
            # gradient/direction, candidate state and CPU-state H2D inputs.
            # Unit batches may need a canonical direction copy while their
            # batched direction is still live, including for local tasks.
            # The graph scopes these ordinary allocations to its window;
            # this temporary slot reserves budget, not persistent storage.
            state_count = sum(math.prod(state.shape) for task in hosted for state in task.math_plan.states)
            cpu_state_count = sum(math.prod(state.shape) for task in cpu_states for state in task.math_plan.states)
            layout_copy_count = sum(task.layout_conversion_bytes // 4 for task in hosted)
            compute_elements = max(compute_elements,
                transfer_elements
                + 2 * sum(task.numel for task in hosted) + state_count + cpu_state_count + layout_copy_count)
        if state_elements:
            host["optimizer_task_states"] = ({"float32": state_elements}, optimizer_window * state_slots)
        if direction_elements:
            host["optimizer_task_directions"] = ({"float32": direction_elements}, optimizer_window)
        if mirror_sizes:
            # Shared CPU-gradient backing is published only after all task
            # groups retire; those mirrors live until publication, not merely
            # until their microgroup's window slot can be reused.
            host["optimizer_task_masters"] = (mirror_sizes,
                len(persistent_mirrors) + optimizer_window * transient_mirror_slots)
        if compute_elements:
            device["optimizer_task_compute"] = ({"float32": compute_elements}, optimizer_window)
    return host, device


def buffer_slot_bytes(layouts: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
    widths = {"float32": 4, "bfloat16": 2, "float16": 2}
    return sum(count * sum(widths[dtype] * numel for dtype, numel in capacities.items())
               for capacities, count in layouts.values())


def sharded_weight_bytes(device: Mapping[str, tuple[Mapping[str, int], int]]) -> int:
    """Full views in the transient slot and all retained leases, including wire padding."""
    return buffer_slot_bytes({key: device[key] for key in ("sharded_weights", "sharded_retained_weights")
                              if key in device})

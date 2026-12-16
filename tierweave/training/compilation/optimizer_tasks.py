"""Lower optimizer units to bounded local math or fused redistribution.

Navigation: collective_schedule/collective_call define the common rank protocol;
lower_optimizer_tasks emits its pack, exchange, compute, commit and release DAG.
The optimizer callback remains local math. No process groups or nested executor
are created here, and all transport offsets come from the immutable task plan.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

from ...core.communication import CommunicationCall
from ...core.graph import Lane, TaskContext
from ...core.task_values import TaskValue
from ...runtime.backends.device import get_device_capabilities
from ..optimizers.distributed import DistributedOptimizerPlan, OptimizerMicroGroup

if TYPE_CHECKING:
    from ..state.sliced_optimizer import SlicedOptimizerGroup, SlicedOptimizerPlan


def collective_schedule(
    plan: DistributedOptimizerPlan | SlicedOptimizerPlan | None, window: int,
) -> tuple[tuple[OptimizerMicroGroup | SlicedOptimizerGroup, str], ...]:
    """Prefetch at most ``window`` groups, with identical order on all ranks."""
    if type(window) is not int or window < 1:
        raise ValueError("Optimizer task window must be a positive integer")
    if plan is None:
        return ()
    groups = plan.microgroups
    # Keep global window positions: filtering local groups before windowing can
    # order a later gather before the retirement needed to release its slot.
    result = [(group, "gather") for group in groups[:window] if not group.is_local]
    for index, group in enumerate(groups):
        if not group.is_local:
            result.append((group, "scatter"))
        if index + window < len(groups) and not groups[index + window].is_local:
            result.append((groups[index + window], "gather"))
    return tuple(result)


def collective_token(group: OptimizerMicroGroup | SlicedOptimizerGroup, phase: str) -> str:
    return f"optimizer_task/{group.id}/{phase}"


def collective_call(
    group: OptimizerMicroGroup | SlicedOptimizerGroup, phase: str, rank: int, order: int,
) -> CommunicationCall:
    if group.is_local:
        raise ValueError("Local optimizer units have no transport collective")
    transfer = group.rank_transfers[rank]
    sends, receives = transfer.send_splits, transfer.receive_splits
    if phase == "scatter":
        sends, receives = receives, sends
    elif phase != "gather":
        raise ValueError("Optimizer transport phase must be gather or scatter")
    return CommunicationCall(order, group.group.name, "all_to_all", (sum(sends),), group.dtype,
                             input_splits=sends, output_splits=receives,
                             communication_queue=group.group.name)


@dataclass
class _Transfer:
    send: Any
    receive: Any


def _exchange(
    group: OptimizerMicroGroup | SlicedOptimizerGroup, phase: str, source: str, *, rank: int,
    communicator: Any, add: Callable[..., str], orders: Mapping[str, int], calls: list[CommunicationCall],
) -> str:
    """Use exactly the split vectors and queue that appear in the joint manifest."""
    token = collective_token(group, phase)
    call = collective_call(group, phase, rank, orders[token])
    calls.append(call)

    def exchange(ctx):
        value = ctx.get(source)
        communicator.all_to_all(ctx, value.receive, value.send, group=call.group,
                                input_splits=call.input_splits, output_splits=call.output_splits)
        return value.receive

    return add(token, Lane.COMM, exchange, (source,),
               order=call.order, communication_queue=call.communication_queue)


def _owner_view(value, piece):
    """A column head may have gaps between rows in the owner's flat field."""
    return value.as_strided(piece.extent, (piece.stride, 1), value.storage_offset() + piece.owner_offset)


def _copy_unit(matrix, task, field, payload, *, assembling):
    for piece in task.pieces:
        row, column = piece.offset
        rows, columns = piece.extent
        rectangle = matrix.narrow(0, row, rows).narrow(1, column, columns)
        source = (_owner_view(field[task.key], piece) if payload is None else
                  payload.narrow(0, piece.receive_offset, piece.numel).view(piece.extent))
        (rectangle if assembling else source).copy_(source if assembling else rectangle)


def lower_sliced_muon(
    plan: SlicedOptimizerPlan, *, store: Any, communicator: Any, add: Callable[..., str],
    orders: Mapping[str, int], window: int, calls: list[CommunicationCall],
    prefix: str, ready: tuple[str, ...], version: Callable[[TaskContext], int], acceptance_id: str | None,
) -> str:
    """Keep candidate momentum on each owner. Exchange only split matrix units."""
    rank = store.rank

    def prepare(ctx):
        coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
        return store.begin_sliced_muon(coefficient, version(ctx), ctx)

    staged = add(f"{prefix}/momentum", Lane.AUX_COMPUTE, prepare, ready)
    slots = {}
    for index, group in enumerate(plan.microgroups):
        if rank not in group.group.ranks:
            continue
        hosted = {}
        for task in group.tasks:
            if task.host_rank == rank:
                hosted.setdefault(task.key, []).append(task)
        if group.is_local and not hosted:
            continue
        # Use global positions, just like collective_schedule. An absent
        # participant must not renumber or release another group's slot.
        slot = index % window
        deps = (staged, slots[slot]) if slot in slots else (staged,)
        name = f"optimizer_task/{group.id}"
        packed = gathered = None
        if not group.is_local:
            pieces = tuple((task.key, p) for task in group.tasks for p in task.pieces if p.rank == rank)

            def pack(ctx, pieces=pieces, transfer=group.rank_transfers[rank]):
                import torch

                inputs = ctx.get(staged).inputs
                send = torch.empty(transfer.send_numel, dtype=torch.float32, device=store.device)
                receive = send.new_empty((transfer.receive_numel,))
                ctx.retain(send, receive)
                for key, piece in pieces:
                    target = send.narrow(0, piece.send_offset, piece.numel).view(piece.extent)
                    target.copy_(_owner_view(inputs[key], piece))
                return _Transfer(send, receive)

            packed = add(f"{name}/pack", Lane.AUX_COMPUTE, pack, deps)
            gathered = _exchange(group, "gather", packed, rank=rank, communicator=communicator,
                                 add=add, orders=orders, calls=calls)
            deps = (staged, packed, gathered)

        def compute(ctx, hosted=hosted, packed=packed, gathered=gathered):
            import torch

            packet = ctx.get(staged)
            payload = ctx.get(gathered) if gathered is not None else None
            for key, tasks in hosted.items():
                matrices = torch.empty((len(tasks), *tasks[0].shape), dtype=torch.float32, device=store.device)
                ctx.retain(matrices)
                for task, matrix in zip(tasks, matrices, strict=True):
                    _copy_unit(matrix, task, packet.inputs, payload, assembling=True)
                directions = store.compute_sliced_muon(packet, key, matrices, ctx)
                ctx.retain(directions)
                for task, direction in zip(tasks, directions, strict=True):
                    _copy_unit(direction, task, packet.directions, payload, assembling=False)
                    if payload is None:
                        packet.record_direction(key, task.numel)
            # Gather has finished reading send. Each direction overwrites
            # its own disjoint input regions in receive before the inverse.
            if payload is not None:
                return _Transfer(payload, ctx.get(packed).send)

        done = add(f"{name}/compute", Lane.AUX_COMPUTE, compute, deps)
        if not group.is_local:
            scattered = _exchange(group, "scatter", done, rank=rank, communicator=communicator,
                                  add=add, orders=orders, calls=calls)

            def unpack(ctx, pieces=pieces, source=scattered):
                packet = ctx.get(staged)
                values = ctx.get(source)
                for key, piece in pieces:
                    source_view = values.narrow(0, piece.send_offset, piece.numel).view(piece.extent)
                    _owner_view(packet.directions[key], piece).copy_(source_view)
                    packet.record_direction(key, piece.numel)

            done = add(f"{name}/unpack", Lane.AUX_COMPUTE, unpack, (staged, scattered))
        # A device stream wait alone would allow the next allocation before
        # completion. Use a value-only CPU fence before reusing the window.
        slots[slot] = add(f"{name}/retire", Lane.CPU, TaskValue(), (done,), priority=20)

    return add(f"{prefix}/apply", Lane.AUX_COMPUTE,
               lambda ctx: store.commit_sliced_muon(ctx.get(staged), ctx), (staged, *slots.values()))


@dataclass
class _CommitInputs:
    candidates: Mapping[str, Any]
    directions: Mapping[str, Any]
    host_directions: Any = None


def _copy_regions(full: Any, local: Any, shard: Any, *, assembling: bool) -> None:
    """Map disjoint fused-QKV regions, preserving the global matrix order."""
    if shard.axis is None:
        (full if assembling else local).copy_(local if assembling else full)
        return
    offset = 0
    for start, stop in shard.ranges:
        count = stop - start
        whole = full.narrow(shard.axis, start, count)
        part = local.narrow(shard.axis, offset, count)
        (whole if assembling else part).copy_(part if assembling else whole)
        offset += count


def lower_optimizer_tasks(
    plan: DistributedOptimizerPlan, *, store: Any, communicator: Any,
    add: Callable[..., str], orders: Mapping[str, int], window: int,
    begin_id: str, reductions: Mapping[str, str], acceptance_id: str | None,
    reader_releases: Mapping[str, Sequence[str]], commit_dependencies: Sequence[str],
    optimizer_dependencies: Sequence[str], version: Callable[[TaskContext], int],
    device_publication_keys: frozenset[str],
) -> tuple[dict[str, str], tuple[str, ...], tuple[CommunicationCall, ...]]:
    """Return local shard commit prerequisites, retirement tasks and manifest.

    A group owns only its own invocation tensors. Retirement precedes reuse of
    its window slot; graph result consumer counts release transport allocations.
    Authoritative state/master writes wait for finite acceptance and old readers.
    """
    rank = store.rank
    needs_d2h = "d2h" in get_device_capabilities(store.device.type).host_transfer_kinds
    completed, applied, calls = {}, {}, []
    readers = tuple(dict.fromkeys(task for tasks in reader_releases.values() for task in tasks))
    base = tuple(dict.fromkeys((begin_id, *reductions.values(), *optimizer_dependencies,
                               *((acceptance_id,) if acceptance_id is not None else ()))))

    def compute_hosted(ctx, group_id, hosted, gradients):
        coefficient = ctx.get(acceptance_id) if acceptance_id is not None else 1.0
        calculate_group = getattr(store, "compute_task_group", None)
        if len(hosted) > 1 and callable(calculate_group):
            return calculate_group(group_id, gradients, coefficient, version(ctx), ctx)
        return {task.id: store.compute_task(task.id, gradients[task.id], coefficient, version(ctx), ctx)
                for task in hosted}

    for index, group in enumerate(plan.microgroups):
        if rank not in group.group.ranks:
            continue
        transfer = group.rank_transfers[rank]
        incoming = tuple(route for route in group.routes if route.owner_rank == rank)
        hosted = tuple(task for task in group.tasks if task.host_rank == rank)
        if group.is_local and not hosted:
            continue
        shard_index = {(task.id, shard.key): shard.shard for task in group.tasks for shard in task.shards}
        outgoing = tuple(route for route in group.routes if route.host_rank == rank)
        # Windows count global groups; wait for every still-local predecessor
        # outside the window, including when successive groups use other ranks.
        slot = tuple(task for position, task in completed.items() if position <= index - window)
        prefix = f"optimizer_task/{group.id}"

        if group.is_local:
            def stage_gradients(ctx, hosted=hosted):
                import torch

                gradients = {}
                for task in hosted:
                    gradient = store.optimizer_gradient(task.shards[0].key)
                    gradients[task.id] = gradient.to(device=store.device, dtype=torch.float32, non_blocking=True)
                    ctx.retain(gradient, gradients[task.id])
                return gradients

            staged = add(f"{prefix}/stage", Lane.H2D, stage_gradients, (*base, *slot))

            def compute_local(ctx, source=staged, group_id=group.id, hosted=hosted):
                return compute_hosted(ctx, group_id, hosted, ctx.get(source))

            computed = add(f"{prefix}/compute", Lane.AUX_COMPUTE, compute_local,
                           (staged, *((acceptance_id,) if acceptance_id is not None else ())))

            def copy_local_outputs(ctx, source=computed, hosted=hosted):
                candidates = ctx.get(source)
                for candidate in candidates.values():
                    store.copy_task_candidate(candidate, ctx)
                directions = {task.shards[0].key: candidates[task.id].direction for task in hosted}
                host_templates = {key: direction for key, direction in directions.items()
                                  if needs_d2h
                                  and store.entries[key].spec.master_weight_residency == "cpu"}
                host = (store.pool.allocate(host_templates,
                        group="optimizer_task_directions" if store.weights.slots_configured else None)
                        if host_templates else None)
                for key in host_templates:
                    host.tensors[key].copy_(directions[key], non_blocking=True)
                    directions[key] = host.tensors[key]
                ctx.retain(candidates, host, *directions.values())
                return _CommitInputs(candidates, directions, host)

            copied = add(f"{prefix}/copy", Lane.D2H, copy_local_outputs, (computed,))
        else:
            def pack(ctx, routes=incoming, transfer=transfer):
                import torch

                send = torch.empty(transfer.send_numel, dtype=torch.float32, device=store.device)
                receive = torch.empty(transfer.receive_numel, dtype=torch.float32, device=store.device)
                for route in routes:
                    gradient = store.optimizer_gradient(route.key)
                    send.narrow(0, route.send_offset, route.numel).copy_(gradient.reshape(-1), non_blocking=True)
                    ctx.retain(gradient)
                ctx.retain(send, receive)
                return _Transfer(send, receive)

            packed = add(f"{prefix}/pack", Lane.H2D, pack, (*base, *slot))

            gathered = _exchange(group, "gather", packed, rank=rank, communicator=communicator,
                                 add=add, orders=orders, calls=calls)

            def compute(ctx, source=gathered, group_id=group.id, hosted=hosted, routes=outgoing,
                        shard_index=shard_index):
                import torch

                payload = ctx.get(source)
                full = {task.id: torch.empty(task.shape, dtype=torch.float32, device=store.device) for task in hosted}
                ctx.retain(payload, *full.values())
                for route in routes:
                    shard = shard_index[route.task_id, route.key]
                    local = payload.narrow(0, route.receive_offset, route.numel).view(shard.local_shape)
                    _copy_regions(full[route.task_id], local, shard, assembling=True)
                return compute_hosted(ctx, group_id, hosted, full)

            computed = add(f"{prefix}/compute", Lane.AUX_COMPUTE, compute,
                           (gathered, *((acceptance_id,) if acceptance_id is not None else ())))

            def pack_updates(ctx, source=computed, routes=outgoing, transfer=transfer, shard_index=shard_index):
                import torch

                candidates = ctx.get(source)
                send = torch.empty(transfer.receive_numel, dtype=torch.float32, device=store.device)
                receive = torch.empty(transfer.send_numel, dtype=torch.float32, device=store.device)
                for route in routes:
                    shard = shard_index[route.task_id, route.key]
                    target = send.narrow(0, route.receive_offset, route.numel).view(shard.local_shape)
                    _copy_regions(candidates[route.task_id].direction, target, shard, assembling=False)
                ctx.retain(send, receive, candidates)
                return _Transfer(send, receive)

            packed_updates = add(f"{prefix}/pack_updates", Lane.AUX_COMPUTE, pack_updates, (computed,))
            scattered = _exchange(group, "scatter", packed_updates, rank=rank, communicator=communicator,
                                  add=add, orders=orders, calls=calls)

            def copy_outputs(ctx, source=scattered, state_source=computed, routes=incoming, shard_index=shard_index):
                import torch

                candidates = ctx.get(state_source)
                for candidate in candidates.values():
                    store.copy_task_candidate(candidate, ctx)
                payload, directions = ctx.get(source), {}
                host_templates = {
                    route.key: payload.narrow(0, route.send_offset, route.numel).view(shard_index[route.task_id, route.key].local_shape)
                    for route in routes if needs_d2h
                    and store.entries[route.key].spec.master_weight_residency == "cpu"
                }
                host = (store.pool.allocate(host_templates,
                        group="optimizer_task_directions" if store.weights.slots_configured else None)
                        if host_templates else None)
                for route in routes:
                    entry = store.entries[route.key]
                    value = payload.narrow(0, route.send_offset, route.numel).view(shard_index[route.task_id, route.key].local_shape)
                    if entry.spec.master_weight_residency == "cpu" and needs_d2h:
                        target = host.tensors[route.key]
                        target.copy_(value, non_blocking=True)
                        directions[route.key] = target
                    else:
                        directions[route.key] = value
                ctx.retain(payload, candidates, host, *directions.values())
                return _CommitInputs(candidates, directions, host)

            copied = add(f"{prefix}/copy", Lane.D2H, copy_outputs, (scattered, computed))
        device_keys = tuple(route.key for route in incoming if store.entries[route.key].spec.master_weight_residency == "device")
        cpu_keys = tuple(route.key for route in incoming if store.entries[route.key].spec.master_weight_residency == "cpu")
        device_states = tuple(task.id for task in hosted if task.state_residency == "device")
        cpu_states = tuple(task.id for task in hosted if task.state_residency == "cpu")

        def apply_device(ctx, source=copied, keys=device_keys, states=device_states):
            inputs = ctx.get(source)
            for key in keys:
                store.apply_task_shard(key, inputs.directions[key], version(ctx), ctx)
            for task_id in states:
                store.commit_task(inputs.candidates[task_id])

        retire_deps = (copied, *readers, *commit_dependencies)
        mirrored = None
        if device_keys or device_states:
            device_applied = add(f"{prefix}/device_apply", Lane.AUX_COMPUTE, apply_device, retire_deps)
            mirror_keys = tuple(key for key in device_keys if key not in device_publication_keys)
            if mirror_keys:
                def mirror_masters(ctx, keys=mirror_keys):
                    return {key: store.copy_task_shard_master(key, version(ctx) + 1, ctx) for key in keys}

                mirrored = add(f"{prefix}/master_copy", Lane.D2H, mirror_masters, (device_applied,))
            retire_deps = (copied, mirrored or device_applied)

        def apply_cpu(ctx, source=copied, mirror_source=mirrored, keys=cpu_keys,
                      device_keys=device_keys, states=cpu_states):
            inputs = ctx.get(source)
            for key in keys:
                store.apply_task_shard(key, inputs.directions[key], version(ctx), ctx)
                store.prepare_task_shard_publication(key, version(ctx) + 1, None)
            mirrors = ctx.get(mirror_source) if mirror_source is not None else {}
            for key in device_keys:
                store.prepare_task_shard_publication(key, version(ctx) + 1, mirrors.get(key))
            for task_id in states:
                store.commit_task(inputs.candidates[task_id])
            if inputs.host_directions is not None:
                inputs.host_directions.release()
                inputs.host_directions = None

        retired = add(f"{prefix}/retire", Lane.CPU, apply_cpu, retire_deps, priority=20)
        completed[index] = retired
        applied.update((route.key, retired) for route in incoming)
    return applied, tuple(completed.values()), tuple(calls)

"""Plan source selection and a target snapshot without tensor I/O or writes.

Symbol index:
    plan_store_reshard  Validate sources, choose replicas and map target state.

Direct AdamW moments follow changed parameter partitions. Explicit optimizer
tasks can move independently while preserving mathematical-unit partitions.
Metadata validation and plan contracts live in their sibling modules; restore.py
coordinates reads and distributed validation before the manager applies state.
"""
from __future__ import annotations

from dataclasses import asdict
from math import prod
from typing import Any, Mapping, Sequence

from ..contracts import metadata_digest
from .contracts import ReplicaCheck, StoreReshardPlan, TensorRegion
from .transfers import changed_partitions, field_coordinates, parameter_transfers
from .metadata import (
    catalogue_stores, catalogue_tasks, checked_tensor, checkpoint_backings, optimizer_unit_region, saved_optimizer_plan,
    sliced_layouts, validate_source_snapshot,
)


def _counter(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Checkpoint {label} must be a nonnegative integer")
    return value


def _equal(values: Sequence[Any], label: str) -> Any:
    if not values or any(value != values[0] for value in values[1:]):
        raise ValueError(f"Checkpoint source replicas disagree on {label}")
    return values[0]


def plan_store_reshard(
    source_records: Sequence[Mapping[str, Any]], target: Any,
    target_descriptors: Sequence[Mapping[str, Any]],
) -> StoreReshardPlan:
    """Relocate saved state into a target's existing allocation, without writes.

    Every source tensor is represented by a TensorReference. The caller must
    validate all returned replica checks before materializing and applying the
    target. This function performs no tensor reads or distributed collectives.
    """
    source_parameters, source_units, source_ranks = catalogue_stores(
        [record["descriptor"] for record in source_records])
    target_parameters, target_units, target_ranks = catalogue_stores(target_descriptors)
    changed = changed_partitions(source_parameters, target_parameters, source_ranks, target_ranks)
    source_slices, target_slices = sliced_layouts(source_ranks), sliced_layouts(target_ranks)
    sliced = bool(source_slices or target_slices)
    if sliced and changed:
        raise ValueError("Restoring sliced optimizer fields requires unchanged TP parameter partitions")
    if metadata_digest(source_units) != metadata_digest(target_units):
        raise ValueError("Resharding cannot change optimizer mathematics or whole/head unit definitions")
    source_tasks, source_partition = catalogue_tasks(source_ranks, source_units)
    target_tasks, target_partition = catalogue_tasks(target_ranks, target_units)
    if source_partition != target_partition:
        raise ValueError("Resharding requires unchanged optimizer unit partitions and state shapes")
    rank = target.store.rank
    if rank not in target_ranks or metadata_digest(target.descriptor().as_dict()) != metadata_digest(target_ranks[rank][2]):
        raise ValueError("Resharding target descriptor changed during planning")

    ranked_records = ((r["descriptor"]["layout"]["rank"], r) for r in source_records)
    backings = {marker: field for marker, field, _ in checkpoint_backings(ranked_records, source_ranks)}
    saved_parameters, saved_tasks, source_plans = {}, {}, {}
    intervals, recipes = {}, {}
    for record in source_records:
        descriptor, state = record["descriptor"], record["state"]
        source_rank = descriptor["layout"]["rank"]
        entries, mappings, _ = source_ranks[source_rank]
        physical = descriptor["layout"].get("plan")
        raw_plan = None if physical is None else physical.get("optimizer_plan")
        digest = metadata_digest(raw_plan)
        if digest not in source_plans:
            source_plans[digest] = saved_optimizer_plan(raw_plan)
        validate_source_snapshot(state, descriptor, entries, source_plans[digest])
        expected_tasks = {task_id for task_id, mapping in mappings.items() if mapping["host_rank"] == source_rank}
        if set(state.get("optimizer_tasks", {})) != expected_tasks:
            raise ValueError("Checkpoint source optimizer task host state is missing or unexpected")
        for key, (marker, definition, mapping) in entries.items():
            saved = state["parameters"][key]
            if saved["owner_rank"] != mapping["owner_rank"]:
                raise ValueError("Checkpoint source parameter owner differs from its descriptor")
            _counter(saved["optimizer_step"], "optimizer_step")
            optimizer = (source_units[definition["optimizer_unit"]] if "optimizer_unit" in definition
                         else definition["optimizer"])
            recipes[marker] = optimizer["recipe"]
            if metadata_digest(saved["optimizer"]) != metadata_digest(optimizer["config"]):
                raise ValueError("Checkpoint source optimizer configuration differs from its logical definition")
            if (saved["master"] is not None) != mapping["master_present"]:
                raise ValueError("Checkpoint source master ownership differs from its descriptor")
            if set(saved["optimizer_state"]) != set(mapping["local_state_names"]):
                raise ValueError("Checkpoint source optimizer state names differ from its descriptor")
            bounds = source_slices[source_rank]["regions"][key] if source_slices else None
            if sliced and (saved["optimizer_step"] > saved["version"] or
                           (source_slices and bounds is None and saved["optimizer_step"] != 0)):
                raise ValueError(f"Checkpoint sliced optimizer step is invalid for {key!r}")
            if saved["master"] is not None:
                shape = (bounds[1] - bounds[0],) if bounds else marker[1].local_shape
                checked_tensor(saved["master"], rank=source_rank, shape=shape,
                        dtype="float32", label="master weight")
                if bounds:
                    intervals[saved["master"]] = tuple(bounds)
                expected = {} if "optimizer_unit" in definition else {
                    item["name"]: item for item in optimizer["states"]}
                if set(saved["optimizer_state"]) != set(expected):
                    raise ValueError("Checkpoint source authoritative optimizer state is incomplete")
                for name, spec in expected.items():
                    checked_tensor(saved["optimizer_state"][name], rank=source_rank,
                            shape=shape if bounds else tuple(spec["shape"]),
                            dtype=spec["dtype"], label=f"optimizer {name}")
            elif saved["optimizer_state"]:
                raise ValueError("Checkpoint source nonowner contains optimizer state")
            saved_parameters.setdefault(marker, []).append(saved)
        for task_id, saved in state.get("optimizer_tasks", {}).items():
            mapping = source_tasks[task_id]
            unit = source_units[mapping["logical_unit"]]
            marker = (mapping["logical_unit"], optimizer_unit_region(unit, mapping))
            for field in ("version", "optimizer_step"):
                _counter(saved[field], field)
            if set(saved["states"]) != set(mapping["state_shapes"]):
                raise ValueError("Checkpoint source optimizer task states are incomplete")
            state_specs = {item["name"]: item for item in unit["states"]}
            if set(saved["states"]) != set(state_specs):
                raise ValueError("Checkpoint source optimizer task state schema differs from its recipe")
            for name, value in saved["states"].items():
                checked_tensor(value, rank=source_rank, shape=tuple(mapping["state_shapes"][name]),
                        dtype=state_specs[name]["dtype"], label=f"optimizer task {name}")
            saved_tasks.setdefault(marker, []).append(saved)

    checks, selected_parameters, selected_tasks = list(backings.values()), {}, {}

    def candidates(identity, region, refs):
        check = ReplicaCheck(identity, region, refs)
        checks.append(check)
        return check

    for marker, copies in saved_parameters.items():
        identity, region = marker
        owners = [item for item in copies if item["master"] is not None]
        if not owners:
            raise ValueError(f"Checkpoint is missing an authoritative master for {identity!r}")
        version = _equal([item["version"] for item in copies], f"parameter version {identity}")
        step = _equal([item["optimizer_step"] for item in owners], f"optimizer step {identity}")
        values = {"version": version, "optimizer_step": step, "backing": backings.get(marker),
                  "fields": [], "optimizer_state": {}}
        names = _equal([tuple(sorted(item["optimizer_state"])) for item in owners], f"optimizer state names {identity}")
        # Only owners of the same interval are replicas. Whole source fields
        # use a single flat interval when the target splits them.
        whole = (0, prod(region.local_shape)) if sliced else None
        parts = {}
        for item in owners:
            bounds = intervals[item["master"]] if source_slices else whole
            parts.setdefault(bounds, []).append(item)
        for bounds, replicas in parts.items():
            values["fields"].append(candidates(*field_coordinates(marker, "master", bounds),
                                               [item["master"] for item in replicas]))
            for name in names:
                refs = [item["optimizer_state"][name] for item in replicas]
                if sliced or identity in changed:
                    values["fields"].append(candidates(*field_coordinates(
                        marker, name, bounds, recipe=recipes[marker]), refs))
                else:
                    # Factored or scalar fields occupy their own mathematical tensor.
                    tensor_id = ("parameter_optimizer", identity, repr(region), name)
                    check = candidates(tensor_id, TensorRegion(refs[0].shape), refs)
                    values["optimizer_state"][name] = check.references[0]
        selected_parameters[marker] = values
    task_markers = {tid: (task["logical_unit"], optimizer_unit_region(target_units[task["logical_unit"]], task))
                    for tid, task in target_ranks[rank][1].items() if task["host_rank"] == rank}
    for marker, copies in saved_tasks.items():
        identity, region = marker
        version = _equal([item["version"] for item in copies], f"optimizer task version {identity}")
        step = _equal([item["optimizer_step"] for item in copies], f"optimizer task step {identity}")
        names = _equal([tuple(sorted(item["states"])) for item in copies], f"optimizer task states {identity}")
        fields = {}
        for name in names:
            refs = [item["states"][name] for item in copies]
            tensor_id = ("optimizer_unit", identity, repr(region), name)
            fields[name] = candidates(tensor_id, TensorRegion(refs[0].shape), refs).references[0]
        selected_tasks[marker] = {"version": version, "optimizer_step": step, "states": fields}
    if selected_tasks.keys() != source_partition.keys():
        raise ValueError("Checkpoint source is missing optimizer unit states")
    # An optimizer host may be distinct from every master owner. Cross-check
    # the authoritative epochs using global coordinates, not old task IDs.
    for mapping in source_tasks.values():
        unit = source_units[mapping["logical_unit"]]
        saved = selected_tasks[mapping["logical_unit"], optimizer_unit_region(unit, mapping)]
        for source in mapping["sources"]:
            source_rank = source["owner_rank"]
            entries = source_ranks[source_rank][0]
            parameter = selected_parameters[entries[source["store_key"]][0]]
            if (parameter["version"], parameter["optimizer_step"]) != (saved["version"], saved["optimizer_step"]):
                raise ValueError("Checkpoint optimizer unit and master versions/steps disagree")

    target_slice = target_slices.get(rank)
    local_parameters = parameter_transfers(selected_parameters, target_ranks[rank][0], changed, rank,
                                          sliced=sliced, target_slice=target_slice)
    store = target.store
    with store.lock:
        store.weights.require_drained()
        store._require_optimizer_tasks_drained()
        ownership = store._checkpoint_optimizer_ownership()
        template = {"format_version": store._snapshot_format(ownership), "rank": rank, "parameters": {}}
        if target_slice is not None:
            template["optimizer_slices"] = target_slice
        if ownership:
            template["optimizer_ownership"] = ownership
        for key, entry in store.entries.items():
            template["parameters"][key] = dict(local_parameters[key], owner_rank=entry.spec.owner_rank,
                optimizer=asdict(entry.spec.optimizer), optimizer_plan_signature=store._parameter_optimizer_signature(key))
        if store.optimizer_plan is not None:
            template["optimizer_task_plan"] = store.optimizer_plan.signature
            template["optimizer_tasks"] = {tid: selected_tasks[task_markers[tid]] for tid in store.optimizer_unit_states}
    return StoreReshardPlan(template, tuple(checks))


__all__ = ("plan_store_reshard",)

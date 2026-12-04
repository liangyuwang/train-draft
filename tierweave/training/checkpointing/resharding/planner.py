"""Plan source selection and a target snapshot without tensor I/O or writes.

Symbol index:
    plan_store_reshard  Validate sources, choose replicas and map target state.

The current policy preserves parameter and optimizer-unit partitions while
changing replicas, owners, task hosts, store keys and physical allocation.
Metadata validation and plan contracts live in their sibling modules; restore.py
coordinates reads and distributed validation before the manager applies state.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from ..contracts import metadata_digest
from ..tensor_references import TensorReference
from .contracts import ReplicaCheck, StoreReshardPlan, TensorRegion
from .metadata import (
    catalogue_stores, catalogue_tasks, optimizer_unit_region, saved_optimizer_plan,
    validate_partitions, validate_source_snapshot,
)


def _counter(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Checkpoint {label} must be a nonnegative integer")
    return value


def _equal(values: Sequence[Any], label: str) -> Any:
    if not values or any(value != values[0] for value in values[1:]):
        raise ValueError(f"Checkpoint source replicas disagree on {label}")
    return values[0]


def _tensor(value: Any, *, rank: int, shape: tuple[int, ...], dtype: str, label: str) -> TensorReference:
    if (not isinstance(value, TensorReference) or value.rank != rank
            or value.shape != shape or value.dtype != dtype):
        raise ValueError(f"Checkpoint {label} tensor shape, dtype or source rank differs from its descriptor")
    return value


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
    if source_parameters.keys() != target_parameters.keys():
        raise ValueError("Resharding phase one requires unchanged global parameters and TP/EP shard regions")
    validate_partitions(source_parameters)
    if source_parameters != target_parameters:
        raise ValueError("Resharding cannot change parameter dtype, optimizer mathematics, device type or gradient precision")
    if metadata_digest(source_units) != metadata_digest(target_units):
        raise ValueError("Resharding cannot change optimizer mathematics or whole/head unit definitions")
    source_tasks, source_partition = catalogue_tasks(source_ranks, source_units)
    target_tasks, target_partition = catalogue_tasks(target_ranks, target_units)
    if source_partition != target_partition:
        raise ValueError("Resharding phase one requires unchanged optimizer unit partitions and state shapes")
    rank = target.store.rank
    if rank not in target_ranks or metadata_digest(target.descriptor().as_dict()) != metadata_digest(target_ranks[rank][2]):
        raise ValueError("Resharding target descriptor changed during planning")

    saved_parameters, saved_tasks, source_plans = {}, {}, {}
    for record in source_records:
        descriptor, state = record["descriptor"], record["state"]
        source_rank = descriptor["layout"]["rank"]
        entries, mappings, _ = source_ranks[source_rank]
        if state.get("rank") != source_rank or state.get("format_version") not in (1, 2, 3):
            raise ValueError("Checkpoint source state rank or format is invalid")
        if set(state["parameters"]) != set(entries):
            raise ValueError("Checkpoint source parameter keys differ from its descriptor")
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
            for field in ("version", "optimizer_step"):
                _counter(saved[field], field)
            optimizer = (source_units[definition["optimizer_unit"]] if "optimizer_unit" in definition
                         else definition["optimizer"])
            if metadata_digest(saved["optimizer"]) != metadata_digest(optimizer["config"]):
                raise ValueError("Checkpoint source optimizer configuration differs from its logical definition")
            _tensor(saved["backing"], rank=source_rank, shape=marker[1].local_shape,
                    dtype=definition["dtype"], label="parameter backing")
            if (saved["master"] is not None) != mapping["master_present"]:
                raise ValueError("Checkpoint source master ownership differs from its descriptor")
            if set(saved["optimizer_state"]) != set(mapping["local_state_names"]):
                raise ValueError("Checkpoint source optimizer state names differ from its descriptor")
            if saved["master"] is not None:
                _tensor(saved["master"], rank=source_rank, shape=marker[1].local_shape,
                        dtype="float32", label="master weight")
                expected = {} if "optimizer_unit" in definition else {
                    item["name"]: item for item in optimizer["states"]}
                if set(saved["optimizer_state"]) != set(expected):
                    raise ValueError("Checkpoint source authoritative optimizer state is incomplete")
                for name, spec in expected.items():
                    _tensor(saved["optimizer_state"][name], rank=source_rank,
                            shape=tuple(spec["shape"]), dtype=spec["dtype"], label=f"optimizer {name}")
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
                _tensor(value, rank=source_rank, shape=tuple(mapping["state_shapes"][name]),
                        dtype=state_specs[name]["dtype"], label=f"optimizer task {name}")
            saved_tasks.setdefault(marker, []).append(saved)

    checks, selected_parameters, selected_tasks = [], {}, {}

    def choose(identity: tuple[str, ...], region: TensorRegion, values: Sequence[TensorReference]) -> TensorReference:
        ordered = tuple(sorted(set(values), key=lambda ref: (ref.rank, ref.slot)))
        if not ordered or any((value.shape, value.dtype) != (ordered[0].shape, ordered[0].dtype) for value in ordered):
            raise ValueError("Checkpoint source replicas disagree on tensor metadata")
        checks.append(ReplicaCheck(identity, region, ordered))
        return ordered[0]

    for marker, copies in saved_parameters.items():
        identity, region = marker
        owners = [item for item in copies if item["master"] is not None]
        if not owners:
            raise ValueError(f"Checkpoint is missing an authoritative master for {identity!r}")
        version = _equal([item["version"] for item in copies], f"parameter version {identity}")
        step = _equal([item["optimizer_step"] for item in owners], f"optimizer step {identity}")
        values = {"version": version, "optimizer_step": step,
                  "backing": choose(("parameter", identity, "backing"), region, [item["backing"] for item in copies]),
                  "master": choose(("parameter", identity, "master"), region, [item["master"] for item in owners]),
                  "optimizer_state": {}}
        names = _equal([tuple(sorted(item["optimizer_state"])) for item in owners], f"optimizer state names {identity}")
        for name in names:
            refs = [item["optimizer_state"][name] for item in owners]
            # Direct optimizer states belong to this declared mathematical local
            # parameter unit. Factored/scalar states must never inherit guessed
            # parameter slicing rules when TP support is expanded later.
            values["optimizer_state"][name] = choose(
                ("parameter_optimizer", identity, repr(region), name), TensorRegion(refs[0].shape), refs)
        selected_parameters[marker] = values
    for marker, copies in saved_tasks.items():
        identity, region = marker
        version = _equal([item["version"] for item in copies], f"optimizer task version {identity}")
        step = _equal([item["optimizer_step"] for item in copies], f"optimizer task step {identity}")
        names = _equal([tuple(sorted(item["states"])) for item in copies], f"optimizer task states {identity}")
        selected_tasks[marker] = {"version": version, "optimizer_step": step, "states": {
            name: choose(("optimizer_unit", identity, repr(region), name), TensorRegion(copies[0]["states"][name].shape),
                         [item["states"][name] for item in copies]) for name in names}}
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

    store = target.store
    with store.lock:
        store.weights.require_drained()
        store._require_optimizer_tasks_drained()
        ownership = store._checkpoint_optimizer_ownership()
        template = {"format_version": 3 if store.optimizer_plan is not None else (2 if ownership else 1),
                    "rank": rank, "parameters": {}}
        if ownership:
            template["optimizer_ownership"] = ownership
        entries, task_mappings, _ = target_ranks[rank]
        for key, entry in store.entries.items():
            saved = selected_parameters[entries[key][0]]
            template["parameters"][key] = {
                "owner_rank": entry.spec.owner_rank, "optimizer": asdict(entry.spec.optimizer),
                "optimizer_plan_signature": store._parameter_optimizer_signature(key),
                "version": saved["version"], "optimizer_step": saved["optimizer_step"],
                "backing": saved["backing"], "master": saved["master"] if entry.master is not None else None,
                "optimizer_state": {name: saved["optimizer_state"][name] for name in entry.optimizer_state},
            }
        if store.optimizer_plan is not None:
            template["optimizer_task_plan"] = store.optimizer_plan.signature
            template["optimizer_tasks"] = {}
            for task_id in store.optimizer_unit_states:
                mapping = task_mappings[task_id]
                identity = mapping["logical_unit"]
                template["optimizer_tasks"][task_id] = selected_tasks[identity, optimizer_unit_region(target_units[identity], mapping)]
    return StoreReshardPlan(template, tuple(checks))


__all__ = ("plan_store_reshard",)

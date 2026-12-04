"""Plan checkpoint state transfers by logical identity and tensor coordinates.

Symbol index:
    TensorRegion       Canonical full or concatenated-axis tensor coordinates.
    ReplicaCheck       Source copies that must agree before any restore writes.
    StoreReshardPlan   Target snapshot metadata plus selected tensor references.
    plan_store_reshard Validate logical state and relocate complete storage units.

The first execution policy preserves the parameter and optimizer-unit partitions.
It changes replicas, owners, task hosts, store keys and physical allocation only.
Regions and state identities are independent of those placements so later TP/EP
policies can add intersection reads without changing the checkpoint I/O layer.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from ...core.parameter_sharding import ParameterShard
from ...core.communication import GroupSpec
from ..optimizers import OptimizerConfig, get_optimizer
from ..optimizers.distributed import (
    DistributedOptimizerPlan, DistributedOptimizerTask, OptimizerMicroGroup,
    OptimizerParameterShard, OptimizerTaskShard,
)
from ..optimizers.units import OptimizerUnitLayout
from .contracts import metadata_digest
from .tensor_references import TensorReference


@dataclass(frozen=True)
class TensorRegion:
    global_shape: tuple[int, ...]
    axis: int | None = None
    ranges: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        checked = ParameterShard("checkpoint.region", self.global_shape, self.axis, self.ranges)
        object.__setattr__(self, "global_shape", checked.global_shape)
        object.__setattr__(self, "ranges", checked.ranges)

    @property
    def local_shape(self) -> tuple[int, ...]:
        if self.axis is None:
            return self.global_shape
        shape = list(self.global_shape)
        shape[self.axis] = sum(stop - start for start, stop in self.ranges)
        return tuple(shape)


@dataclass(frozen=True)
class ReplicaCheck:
    identity: tuple[str, ...]
    region: TensorRegion
    references: tuple[TensorReference, ...]


def _references(value: Any) -> tuple[TensorReference, ...]:
    found = {}

    def visit(item: Any) -> None:
        if isinstance(item, TensorReference):
            found[item] = None
        elif isinstance(item, Mapping):
            for child in item.values():
                visit(child)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)

    visit(value)
    return tuple(found)


@dataclass(frozen=True)
class StoreReshardPlan:
    template: Mapping[str, Any]
    checks: tuple[ReplicaCheck, ...]

    @property
    def references(self) -> tuple[TensorReference, ...]:
        return _references(self.template)

    def materialize(self, loaded: Mapping[TensorReference, Any]) -> dict[str, Any]:
        """Build independent restore containers; tensor buffers remain in staging."""
        import torch

        def visit(value: Any) -> Any:
            if isinstance(value, TensorReference):
                tensor = loaded[value]
                if (not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu"
                        or tuple(tensor.shape) != value.shape
                        or str(tensor.dtype).removeprefix("torch.") != value.dtype
                        or tensor.layout != torch.strided):
                    raise ValueError("Resharded tensor differs from its saved reference")
                return tensor
            if isinstance(value, Mapping):
                return {key: visit(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                children = [visit(item) for item in value]
                return tuple(children) if isinstance(value, tuple) else children
            return value

        return visit(self.template)


def _region(value: Mapping[str, Any]) -> TensorRegion:
    if value.get("identity_scope") != "global":
        raise ValueError("Resharding requires explicitly declared global parameter identities")
    return TensorRegion(tuple(value["global_shape"]), value["axis"],
                        tuple(tuple(pair) for pair in value["ranges"]))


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


def _unique(records: Sequence[Mapping[str, Any]], key: str, label: str) -> dict[str, Mapping[str, Any]]:
    result = {}
    for value in records:
        name = value[key]
        if type(name) is not str or not name or name.strip() != name:
            raise ValueError(f"Checkpoint {label} identity must be nonempty text")
        if name in result and metadata_digest(result[name]) != metadata_digest(value):
            raise ValueError(f"Checkpoint {label} identity has conflicting declarations: {name!r}")
        result[name] = value
    return result


def _catalogue(descriptors: Sequence[Mapping[str, Any]]) -> tuple[dict, dict, dict]:
    parameters, units, ranks = {}, {}, {}
    for descriptor in descriptors:
        if descriptor.get("kind") != "tierweave.parameter_store" or descriptor.get("version") != 1:
            raise ValueError("Unsupported parameter-store resharding descriptor")
        logical, layout = descriptor["logical"], descriptor["layout"]
        rank = layout["rank"]
        if type(rank) is not int or rank < 0 or rank in ranks:
            raise ValueError("Checkpoint store descriptors require unique nonnegative ranks")
        by_id = _unique(logical["parameters"], "id", "parameter")
        by_key = _unique(layout["parameters"], "store_key", "store key")
        if len(by_key) != len(layout["parameters"]):
            raise ValueError("Checkpoint descriptor repeats a local store key")
        if set(by_id) != {value["logical"]["id"] for value in by_key.values()}:
            raise ValueError("Checkpoint logical parameters and storage mappings differ")
        entries = {}
        for key, mapping in by_key.items():
            identity = mapping["logical"]["id"]
            region = _region(mapping["logical"])
            definition = by_id[identity]
            if (definition.get("identity_scope") != "global"
                    or tuple(definition.get("global_shape", ())) != region.global_shape):
                raise ValueError("Checkpoint parameter identity differs from its region")
            marker = (identity, region)
            # Replica count/owner/residency/packing are physical choices. These
            # fields affect the represented numerical state and remain fixed.
            signature = (metadata_digest(definition), mapping["gradient_dtype"],
                         mapping["gradient_reduction"], layout["device_type"])
            previous = parameters.setdefault(marker, signature)
            if previous != signature:
                raise ValueError(f"Checkpoint replicas disagree on parameter semantics for {identity!r}")
            entries[key] = (marker, definition, mapping)
        unit_definitions = _unique(logical["optimizer_units"], "id", "optimizer unit")
        task_mappings = _unique(layout["optimizer_tasks"], "task_id", "optimizer task")
        if len(task_mappings) != len(layout["optimizer_tasks"]):
            raise ValueError("Checkpoint descriptor repeats an optimizer task")
        for identity, definition in unit_definitions.items():
            previous = units.setdefault(identity, definition)
            if metadata_digest(previous) != metadata_digest(definition):
                raise ValueError(f"Checkpoint replicas disagree on optimizer mathematics for {identity!r}")
        for mapping in task_mappings.values():
            if mapping["logical_unit"] not in unit_definitions:
                raise ValueError("Checkpoint task has no logical optimizer unit")
        ranks[rank] = (entries, task_mappings, descriptor)
    return parameters, units, ranks


def _check_partitions(parameters: Mapping[tuple[str, TensorRegion], Any]) -> None:
    partitions = {}
    for identity, region in parameters:
        partitions.setdefault(identity, []).append(region)
    for identity, regions in partitions.items():
        shape, axis = regions[0].global_shape, regions[0].axis
        if any(item.global_shape != shape or item.axis != axis for item in regions):
            raise ValueError(f"Checkpoint parameter {identity!r} has incompatible shard axes or shapes")
        if axis is None:
            continue
        position = 0
        for start, stop in sorted(pair for region in regions for pair in region.ranges):
            if start != position:
                raise ValueError(f"Checkpoint parameter {identity!r} has overlapping or missing shards")
            position = stop
        if position != shape[axis]:
            raise ValueError(f"Checkpoint parameter {identity!r} has missing shards")


def _unit_region(unit: Mapping[str, Any], mapping: Mapping[str, Any]) -> TensorRegion:
    shape = tuple(unit["math_shape"])
    ranges = mapping["unit_ranges"]
    if unit["unit_layout"] is None:
        if ranges is not None:
            raise ValueError("Whole-matrix optimizer state cannot declare head ranges")
        return TensorRegion(shape)
    if ranges is None:
        raise ValueError("Independent optimizer units need explicit global unit ranges")
    return TensorRegion(shape, 0, tuple(tuple(pair) for pair in ranges))


def _task_catalogue(ranks: Mapping[int, Any], units: Mapping[str, Any]) -> tuple[dict, dict]:
    tasks, partitions = {}, {}
    for _, mappings, _ in ranks.values():
        for task_id, mapping in mappings.items():
            previous = tasks.setdefault(task_id, mapping)
            if metadata_digest(previous) != metadata_digest(mapping):
                raise ValueError("Checkpoint ranks disagree on optimizer task placement")
            identity = mapping["logical_unit"]
            region = _unit_region(units[identity], mapping)
            marker = (identity, region)
            signature = metadata_digest(mapping["state_shapes"])
            previous_signature = partitions.setdefault(marker, signature)
            if previous_signature != signature:
                raise ValueError("Checkpoint optimizer copies disagree on state shapes")
    if set(units) != {identity for identity, _ in partitions}:
        raise ValueError("Checkpoint optimizer units have missing tasks")
    _check_partitions(partitions)
    return tasks, partitions


def _saved_optimizer_plan(raw: Mapping[str, Any] | None) -> Any:
    """Rebuild saved physical signatures from their own declared source layout."""
    if raw is None:
        return None

    def group(value: Sequence[Any]) -> GroupSpec:
        return GroupSpec(value[0], value[1], tuple(value[2]))

    tasks = []
    for item in raw["tasks"]:
        config = OptimizerConfig(**item["optimizer"])
        layout = None if item.get("unit_layout") is None else OptimizerUnitLayout(**item["unit_layout"])
        shape = tuple(item["shape"])
        math_shape = shape if layout is None else layout.batch_shape(shape)
        math_plan = get_optimizer(config).plan(math_shape, config)
        if metadata_digest(math_plan.signature) != metadata_digest(item["math_plan"]):
            raise ValueError("Checkpoint source optimizer task recipe signature differs from its layout")
        tasks.append(DistributedOptimizerTask(
            item["id"], item["unit_key"], shape, config, math_plan,
            item["host_rank"], item["state_residency"],
            tuple(OptimizerTaskShard(value["key"], value["owner_rank"], ParameterShard(**value["shard"]))
                  for value in item["shards"]), group(item["group"]),
            copy_index=item["copy_index"], unit_layout=layout, local=item.get("local", False),
        ))
    indexed = {task.id: task for task in tasks}
    microgroups = tuple(OptimizerMicroGroup(value["id"], tuple(indexed[key] for key in value["tasks"]),
                                          group(value["group"]), value["dtype"])
                       for value in raw["microgroups"])
    bindings = tuple(OptimizerParameterShard(value[0], value[1], value[2], group(value[3]),
                        ParameterShard(value[0], value[4][0], value[4][1], value[4][2], value[4][3]))
                     for value in raw["parameter_shards"])
    return DistributedOptimizerPlan(tuple(tasks), microgroups, bindings)


def _source_snapshot_schema(state: Mapping[str, Any], descriptor: Mapping[str, Any], entries: Mapping[str, Any],
                            optimizer_plan: Any) -> None:
    """Do not erase corrupted saved signatures while installing target metadata."""
    layout = descriptor["layout"].get("plan")
    ownership = {}
    for bucket in (() if layout is None else layout["buckets"]):
        owners = bucket.get("optimizer_owners", ())
        if owners:
            declaration = (bucket["owner_rank"], tuple(
                (item["group"]["name"], item["group"]["kind"],
                 tuple(item["group"]["ranks"]), item["owner_rank"]) for item in owners))
            ownership.update({key: declaration for key in bucket["keys"] if key in entries})
    expected_version = 3 if optimizer_plan is not None else (2 if ownership else 1)
    if state.get("format_version") != expected_version:
        raise ValueError("Checkpoint source snapshot format differs from its layout")
    if metadata_digest(state.get("optimizer_ownership", {})) != metadata_digest(ownership):
        raise ValueError("Checkpoint source optimizer ownership signature differs from its layout")
    expected_plan = None if optimizer_plan is None else optimizer_plan.signature
    if metadata_digest(state.get("optimizer_task_plan")) != metadata_digest(expected_plan):
        raise ValueError("Checkpoint source optimizer task plan signature differs from its layout")
    mappings = {value["task_id"]: value for value in descriptor["layout"]["optimizer_tasks"]}
    expected_tasks = {} if optimizer_plan is None else optimizer_plan.task_by_id
    if set(mappings) != set(expected_tasks):
        raise ValueError("Checkpoint optimizer task mappings differ from the saved source plan")
    for task_id, task in expected_tasks.items():
        unit_ranges = None
        if task.unit_layout is not None:
            unit_ranges = ([[0, task.unit_layout.batch_shape(task.shards[0].shard.global_shape)[0]]]
                           if not task.local or not task.shards[0].shard.is_sharded else
                           [[start // task.unit_layout.block_size, stop // task.unit_layout.block_size]
                            for start, stop in task.shards[0].shard.ranges])
        expected_mapping = {
            "task_id": task.id, "logical_unit": task.unit_key, "unit_ranges": unit_ranges,
            "host_rank": task.host_rank, "copy_index": task.copy_index,
            "state_residency": task.state_residency,
            "state_shapes": {item.name: list(item.shape) for item in task.math_plan.states},
            "sources": [{"store_key": item.key, "owner_rank": item.owner_rank,
                         "gradient_reduction": item.shard.gradient_reduction,
                         "global_shape": list(item.shard.global_shape), "axis": item.shard.axis,
                         "ranges": [list(pair) for pair in item.shard.ranges]} for item in task.shards],
        }
        if metadata_digest(mappings[task_id]) != metadata_digest(expected_mapping):
            raise ValueError("Checkpoint optimizer task mapping differs from the saved source plan")
    for key, (marker, _, _) in entries.items():
        saved = state["parameters"][key]
        if optimizer_plan is not None and key in optimizer_plan.tasks_by_key:
            expected = ("tasks", tuple((task.id, task.math_plan.signature)
                                       for task in optimizer_plan.tasks_by_key[key]))
        else:
            config = OptimizerConfig(**saved["optimizer"])
            expected = get_optimizer(config).plan(marker[1].local_shape, config).signature
        # The original v1 snapshot reader accepts checkpoints predating the
        # optional per-parameter plan signature. Later schemas require it.
        if "optimizer_plan_signature" not in saved and expected_version == 1:
            continue
        if metadata_digest(saved.get("optimizer_plan_signature")) != metadata_digest(expected):
            raise ValueError("Checkpoint source parameter optimizer plan signature differs from its layout")


def plan_store_reshard(
    source_records: Sequence[Mapping[str, Any]], target: Any,
    target_descriptors: Sequence[Mapping[str, Any]],
) -> StoreReshardPlan:
    """Relocate saved state into a target's existing allocation, without writes.

    Every source tensor is represented by a TensorReference. The caller must
    validate all returned replica checks before materializing and applying the
    target. This function performs no tensor reads or distributed collectives.
    """
    source_parameters, source_units, source_ranks = _catalogue(
        [record["descriptor"] for record in source_records])
    target_parameters, target_units, target_ranks = _catalogue(target_descriptors)
    if source_parameters.keys() != target_parameters.keys():
        raise ValueError("Resharding phase one requires unchanged global parameters and TP/EP shard regions")
    _check_partitions(source_parameters)
    if source_parameters != target_parameters:
        raise ValueError("Resharding cannot change parameter dtype, optimizer mathematics, device type or gradient precision")
    if metadata_digest(source_units) != metadata_digest(target_units):
        raise ValueError("Resharding cannot change optimizer mathematics or whole/head unit definitions")
    source_tasks, source_partition = _task_catalogue(source_ranks, source_units)
    target_tasks, target_partition = _task_catalogue(target_ranks, target_units)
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
            source_plans[digest] = _saved_optimizer_plan(raw_plan)
        _source_snapshot_schema(state, descriptor, entries, source_plans[digest])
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
            marker = (mapping["logical_unit"], _unit_region(unit, mapping))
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
        saved = selected_tasks[mapping["logical_unit"], _unit_region(unit, mapping)]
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
                template["optimizer_tasks"][task_id] = selected_tasks[identity, _unit_region(target_units[identity], mapping)]
    return StoreReshardPlan(template, tuple(checks))


__all__ = ("TensorRegion", "ReplicaCheck", "StoreReshardPlan", "plan_store_reshard")

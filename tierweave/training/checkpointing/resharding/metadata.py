"""Index checkpoint identities and validate declared source layouts.

Symbol index:
    parameter_region          Decode global parameter shard coordinates.
    optimizer_unit_region     Decode whole-matrix or independent-unit coordinates.
    catalogue_stores          Index parameter semantics and per-rank storage maps.
    catalogue_tasks           Index optimizer tasks and their unit partitions.
    checkpoint_backings       Validate saved compute-weight identities, versions and storage references.
    validate_partitions       Require complete, nonoverlapping shard coverage.
    saved_optimizer_plan      Rebuild source optimizer plans from saved metadata.
    validate_source_snapshot  Check saved signatures against their source layout.

These helpers inspect descriptors and snapshot metadata only. Tensor reads,
replica selection and live-store restoration belong to other modules.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import Any, Mapping, Sequence

from ....core.parameter_sharding import ParameterShard
from ....core.communication import GroupSpec
from ...optimizers.config import OptimizerConfig
from ...optimizers.distributed import (
    DistributedOptimizerPlan, DistributedOptimizerTask, OptimizerMicroGroup,
    OptimizerParameterShard, OptimizerTaskShard,
)
from ...optimizers.units import OptimizerUnitLayout
from ...optimizers.registry import get_optimizer
from ...optimizers.runtime import RuntimeOptimizerConfig
from ...state.layout import BucketLayout, ParameterRegion
from ...state.sliced import HybridShardGroups, plan_sliced_transfers, validate_sharded_buckets
from ...state.snapshots import direct_optimizer_signature, validate_sharded_fields
from ..contracts import metadata_digest
from ..tensor_references import TensorReference
from .contracts import ReplicaCheck, TensorRegion


def parameter_region(value: Mapping[str, Any]) -> TensorRegion:
    if value.get("identity_scope") != "global":
        raise ValueError("Resharding requires explicitly declared global parameter identities")
    return TensorRegion(tuple(value["global_shape"]), value["axis"],
                        tuple(tuple(pair) for pair in value["ranges"]))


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


def _parameter_definitions(parameters):
    # A rank may host several uneven shards of the same logical parameter.
    # Direct optimizers describe local mathematical shapes in the descriptor.
    groups = {}
    for record in parameters:
        shape = tuple(record["optimizer"]["math_shape"]) if "optimizer" in record else None
        groups.setdefault(shape, []).append(record)
    return {(name, shape): record for shape, records in groups.items()
            for name, record in _unique(records, "id", "parameter").items()}


def catalogue_stores(descriptors: Sequence[Mapping[str, Any]]) -> tuple[dict, dict, dict]:
    parameters, units, ranks = {}, {}, {}
    for descriptor in descriptors:
        if descriptor.get("kind") != "tierweave.parameter_store" or descriptor.get("version") != 1:
            raise ValueError("Unsupported parameter-store resharding descriptor")
        logical, layout = descriptor["logical"], descriptor["layout"]
        rank = layout["rank"]
        if type(rank) is not int or rank < 0 or rank in ranks:
            raise ValueError("Checkpoint store descriptors require unique nonnegative ranks")
        definitions = _parameter_definitions(logical["parameters"])
        by_key = _unique(layout["parameters"], "store_key", "store key")
        if len(by_key) != len(layout["parameters"]):
            raise ValueError("Checkpoint descriptor repeats a local store key")
        entries, used_definitions = {}, set()
        for key, mapping in by_key.items():
            identity = mapping["logical"]["id"]
            region = parameter_region(mapping["logical"])
            candidates = [key for key in ((identity, region.local_shape), (identity, None)) if key in definitions]
            if len(candidates) != 1:
                raise ValueError("Checkpoint logical parameter geometry differs from its storage mapping")
            definition = definitions[candidates[0]]
            used_definitions.add(candidates[0])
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
        if used_definitions != definitions.keys():
            raise ValueError("Checkpoint logical parameters and storage mappings differ")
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
    validate_partitions(parameters)
    return parameters, units, ranks


def validate_partitions(parameters: Mapping[tuple[str, TensorRegion], Any]) -> None:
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
            raise ValueError(f"Checkpoint parameter {identity!r} has missing TP/EP shard regions")


def _hybrid_groups(slices):
    if "hybrid_groups" not in slices:
        return None
    try:
        return {name: HybridShardGroups(
                    shards=tuple(GroupSpec(**row) for row in grid["shards"]),
                    replicas=tuple(GroupSpec(**column) for column in grid["replicas"]))
                for name, grid in slices["hybrid_groups"].items()}
    except (AttributeError, KeyError, TypeError) as error:
        raise ValueError("Invalid checkpoint hybrid group declaration") from error


def sliced_layouts(ranks):
    """Reconstruct the rank cuts from the ordered, unpadded parameters on each side."""
    layouts = {rank: descriptor["layout"] for rank, (_, _, descriptor) in ranks.items()
               if "optimizer_slices" in descriptor["layout"]}
    if not layouts:
        return {}
    first = next(iter(layouts.values()))
    plan = first["plan"]
    if layouts.keys() != ranks.keys() or not plan or not plan["buckets"]:
        raise ValueError("Checkpoint sliced layout is missing participants or buckets")
    # Rebuild the cuts from bucket geometry rather than trusting the saved
    # per-rank bounds. A VPP rank can host several transfers on the same DP group.
    groups = tuple(GroupSpec(**group) for group in plan["groups"])
    buckets = tuple(BucketLayout(**{**bucket, "regions": tuple(
        ParameterRegion(**part) for part in bucket["regions"])}) for bucket in plan["buckets"])
    order = [key for bucket in buckets for key in bucket.keys]
    if (plan.get("optimizer_plan") is not None or plan.get("shards") or order != plan["parameter_order"]
            or len(set(order)) != len(order) or len({group.name for group in groups}) != len(groups)):
        raise ValueError("Checkpoint sliced layout requires direct updates and unique ordered keys")
    # Unit boundaries are logical. Rebuild them from the optimizer declaration,
    # independently of the temporary compute host and the saved field intervals.
    state_names, unit_layouts = {}, {}
    for entries, _, _ in ranks.values():
        for key, (marker, definition, _) in entries.items():
            if key in state_names:
                continue
            optimizer = definition.get("optimizer", {})
            if optimizer.get("config", {}).get("kind") not in {"adamw", "muon"}:
                raise ValueError(f"Unsupported sliced optimizer for {key!r}")
            config = _optimizer_config(optimizer["config"])
            math = get_optimizer(config).plan(marker[1].local_shape, config)
            if (optimizer["recipe"] != math.recipe
                    or tuple(item["name"] for item in optimizer["states"]) != math.state_names):
                raise ValueError(f"Checkpoint sliced optimizer recipe changed for {key!r}")
            state_names[key] = math.state_names
            if "unit_layout" in optimizer:
                unit_layouts[key] = OptimizerUnitLayout(**optimizer["unit_layout"])
    partition = first["optimizer_slices"].get("weight_partition", "replicated")
    if partition == "sharded":
        packed = bool(plan.get("parameter_layouts")) or any(layout.get("packs") for layout in layouts.values())
        validate_sharded_buckets(buckets, packed=packed)
    sliced = plan_sliced_transfers(buckets, groups, state_names=state_names, unit_layouts=unit_layouts,
                                   weight_partition=partition, hybrid_groups=_hybrid_groups(first["optimizer_slices"]))
    if set(sliced.ranks) != ranks.keys():
        raise ValueError("Checkpoint sliced layout differs from its participants")
    fields, buffers = plan["buffers"], sliced.persistent_buffers
    if partition != "sharded":
        fields = [buffer for buffer in fields if buffer["kind"] in {"master", "state"}]
        buffers = sliced.buffers
    expected_fields = [asdict(buffer) for rank in sliced.ranks for buffer in buffers(rank)]
    if metadata_digest(fields) != metadata_digest(expected_fields):
        raise ValueError("Checkpoint sliced optimizer buffers differ from the planned fields")
    declared = {region.key: (region.shape, bucket.owner_rank) for bucket in buckets for region in bucket.regions}
    markers, result = {}, {}
    for rank, layout in layouts.items():
        entries = ranks[rank][0]
        expected = sliced.optimizer_slices(rank)
        if layout["plan"] != plan or entries.keys() != expected["regions"].keys():
            raise ValueError("Checkpoint sliced replicas disagree on layout or stage-local keys")
        if plan.get("rank_stages") and any(
                part.stage not in plan["rank_stages"].get(str(rank), ()) for part in sliced.for_rank(rank)):
            raise ValueError("Checkpoint sliced transfer is not hosted on its declared stage")
        if metadata_digest(layout["optimizer_slices"]) != metadata_digest(expected):
            raise ValueError("Checkpoint sliced regions differ from the complete, unpadded rank partition")
        for key, (marker, definition, mapping) in entries.items():
            if (markers.setdefault(key, marker) != marker
                    or (marker[1].local_shape, mapping["owner_rank"]) != declared[key]):
                raise ValueError("Checkpoint sliced replicas disagree on parameter identities or placement")
            present = expected["regions"][key] is not None
            names = set(state_names[key]) if present else set()
            if mapping["master_present"] is not present or set(mapping["local_state_names"]) != names:
                raise ValueError(f"Checkpoint sliced field ownership differs for {key!r}")
        result[rank] = expected
    if len(set(markers.values())) != len(order):
        raise ValueError("Checkpoint sliced layout must identify each parameter region once")
    return result


def checked_tensor(value, *, rank, shape, dtype, label):
    if (not isinstance(value, TensorReference) or value.rank != rank
            or value.shape != shape or value.dtype != dtype):
        raise ValueError(f"Checkpoint {label} tensor shape, dtype or source rank differs from its descriptor")
    return value


def checkpoint_backings(rank_records, ranks, *, step=None):
    """Validate backing payloads once and retain every candidate for each logical region."""
    groups, dtypes = {}, {}
    for rank, record in rank_records:
        state = record["state"]
        entries = ranks[rank][0]
        if (record["descriptor"]["layout"]["rank"] != rank or type(state["rank"]) is not int or state["rank"] != rank
                or type(state["format_version"]) is not int or state["format_version"] not in (1, 2, 3, 4, 5)
                or set(state["parameters"]) != set(entries)):
            raise ValueError("Checkpoint weight keys, format or rank differ from the saved descriptor")
        for key, (marker, definition, _) in entries.items():
            name, region = marker
            saved = state["parameters"][key]
            dtype = dtypes.setdefault(name, definition["dtype"])
            if (dtype != definition["dtype"] or type(saved["version"]) is not int or saved["version"] < 0
                    or (step is not None and saved["version"] != step)):
                raise ValueError(f"Checkpoint compute weight {name!r} differs from its declared version or layout")
            if state["format_version"] == 5:
                if step is not None:
                    raise ValueError("For sharded weights, restore the training store and export its live weight source")
                if dtype != "float32":
                    raise ValueError("Sharded weights require FP32 master shards without a backing")
                continue
            ref = checked_tensor(saved["backing"], rank=rank, shape=region.local_shape, dtype=dtype, label="backing")
            groups.setdefault(marker, {})[ref] = key
    for marker, names in groups.items():
        yield marker, ReplicaCheck(("weight", marker[0]), marker[1], tuple(names)), names


def optimizer_unit_region(unit: Mapping[str, Any], mapping: Mapping[str, Any]) -> TensorRegion:
    shape = tuple(unit["math_shape"])
    ranges = mapping["unit_ranges"]
    if unit["unit_layout"] is None:
        if ranges is not None:
            raise ValueError("Whole-matrix optimizer state cannot declare head ranges")
        return TensorRegion(shape)
    if ranges is None:
        raise ValueError("Independent optimizer units need explicit global unit ranges")
    return TensorRegion(shape, 0, tuple(tuple(pair) for pair in ranges))


def catalogue_tasks(ranks: Mapping[int, Any], units: Mapping[str, Any]) -> tuple[dict, dict]:
    tasks, partitions = {}, {}
    for _, mappings, _ in ranks.values():
        for task_id, mapping in mappings.items():
            previous = tasks.setdefault(task_id, mapping)
            if metadata_digest(previous) != metadata_digest(mapping):
                raise ValueError("Checkpoint ranks disagree on optimizer task placement")
            identity = mapping["logical_unit"]
            region = optimizer_unit_region(units[identity], mapping)
            marker = (identity, region)
            signature = metadata_digest(mapping["state_shapes"])
            previous_signature = partitions.setdefault(marker, signature)
            if previous_signature != signature:
                raise ValueError("Checkpoint optimizer copies disagree on state shapes")
    if set(units) != {identity for identity, _ in partitions}:
        raise ValueError("Checkpoint optimizer units have missing tasks")
    validate_partitions(partitions)
    return tasks, partitions


def _optimizer_config(saved: Mapping[str, Any]) -> OptimizerConfig:
    """Rebuild the saved declaration without resolving its per-step controls."""
    config_type = RuntimeOptimizerConfig if "bindings" in saved else OptimizerConfig
    return config_type(**saved)


def saved_optimizer_plan(raw: Mapping[str, Any] | None) -> Any:
    """Rebuild saved physical signatures from their own declared source layout."""
    if raw is None:
        return None

    def group(value: Sequence[Any]) -> GroupSpec:
        return GroupSpec(value[0], value[1], tuple(value[2]))

    tasks = []
    for item in raw["tasks"]:
        config = _optimizer_config(item["optimizer"])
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


def validate_source_snapshot(state: Mapping[str, Any], descriptor: Mapping[str, Any], entries: Mapping[str, Any],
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
    slices = descriptor["layout"].get("optimizer_slices")
    if metadata_digest(state.get("optimizer_slices")) != metadata_digest(slices):
        raise ValueError("Checkpoint sliced optimizer geometry differs from its descriptor")
    expected_version = 4 if slices is not None else 3 if optimizer_plan is not None else (2 if ownership else 1)
    if slices is not None and slices.get("weight_partition") == "sharded":
        validate_sharded_fields(state)
        expected_version = 5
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
    for key, (marker, definition, _) in entries.items():
        saved = state["parameters"][key]
        if optimizer_plan is not None and key in optimizer_plan.tasks_by_key:
            expected = ("tasks", tuple((task.id, task.math_plan.signature)
                                       for task in optimizer_plan.tasks_by_key[key]))
        else:
            config = _optimizer_config(saved["optimizer"])
            unit = definition["optimizer"].get("unit_layout")
            expected = direct_optimizer_signature(config, marker[1].local_shape,
                                                   None if unit is None else OptimizerUnitLayout(**unit))
        # The original v1 snapshot reader accepts checkpoints predating the
        # optional per-parameter plan signature. Later schemas require it.
        if "optimizer_plan_signature" not in saved and expected_version == 1:
            continue
        if metadata_digest(saved.get("optimizer_plan_signature")) != metadata_digest(expected):
            raise ValueError("Checkpoint source parameter optimizer plan signature differs from its layout")


__all__ = ("parameter_region", "optimizer_unit_region", "catalogue_stores", "catalogue_tasks",
           "validate_partitions", "saved_optimizer_plan", "validate_source_snapshot", "sliced_layouts")

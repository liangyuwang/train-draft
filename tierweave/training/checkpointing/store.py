"""ParameterStore checkpoint adapter with separate logical and physical records.

Logical IDs name canonical parameters and mathematical optimizer units. Layout
records map those IDs to current store keys, task hosts, packs and arenas. The
payload retains the store's established snapshot schema. The reshard planner
translates source metadata into that schema before ordinary store validation.
Undeclared parameters explicitly have local identity and cannot be resharded.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from ...core.parameter_sharding import ParameterShard
from ..optimizers.registry import get_optimizer
from ..optimizers.runtime import logical_shape
from .contracts import StateDescriptor


def _json_values(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_values(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_values(item) for item in value]
    return value


def _coordinates(shard: ParameterShard) -> dict[str, Any]:
    return {"global_shape": list(shard.global_shape), "axis": shard.axis,
            "ranges": [list(region) for region in shard.ranges]}


def _optimizer(config: Any, shape: tuple[int, ...]) -> dict[str, Any]:
    algorithm = get_optimizer(config)
    plan = algorithm.plan(shape, config)
    return {"config": _json_values(asdict(config)), "recipe": plan.recipe,
            "math_shape": list(shape),
            "states": [{"name": state.name, "shape": list(state.shape), "dtype": state.dtype}
                       for state in plan.states]}


class ParameterStoreState:
    """Adapt one authoritative store; restore before constructing its engine.

    ``parameter_shards`` maps local store keys to explicitly named global
    ParameterShard declarations. Distributed optimizer bindings already carry
    these declarations and are reused automatically. This adapter neither guesses
    TP identity nor changes the store's state ownership or tensor allocations.
    """

    def __init__(self, store: Any, *, parameter_shards: Mapping[str, ParameterShard] | None = None,
                 replica_validation: str = "exact") -> None:
        if type(replica_validation) is not str or replica_validation not in {"exact", "off"}:
            raise ValueError("replica_validation must be 'exact' or 'off'")
        self.store = store
        self.replica_validation = replica_validation
        self.parameter_shards = dict(parameter_shards or {})
        if any(type(key) is not str or not isinstance(value, ParameterShard)
               for key, value in self.parameter_shards.items()):
            raise TypeError("Checkpoint parameter_shards must map store keys to ParameterShard values")
        if set(self.parameter_shards) - set(store.entries):
            raise ValueError("Checkpoint parameter_shards references an unknown store key")

    def descriptor(self) -> StateDescriptor:
        store = self.store
        optimizer_plan = store.optimizer_plan
        declared = ({} if optimizer_plan is None else
                    optimizer_plan.parameter_shards_by_rank.get(store.rank, {}))
        sliced = getattr(store, "sliced_plan", None)
        sharded = sliced is not None and sliced.weight_partition == "sharded"
        parameters, mappings, units = [], [], {}
        for key, entry in sorted(store.entries.items()):
            binding = declared.get(key)
            explicit = self.parameter_shards.get(key)
            if (sliced is not None and key in sliced.muon_keys
                    and explicit is not None and explicit.is_sharded):
                raise ValueError(f"TP-sharded Muon parameter {key!r} needs an optimizer task")
            if binding is not None:
                shard, logical_key = binding.shard, binding.logical_key
                if explicit is not None and (explicit.key != logical_key
                        or _coordinates(explicit) != _coordinates(shard)
                        or explicit.gradient_reduction != shard.gradient_reduction):
                    raise ValueError("Checkpoint parameter declaration differs from optimizer shard identity")
            elif explicit is not None:
                shard, logical_key = explicit, explicit.key
            else:
                shard, logical_key = None, key
            shape = logical_shape(entry)
            if shard is not None and shard.local_shape != shape:
                raise ValueError("Checkpoint parameter shard shape differs from the local tensor")
            coordinates = ({"local_shape": list(shape)} if shard is None else
                           {"global_shape": list(shard.global_shape)})
            identity = {"id": logical_key, "identity_scope": "local" if shard is None else "global",
                        **coordinates}
            dtype = entry.spec.dtype if sharded else str(entry.backing.dtype).removeprefix("torch.")
            parameter = {**identity, "dtype": dtype}
            tasks = () if optimizer_plan is None else optimizer_plan.tasks_by_key.get(key, ())
            if tasks:
                parameter["optimizer_unit"] = tasks[0].unit_key
            else:
                # The legacy local update optimizes this precise local tensor,
                # even if its parameter coordinates describe a global TP shard.
                parameter["optimizer"] = _optimizer(entry.spec.optimizer, shape)
                if sliced is not None and key in sliced.unit_layouts:
                    parameter["optimizer"]["unit_layout"] = asdict(sliced.unit_layouts[key])
            parameters.append(parameter)
            mappings.append({"store_key": key,
                "logical": identity if shard is None else {**identity, **_coordinates(shard)},
                "owner_rank": entry.spec.owner_rank,
                "gradient_reduction": None if shard is None else shard.gradient_reduction,
                "weight_residency": entry.spec.residency.value,
                "gradient_residency": entry.spec.gradient_residency,
                **({"gradient_reduction_device": "cpu"} if entry.spec.host_gradient_reduction else {}),
                "master_weight_residency": entry.spec.master_weight_residency,
                "optimizer_state_residency": entry.spec.optimizer_state_residency,
                "gradient_dtype": entry.spec.grad_storage_dtype,
                "master_present": entry.master is not None,
                "local_state_names": list(entry.optimizer_state)})
        task_mappings = []
        if optimizer_plan is not None:
            for task in optimizer_plan.tasks:
                global_shape = task.shards[0].shard.global_shape
                math_shape = (global_shape if task.unit_layout is None else
                              task.unit_layout.batch_shape(global_shape))
                unit = {"id": task.unit_key, "global_shape": list(global_shape),
                        "unit_layout": None if task.unit_layout is None else asdict(task.unit_layout),
                        **_optimizer(task.optimizer, math_shape)}
                previous = units.setdefault(task.unit_key, unit)
                if previous != unit:
                    raise ValueError("Checkpoint logical optimizer units disagree on their mathematics")
                # Local batches are described by canonical head/unit ranges;
                # the current host and leading batch length are layout details.
                unit_ranges = None
                if task.unit_layout is not None:
                    unit_ranges = ([[0, math_shape[0]]] if not task.local or not task.shards[0].shard.is_sharded else
                                   [[start // task.unit_layout.block_size, stop // task.unit_layout.block_size]
                                    for start, stop in task.shards[0].shard.ranges])
                task_mappings.append({"task_id": task.id, "logical_unit": task.unit_key,
                    "unit_ranges": unit_ranges, "host_rank": task.host_rank, "copy_index": task.copy_index,
                    "state_residency": task.state_residency,
                    "state_shapes": {item.name: list(item.shape) for item in task.math_plan.states},
                    "sources": [{"store_key": item.key, "owner_rank": item.owner_rank,
                                 "gradient_reduction": item.shard.gradient_reduction,
                                 **_coordinates(item.shard)} for item in task.shards]})
        parameters.sort(key=lambda value: value["id"])
        layout_plan = None
        if store.layout_plan is not None:
            raw = store.layout_plan.to_dict()
            # Resource estimates and timing measurements do not define tensor
            # identity or restore compatibility. Keep only allocated structure.
            layout_plan = {key: raw.get(key) for key in (
                "groups", "buckets", "shards", "buffers", "rank_stages", "rank_hosts",
                "hierarchies", "parameter_order", "parameter_layouts", "optimizer_plan")}
            if sliced is not None:
                # Buckets describe logical placement. Record the physical
                # fields actually allocated by each rank, including gradients.
                layout_plan["shards"] = []
                layout_plan["buffers"] = [] if sharded else [
                    buffer for buffer in raw["buffers"] if buffer["kind"] not in {"master", "state"}]
                buffers = sliced.persistent_buffers if sharded else sliced.buffers
                layout_plan["buffers"].extend(
                    asdict(buffer) for rank in sliced.ranks for buffer in buffers(rank))
        return StateDescriptor(kind="tierweave.parameter_store", version=1,
            logical={"parameters": parameters, "optimizer_units": [units[key] for key in sorted(units)]},
            layout=_json_values({"rank": store.rank, "device_type": store.device.type,
                **({"optimizer_slices": sliced.optimizer_slices(store.rank)} if sliced is not None else {}),
                "parameters": mappings, "optimizer_tasks": task_mappings, "plan": layout_plan,
                "packs": [pack.to_dict() for pack in store.parameter_layouts]}))

    def state_dict(self) -> dict[str, Any]:
        return self.store.state_dict()

    def estimate_snapshot_bytes(self) -> int:
        """Count exported tensor payloads before allocating their CPU copies."""
        with self.store.lock:
            size = 0
            for entry in self.store.entries.values():
                if entry.backing is not None:
                    size += entry.backing.numel() * entry.backing.element_size()
                if entry.master is not None:
                    size += entry.master.numel() * entry.master.element_size()
                size += sum(value.numel() * value.element_size() for value in entry.optimizer_state.values())
            size += sum(value.numel() * value.element_size()
                        for state in self.store.optimizer_unit_states.values() for value in state.states.values())
            return size

    def validate_state_dict(self, state: Any) -> None:
        self.store.validate_state_dict(state, collective=False, replica_validation=self.replica_validation)

    def validate_distributed_state_dict(self, state: Any) -> None:
        self.store.validate_state_dict(state, collective=True, replica_validation=self.replica_validation,
                                       parameter_shards=self.parameter_shards)

    def load_state_dict(self, state: Any) -> None:
        self.store.load_state_dict(state, replica_validation=self.replica_validation)

    def validate_checkpoint_step(self, step: int, state: Any) -> None:
        if type(step) is not int or step < 0:
            raise ValueError("Checkpoint step must be a nonnegative integer")
        if not isinstance(state, Mapping):
            raise ValueError("Checkpoint parameter store state must be a mapping")
        parameters, tasks = state.get("parameters"), state.get("optimizer_tasks", {})
        if not isinstance(parameters, Mapping) or not isinstance(tasks, Mapping):
            raise ValueError("Checkpoint parameter store records must be mappings")
        values = (*parameters.values(), *tasks.values())
        if any(not isinstance(item, Mapping) or type(item.get("version")) is not int
               or item["version"] != step for item in values):
            raise ValueError("Checkpoint store versions differ from the training step")


__all__ = ("ParameterStoreState",)

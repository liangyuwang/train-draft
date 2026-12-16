"""Drained, in-memory state snapshots and validated same-layout restoration.

This is the existing ParameterStore state_dict/load_state_dict boundary, not
a durable checkpoint writer or a resharding/resume system. Fingerprints are
also used during initialization to validate replicated optimizer state.
"""
from __future__ import annotations

from dataclasses import asdict
import ctypes
import hashlib
import json
from typing import Any, Mapping

from ...core.parameter_sharding import ParameterShard
from ...runtime.weights import Residency
from ..optimizers import get_optimizer
from ..optimizers.runtime import logical_shape


def _tensor_fingerprint(tensor: Any) -> tuple[Any, ...]:
    """Bounded host reads at setup, checkpoint or explicit diagnostic boundaries."""
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    size = value.numel() * value.element_size()
    for offset in range(0, size, 1 << 20):
        digest.update(ctypes.string_at(value.data_ptr() + offset, min(1 << 20, size - offset)))
    return tuple(value.shape), str(value.dtype), digest.hexdigest()


def _hybrid_signature(hybrid):
    return hashlib.sha256(json.dumps(hybrid.to_dict(), sort_keys=True).encode()).digest()


def hybrid_initialization(sliced, mesh, rank, specs, initial_values, owned):
    """Fingerprint only the coordinates that will become committed on this rank."""
    hybrid = sliced.transfers[0].hybrid
    if hybrid is None:
        return None
    if mesh is None:
        raise ValueError("Hybrid shard groups require a communicator during store setup")
    registered = {group.name: group for group in mesh.groups()}
    parent = sliced.transfers[0]
    if (parent.group not in registered or registered[parent.group].ranks != parent.ranks
            or len(parent.ranks) != mesh.world_size):
        raise ValueError("Hybrid sharding requires one full parent replica group in the mesh")
    if any(registered.get(g.name) != g for g in (*hybrid.shards, *hybrid.replicas)):
        raise ValueError("Hybrid shard and replica groups must match the registered mesh")
    recipe, values = hashlib.sha256(), hashlib.sha256()
    for key in sorted(specs):
        recipe.update(json.dumps([key, asdict(specs[key].optimizer)], sort_keys=True, allow_nan=False).encode())
        part = sliced.local_region(rank, key)
        if part is not None and hybrid.copies > 1:
            source = initial_values[key].reshape(-1).narrow(0, 0 if owned else part.start, part.numel)
            values.update(json.dumps([key, part.start, part.stop, _tensor_fingerprint(source.float())]).encode())
    return _hybrid_signature(hybrid), recipe.digest(), values.digest()


def direct_optimizer_signature(config, shape, unit_layout=None):
    """A head partition changes the math even when all physical field shapes match."""
    signature = get_optimizer(config).plan(shape, config).signature
    return signature if unit_layout is None else ("sliced_units", unit_layout.signature, signature)


def validate_sharded_fields(checkpoint: Mapping[str, Any]) -> None:
    """Use one exact v5 payload schema for in-place and changed-layout restores."""
    if (checkpoint.keys() != {"format_version", "rank", "optimizer_slices", "parameters"}
            or not isinstance(checkpoint["parameters"], Mapping)):
        raise ValueError("Invalid sharded checkpoint fields")
    for key, saved in checkpoint["parameters"].items():
        if (not isinstance(saved, Mapping)
                or saved.keys() != {"owner_rank", "optimizer", "optimizer_plan_signature", "version",
                                    "optimizer_step", "backing", "master", "optimizer_state"}
                or type(saved["owner_rank"]) is not int or saved["backing"] is not None):
            raise ValueError(f"Invalid sharded checkpoint fields for {key}")


class _StateSnapshots:
    """Private implementation fragment sharing the authoritative store state."""

    def _checkpoint_optimizer_ownership(self) -> dict[str, Any]:
        """Global state-copy identities for local parameters, without native handles."""
        return {
            key: (bucket.owner_rank, tuple(
                (item.group.name, item.group.kind, item.group.ranks, item.owner_rank)
                for item in bucket.optimizer_owners))
            for bucket in self.buckets.values() if bucket.optimizer_owners for key in bucket.keys
        }

    def _snapshot_format(self, ownership: Mapping[str, Any]) -> int:
        if self.sliced_plan is not None:
            return 5 if self.weight_partition == "sharded" else 4
        return 3 if self.optimizer_plan is not None else (2 if ownership else 1)

    def _parameter_optimizer_signature(self, key: str) -> Any:
        entry = self.entries[key]
        if key in self.optimizer_task_keys:
            return ("tasks", tuple((task.id, task.math_plan.signature)
                                   for task in self.optimizer_plan.tasks_by_key[key]))
        sliced = self.sliced_plan
        layout = None if sliced is None else sliced.unit_layouts.get(key)
        return direct_optimizer_signature(entry.spec.optimizer, logical_shape(entry), layout)

    def _checkpoint_task_states(self) -> dict[str, Any]:
        return {
            task_id: {"version": state.version, "optimizer_step": state.optimizer_step,
                      "states": {name: value.detach().to(device="cpu", copy=True)
                                 for name, value in state.states.items()}}
            for task_id, state in self.optimizer_unit_states.items()
        }

    def _validate_task_checkpoint(self, checkpoint: Mapping[str, Any]) -> None:
        import torch

        expected = None if self.optimizer_plan is None else self.optimizer_plan.signature
        if checkpoint.get("optimizer_task_plan") != expected:
            raise ValueError("Checkpoint optimizer task topology or recipe changed")
        saved_tasks = checkpoint.get("optimizer_tasks", {})
        if not isinstance(saved_tasks, Mapping) or set(saved_tasks) != set(self.optimizer_unit_states):
            raise ValueError("Checkpoint optimizer task host ownership changed")
        parameters = checkpoint.get("parameters", {})
        for task_id, state in self.optimizer_unit_states.items():
            saved = saved_tasks[task_id]
            if not isinstance(saved, Mapping):
                raise ValueError("Checkpoint optimizer task state must be a mapping")
            for field in ("version", "optimizer_step"):
                if type(saved.get(field)) is not int or saved[field] < 0:
                    raise ValueError("Checkpoint optimizer task versions/steps must be nonnegative integers")
            values = saved.get("states", {})
            if not isinstance(values, Mapping) or set(values) != set(state.states):
                raise ValueError("Checkpoint optimizer task state schema changed")
            for name, target in state.states.items():
                source = values[name]
                if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                        or source.shape != target.shape or source.dtype != target.dtype
                        or source.layout != target.layout):
                    raise ValueError("Checkpoint optimizer task tensor shape, dtype, device, or layout mismatch")
            for shard in state.task.shards:
                if shard.key in parameters and parameters[shard.key]["version"] != saved["version"]:
                    raise ValueError("Checkpoint task and shard versions disagree")
                if shard.owner_rank == self.rank and parameters[shard.key]["optimizer_step"] != saved["optimizer_step"]:
                    raise ValueError("Checkpoint task and local master optimizer steps disagree")

    def state_dict(self) -> dict[str, Any]:
        """CPU checkpoint at a drained step boundary.

        Device-resident authoritative components are copied synchronously to
        CPU here. Training must already be drained before checkpointing starts.
        """
        with self.lock:
            self.weights.require_drained()
            self._validate_storage_bindings()
            self._require_optimizer_tasks_drained()
            if any(
                entry.weight.pending_version is not None
                or (entry.gpu_version if entry.spec.residency is Residency.RESIDENT
                    else entry.weight.backing_version) != entry.version
                or (entry.master is not None and entry.master_version != entry.version)
                for entry in self.entries.values()
            ):
                raise RuntimeError("Checkpoint cannot contain an uncommitted weight publication")
            ownership = self._checkpoint_optimizer_ownership()
            sliced = self.sliced_plan
            if sliced is not None and any(
                entry.version != self._sliced_version or type(entry.optimizer_step) is not int
                or not 0 <= entry.optimizer_step <= (entry.version if entry.master is not None else 0)
                for entry in self.entries.values()
            ):
                raise RuntimeError("Cannot checkpoint inconsistent sliced optimizer epochs")
            if self.optimizer_plan is not None:
                for state in self.optimizer_unit_states.values():
                    for shard in state.task.shards:
                        if shard.key not in self.entries:
                            continue
                        entry = self.entries[shard.key]
                        if (entry.version != state.version or
                                (shard.owner_rank == self.rank and entry.optimizer_step != state.optimizer_step)):
                            raise RuntimeError("Checkpoint optimizer task state has an unpublished training version")
            # The committed sharded weight is already stored as the master.
            # Only replicas have a full host mirror to refresh here.
            sharded = self.weight_partition == "sharded"
            if not sharded:
                self.weights.materialize_backing()
            return {
                "format_version": self._snapshot_format(ownership),
                **({"optimizer_slices": sliced.optimizer_slices(self.rank)} if sliced is not None else {}),
                **({"optimizer_ownership": ownership} if ownership else {}),
                **({"optimizer_task_plan": self.optimizer_plan.signature,
                    "optimizer_tasks": self._checkpoint_task_states()} if self.optimizer_plan is not None else {}),
                "rank": self.rank,
                "parameters": {
                    key: {
                        "owner_rank": entry.spec.owner_rank,
                        "optimizer": asdict(entry.spec.optimizer),
                        "optimizer_plan_signature": self._parameter_optimizer_signature(key),
                        "version": entry.version,
                        "optimizer_step": entry.optimizer_step,
                        "backing": None if sharded else entry.backing.detach().to(device="cpu", copy=True),
                        "master": entry.master.detach().to(device="cpu", copy=True) if entry.master is not None else None,
                        "optimizer_state": {name: value.detach().to(device="cpu", copy=True)
                                            for name, value in entry.optimizer_state.items()},
                    }
                    for key, entry in self.entries.items()
                },
            }

    def _checkpoint_uses_collectives(self) -> bool:
        if self._checkpoint_replicas and self._communicator is None:
            raise ValueError("Collective replica validation requires communicator= during from_plan setup")
        return (self._communicator is not None and self.layout_plan is not None
                and (bool(self.layout_plan.hierarchies) or bool(self._checkpoint_replicas)
                     or self.optimizer_plan is not None))

    def check_replicas(self) -> None:
        """Check live replica values at an explicit drained boundary on all ranks.

        This diagnostic captures CPU snapshots and exchanges fingerprints. It
        neither synchronizes numerical state nor changes checkpoint policy.
        """
        with self.lock:
            collective = self._checkpoint_uses_collectives()
            snapshot, failure = None, None
            try:
                snapshot = self.state_dict()
            except Exception as error:
                failure = error
            if collective:
                failures = self._communicator.groups.exchange_cpu_metadata(
                    None if failure is None else f"{type(failure).__name__}: {failure}")
                if any(value is not None for value in failures):
                    raise ValueError("Replica snapshot capture failed: " + "; ".join(
                        value for value in failures if value is not None)) from failure
            elif failure is not None:
                raise failure
            self._validated_snapshot(snapshot, collective=True)

    def validate_state_dict(self, checkpoint: Mapping[str, Any], *, collective: bool = False,
                            replica_validation: str = "exact",
                            parameter_shards: Mapping[str, ParameterShard] | None = None) -> None:
        """Check a drained snapshot without changing tensors, counters or RNG.

        The default is rank-local and performs no communication. A checkpoint
        coordinator can first agree that every provider passed local validation,
        then call with ``collective=True`` on all ranks to validate replicated
        weights, optimizer copies and task epochs before restoring any provider.
        ``replica_validation="off"`` skips only cross-replica tensor-value
        comparisons; structure and integer epochs still require agreement.
        """
        if type(collective) is not bool:
            raise TypeError("collective must be a bool")
        with self.lock:
            self._validated_snapshot(checkpoint, collective=collective, parameter_shards=parameter_shards,
                                     replica_validation=replica_validation)

    def _validated_snapshot(
        self, snapshot: Mapping[str, Any], *, collective: bool,
        replica_validation: str = "exact", parameter_shards: Mapping[str, ParameterShard] | None = None,
    ) -> Mapping[str, Any]:
        """Validate snapshot schema and replica agreement without restoring it."""
        parameters, failure, fingerprints, optimizer_records, policy = {}, None, {}, {}, None
        # Full backings and matching shard columns require separate checks.
        replicas = {} if self.weight_partition == "sharded" else self._checkpoint_replicas
        sliced = self.sliced_plan
        plan_signature = None
        collective = collective and self._checkpoint_uses_collectives()
        try:
            if type(replica_validation) is not str or replica_validation not in {"exact", "off"}:
                raise ValueError("replica_validation must be 'exact' or 'off'")
            policy = replica_validation
            parameters = self._validate_checkpoint(snapshot)
            plan_signature = snapshot.get("optimizer_task_plan")
            if collective and sliced is not None:
                # The physical plan is global. Optimizer settings are local
                # to a transfer and can differ across PP stages.
                hybrid = sliced.transfers[0].hybrid
                topology = None if hybrid is None else _hybrid_signature(hybrid)
                plan_signature = ("sliced", sliced.weight_partition, self.layout_plan.signature, topology)
                if hybrid is not None and hybrid.copies > 1 and replica_validation == "exact":
                    for key, saved in parameters.items():
                        if saved["master"] is not None:
                            fingerprints[key] = (_tensor_fingerprint(saved["master"]), tuple(
                                (name, _tensor_fingerprint(value))
                                for name, value in sorted(saved["optimizer_state"].items())))
                for transfer in sliced.for_rank(self.rank):
                    # Equal local shapes do not identify the same TP ranges.
                    fields = [(key, parameters[key]["optimizer_plan_signature"], parameters[key]["optimizer"],
                               asdict(parameter_shards[key]) if parameter_shards and key in parameter_shards else None)
                              for bucket in transfer.buckets for key in bucket.keys]
                    encoded = json.dumps(fields, sort_keys=True).encode()
                    # The first key is unique even when a single stage and
                    # group has a separate transfer for each weight.
                    optimizer_records[transfer.buckets[0].keys[0]] = hashlib.sha256(encoded).digest()
            for task_id, saved in (snapshot.get("optimizer_tasks", {}).items() if collective else ()):
                optimizer_records[task_id] = (saved["version"], saved["optimizer_step"], tuple(
                    (name, _tensor_fingerprint(value)) for name, value in sorted(saved["states"].items()))
                    if replica_validation == "exact" else None)
            if collective and replicas and replica_validation == "exact":
                for bucket in self.buckets.values():
                    if bucket.group not in replicas:
                        continue
                    for key in bucket.keys:
                        saved = parameters[key]
                        owner_state = None if len(bucket.owner_ranks) == 1 or saved["master"] is None else (
                            _tensor_fingerprint(saved["master"]),
                            tuple((name, _tensor_fingerprint(value))
                                  for name, value in sorted(saved["optimizer_state"].items())),
                        )
                        fingerprints[key] = _tensor_fingerprint(saved["backing"]), owner_state
        except Exception as error:
            failure = error
        if collective:
            packet = (None if failure is None else f"{type(failure).__name__}: {failure}",
                      {key: saved["version"] for key, saved in parameters.items()}, fingerprints,
                      optimizer_records, {key: saved["optimizer_step"] for key, saved in parameters.items()},
                      plan_signature, policy)
            # Coordinated snapshot validation: propagate local failures before
            # comparing replicas or allowing a caller to restore shared bytes.
            packets = self._communicator.groups.exchange_cpu_metadata(packet)
            failures = [packet[0] for packet in packets if packet[0] is not None]
            if failures:
                raise ValueError("Distributed snapshot validation failed: " + "; ".join(failures)) from failure
            if any(packet[6] != packets[0][6] for packet in packets[1:]):
                raise ValueError("Snapshot replica validation policies disagree across ranks")
            if any(packet[5] != packets[0][5] for packet in packets[1:]):
                if sliced is not None:
                    raise ValueError("Snapshot sliced optimizer plans disagree across ranks")
                raise ValueError("Snapshot optimizer task plans disagree across ranks")
            versions = {}
            for _, saved_versions, _, _, _, _, _ in packets:
                for key, version in saved_versions.items():
                    if versions.setdefault(key, version) != version:
                        raise ValueError("Snapshot replicas disagree on parameter versions")
            if sliced is not None:
                if len(set(versions.values())) != 1:
                    raise ValueError("Snapshot sliced optimizer versions disagree across pipeline stages")
                for transfer in sliced.transfers:
                    marker = transfer.buckets[0].keys[0]
                    recipes = [packets[rank][3].get(marker) for rank in transfer.ranks]
                    if recipes[0] is None or any(recipe != recipes[0] for recipe in recipes[1:]):
                        raise ValueError(f"Snapshot shard coordinates or sliced optimizer recipes disagree for {marker}")
                if hybrid is not None and hybrid.copies > 1 and replica_validation == "exact":
                    for group in hybrid.replicas:
                        first = packets[group.ranks[0]][2]
                        for rank in group.ranks[1:]:
                            if packets[rank][2] != first:
                                raise ValueError(f"Sharded optimizer replicas disagree in {group.name!r}")
                steps_by_key = {}
                for rank in sliced.ranks:
                    for part in sliced.slices(rank):
                        step = packets[rank][4][part.key]
                        if steps_by_key.setdefault(part.key, step) != step:
                            raise ValueError(f"Snapshot sliced optimizer steps disagree for {part.key}")
            if replicas:
                for bucket in self.layout_plan.buckets:
                    if bucket.group not in replicas:
                        continue
                    for key in bucket.keys:
                        if sliced is None:
                            steps = [packets[rank][4][key] for rank in bucket.owner_ranks]
                            if any(value != steps[0] for value in steps[1:]):
                                raise ValueError(f"Snapshot optimizer steps disagree for {key}")
                        if replica_validation == "off":
                            continue
                        backings = [packets[rank][2][key][0] for rank in replicas[bucket.group]]
                        if any(value != backings[0] for value in backings[1:]):
                            raise ValueError(f"Snapshot replicas disagree on parameter backing for {key}")
                        if sliced is not None:
                            continue
                        states = [packets[rank][2][key][1] for rank in bucket.owner_ranks]
                        if any(value != states[0] for value in states[1:]):
                            raise ValueError(f"Snapshot optimizer state replicas disagree for {key}")
            if self.optimizer_plan is not None:
                copies = {}
                for task in self.optimizer_plan.tasks:
                    record = packets[task.host_rank][3].get(task.id)
                    if record is None:
                        raise ValueError("Snapshot is missing an optimizer task host state")
                    for shard in task.shards:
                        if (packets[shard.owner_rank][1][shard.key] != record[0]
                                or packets[shard.owner_rank][4][shard.key] != record[1]):
                            raise ValueError("Snapshot optimizer task and shard epochs disagree")
                    previous = copies.setdefault(task.replica_key, record)
                    if previous != record:
                        raise ValueError("Snapshot optimizer task replicas disagree")
        elif failure is not None:
            raise failure
        return parameters

    def load_state_dict(self, checkpoint: Mapping[str, Any], *, replica_validation: str = "exact") -> None:
        """Restore on a drained runtime; sharding topology must match.

        This explicit initialization/checkpoint boundary may perform blocking
        CPU-to-device copies. Resharding belongs to a checkpoint adapter and is
        never guessed from rank numbers. With a CPU hierarchy or replicated
        parameters, all world ranks restore collectively. Validation precedes
        writes and shared writes finish before any rank reuses a gradient epoch.
        Replicated optimizer layouts use schema v2 with explicit shard
        memberships and owner identities.
        Distributed optimizer tasks use v3, including full host states and the
        exact task/transport plan. Sliced optimizer fields use v4 with valid
        key-local intervals. Sharded weights use v5 with the master as their
        sole weight payload. Legacy layouts retain the v1 schema.
        ``replica_validation="off"`` permits different replica tensor values
        while retaining all structure, version and optimizer-step checks.
        """
        import torch

        with self.lock, torch.no_grad():
            parameters = self._validated_snapshot(checkpoint, collective=True,
                                                  replica_validation=replica_validation)
            sharded = self.weight_partition == "sharded"
            if not sharded:
                self.weights.restore_many({
                    key: (saved["backing"], saved["version"]) for key, saved in parameters.items()
                    if key not in self._gradient_arenas
                })
            for key in self._gradient_arenas:
                if self.layout_plan.region(key, "backing")[0].cpu_location(self.rank) == self.rank:
                    self.entries[key].backing.copy_(parameters[key]["backing"])
            for key, entry in self.entries.items():
                saved = parameters[key]
                if entry.master is not None:
                    entry.master.copy_(saved["master"])
                for name, tensor in entry.optimizer_state.items():
                    tensor.copy_(saved["optimizer_state"][name])
                if sharded:
                    entry.version = entry.gpu_version = saved["version"]
                entry.master_version = (0 if self.sliced_plan is not None and entry.master is None
                                        else saved["version"])
                entry.optimizer_step = saved["optimizer_step"]
                if key not in self._gradient_arenas:
                    entry.gradient.zero_()
                if self.sliced_plan is None and key in self._owner_reduced_gradients:
                    self._owner_reduced_gradients[key].zero_()
            if self.sliced_plan is not None:
                self._sliced_version = next(iter(parameters.values()))["version"]
            for task_id, state in self.optimizer_unit_states.items():
                saved = checkpoint["optimizer_tasks"][task_id]
                for name, target in state.states.items():
                    target.copy_(saved["states"][name])
                state.version = saved["version"]
                state.optimizer_step = saved["optimizer_step"]
            for arena in {id(value): value for value in self._gradient_arenas.values()}.values():
                with arena.lock():
                    # Restore runs after all producers retire; the barrier below
                    # keeps every participant's reset ahead of new contributions.
                    arena.tensor.zero_()
                    arena.write_version(-1)
            self._gradient_version = -1
            # Only shared CPU arenas require a visibility fence. For private
            # copies a peer may already be reporting a failed restore.
            if self._checkpoint_uses_collectives() and self.layout_plan.hierarchies:
                self._communicator.groups.cpu_world_barrier()
            for key in self._gradient_arenas:
                entry = self.entries[key]
                version = parameters[key]["version"]
                entry.weight.version = entry.weight.backing_version = version
                entry.weight.pending_version = None
                entry.weight._publication = None
                if entry.spec.residency is Residency.RESIDENT:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.gpu_version = version

    def _validate_checkpoint(self, checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
        import torch

        self.weights.require_drained()
        self._validate_storage_bindings()
        self._require_optimizer_tasks_drained()
        if not isinstance(checkpoint, Mapping):
            raise ValueError("Checkpoint parameter store state must be a mapping")
        ownership = self._checkpoint_optimizer_ownership()
        if (checkpoint.get("format_version") != self._snapshot_format(ownership)
                or checkpoint.get("rank") != self.rank):
            raise ValueError("Checkpoint format or rank does not match")
        sliced = self.sliced_plan
        sharded = self.weight_partition == "sharded"
        if sharded:
            validate_sharded_fields(checkpoint)
        if sliced is not None or "optimizer_slices" in checkpoint:
            # JSON distinguishes booleans and floating point values from
            # integer coordinates, unlike ordinary Python sequence equality.
            if (sliced is None or type(checkpoint.get("rank")) is not int
                    or type(checkpoint.get("format_version")) is not int
                    or json.dumps(checkpoint.get("optimizer_slices"), sort_keys=True)
                    != json.dumps(sliced.optimizer_slices(self.rank), sort_keys=True)):
                raise ValueError("Checkpoint sliced optimizer geometry changed")
        if checkpoint.get("optimizer_ownership", {}) != ownership:
            raise ValueError("Checkpoint optimizer shard groups or owners changed")
        parameters = checkpoint.get("parameters", {})
        if not isinstance(parameters, Mapping) or set(parameters) != set(self.entries):
            raise ValueError("Checkpoint parameter identities do not match")
        # Validate everything before changing any authoritative state.
        for key, entry in self.entries.items():
            saved = parameters[key]
            if sliced is not None and (not isinstance(saved, Mapping)
                                       or type(saved.get("owner_rank")) is not int
                                       or not isinstance(saved.get("optimizer_state"), Mapping)):
                raise ValueError(f"Invalid sliced optimizer record for {key}")
            if saved["owner_rank"] != entry.spec.owner_rank:
                raise ValueError(f"Optimizer ownership changed for {key}")
            if saved["optimizer"] != asdict(entry.spec.optimizer):
                raise ValueError(f"Optimizer configuration changed for {key}")
            # Older v1 checkpoints have no phase metadata. New checkpoints
            # also reject changed algorithm recipes or state/phase layouts.
            if ((sliced is not None or "optimizer_plan_signature" in saved) and saved.get("optimizer_plan_signature")
                    != self._parameter_optimizer_signature(key)):
                raise ValueError(f"Optimizer implementation plan changed for {key}")
            if (isinstance(saved["version"], bool) or not isinstance(saved["version"], int)
                    or saved["version"] < 0):
                raise ValueError("Checkpoint versions must be nonnegative integers")
            if (isinstance(saved["optimizer_step"], bool) or not isinstance(saved["optimizer_step"], int)
                    or saved["optimizer_step"] < 0):
                raise ValueError("Optimizer steps must be nonnegative integers")
            if sliced is not None and saved["optimizer_step"] > (saved["version"] if entry.master is not None else 0):
                raise ValueError(f"Invalid sliced optimizer step for {key}")
            tensors = [] if sharded else [(saved["backing"], entry.backing)]
            if (saved["master"] is None) != (entry.master is None):
                raise ValueError(f"Master state ownership mismatch for {key}")
            if entry.master is not None:
                tensors.append((saved["master"], entry.master))
            if set(saved["optimizer_state"]) != set(entry.optimizer_state):
                raise ValueError(f"Optimizer state names differ for {key}")
            tensors.extend((saved["optimizer_state"][name], tensor) for name, tensor in entry.optimizer_state.items())
            for source, target in tensors:
                if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                        or source.shape != target.shape or source.dtype != target.dtype
                        or source.layout != target.layout):
                    raise ValueError(f"Checkpoint tensor shape, dtype, device, or layout mismatch for {key}")
        if sliced is not None:
            if len({saved["version"] for saved in parameters.values()}) != 1:
                raise ValueError("Checkpoint sliced optimizer versions disagree")
        else:
            for bucket in self.buckets.values():
                versions = {parameters[key]["version"] for key in bucket.keys}
                steps = {parameters[key]["optimizer_step"] for key in bucket.keys}
                if len(versions) != 1 or len(steps) != 1:
                    raise ValueError("Checkpoint bucket members must have matching versions and optimizer steps")
        self._validate_task_checkpoint(checkpoint)
        return parameters

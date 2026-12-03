"""Drained, in-memory state snapshots and validated same-layout restoration.

This is the existing ParameterStore state_dict/load_state_dict boundary, not
a durable checkpoint writer or a resharding/resume system. Fingerprints are
also used during initialization to validate replicated optimizer state.
"""
from __future__ import annotations

from dataclasses import asdict
import ctypes
import hashlib
from typing import Any, Mapping

from ...runtime.weights import Residency
from ..optimizers import get_optimizer


def _tensor_fingerprint(tensor: Any) -> tuple[Any, ...]:
    """Bounded host reads at setup/checkpoint boundaries; never a step operation."""
    value = tensor.detach().to(device="cpu").contiguous()
    digest = hashlib.sha256()
    size = value.numel() * value.element_size()
    for offset in range(0, size, 1 << 20):
        digest.update(ctypes.string_at(value.data_ptr() + offset, min(1 << 20, size - offset)))
    return tuple(value.shape), str(value.dtype), digest.hexdigest()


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

    def state_dict(self) -> dict[str, Any]:
        """CPU checkpoint at a drained step boundary.

        Device-resident authoritative components are copied synchronously to
        CPU here. Training must already be drained before checkpointing starts.
        """
        with self.lock:
            self.weights.require_drained()
            if any(
                entry.weight.pending_version is not None
                or entry.weight.backing_version != entry.version
                or (entry.master is not None and entry.master_version != entry.version)
                for entry in self.entries.values()
            ):
                raise RuntimeError("Checkpoint cannot contain an uncommitted weight publication")
            ownership = self._checkpoint_optimizer_ownership()
            return {
                "format_version": 2 if ownership else 1,
                **({"optimizer_ownership": ownership} if ownership else {}),
                "rank": self.rank,
                "parameters": {
                    key: {
                        "owner_rank": entry.spec.owner_rank,
                        "optimizer": asdict(entry.spec.optimizer),
                        "optimizer_plan_signature": get_optimizer(entry.spec.optimizer).plan(
                            tuple(entry.backing.shape), entry.spec.optimizer).signature,
                        "version": entry.version,
                        "optimizer_step": entry.optimizer_step,
                        "backing": entry.backing.detach().to(device="cpu", copy=True),
                        "master": entry.master.detach().to(device="cpu", copy=True) if entry.master is not None else None,
                        "optimizer_state": {name: value.detach().to(device="cpu", copy=True)
                                            for name, value in entry.optimizer_state.items()},
                    }
                    for key, entry in self.entries.items()
                },
            }

    def load_state_dict(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore on a drained runtime; sharding topology must match.

        This explicit initialization/checkpoint boundary may perform blocking
        CPU-to-device copies. Resharding belongs to a checkpoint adapter and is
        never guessed from rank numbers. With a CPU hierarchy, ALL world ranks
        restore collectively: validation and shared writes are fenced before
        any rank can reuse a gradient epoch. Replicated optimizer layouts also
        restore collectively and validate all state copies before writing;
        they use schema v2 with explicit shard memberships and owner identities.
        Legacy layouts retain the v1 schema.
        """
        import torch

        with self.lock, torch.no_grad():
            parameters, failure, fingerprints = {}, None, {}
            replicated = (self.layout_plan is not None and
                          any(len(bucket.owner_ranks) > 1 for bucket in self.layout_plan.buckets))
            try:
                parameters = self._validate_checkpoint(checkpoint)
                if replicated:
                    for bucket in self.buckets.values():
                        if not bucket.optimizer_owners:
                            continue
                        for key in bucket.keys:
                            saved = parameters[key]
                            owner_state = None if saved["master"] is None else (
                                saved["optimizer_step"], _tensor_fingerprint(saved["master"]),
                                tuple((name, _tensor_fingerprint(value))
                                      for name, value in sorted(saved["optimizer_state"].items())),
                            )
                            fingerprints[key] = _tensor_fingerprint(saved["backing"]), owner_state
            except Exception as error:
                failure = error
            collective = (self._communicator is not None and self.layout_plan is not None
                          and (bool(self.layout_plan.hierarchies) or replicated))
            if collective:
                packet = (None if failure is None else f"{type(failure).__name__}: {failure}",
                          {key: saved["version"] for key, saved in parameters.items()}, fingerprints)
                # Explicit checkpoint boundary: propagate local validation
                # failures and retire every rank before changing shared bytes.
                packets = self._communicator.groups.exchange_cpu_metadata(packet)
                failures = [packet[0] for packet in packets if packet[0] is not None]
                if failures:
                    raise ValueError("Distributed checkpoint validation failed: " + "; ".join(failures)) from failure
                versions = {}
                for _, saved_versions, _ in packets:
                    for key, version in saved_versions.items():
                        if versions.setdefault(key, version) != version:
                            raise ValueError("Checkpoint replicas disagree on parameter versions")
                if replicated:
                    groups = {group.name: group for group in self.layout_plan.groups}
                    for bucket in self.layout_plan.buckets:
                        if not bucket.optimizer_owners:
                            continue
                        for key in bucket.keys:
                            backings = [packets[rank][2][key][0] for rank in groups[bucket.group].ranks]
                            states = [packets[rank][2][key][1] for rank in bucket.owner_ranks]
                            if any(value != backings[0] for value in backings[1:]):
                                raise ValueError(f"Checkpoint replicas disagree on parameter backing for {key}")
                            if any(value != states[0] for value in states[1:]):
                                raise ValueError(f"Checkpoint optimizer state replicas disagree for {key}")
            elif failure is not None:
                raise failure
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
                entry.master_version = saved["version"]
                entry.optimizer_step = saved["optimizer_step"]
                if key not in self._gradient_arenas:
                    entry.gradient.zero_()
            for arena in {id(value): value for value in self._gradient_arenas.values()}.values():
                with arena.lock():
                    # Restore runs after all producers retire; the barrier below
                    # keeps every participant's reset ahead of new contributions.
                    arena.tensor.zero_()
                    arena.write_version(-1)
            self._gradient_version = -1
            if collective:
                self._communicator.groups.cpu_world_barrier()
            for key in self._gradient_arenas:
                entry = self.entries[key]
                version = parameters[key]["version"]
                entry.weight.version = entry.weight.backing_version = version
                entry.weight.pending_version = None
                if entry.spec.residency is Residency.RESIDENT:
                    entry.gpu_weight.copy_(entry.backing)
                    entry.gpu_version = version

    def _validate_checkpoint(self, checkpoint: Mapping[str, Any]) -> Mapping[str, Any]:
        import torch

        self.weights.require_drained()
        ownership = self._checkpoint_optimizer_ownership()
        if (checkpoint.get("format_version") != (2 if ownership else 1)
                or checkpoint.get("rank") != self.rank):
            raise ValueError("Checkpoint format or rank does not match")
        if checkpoint.get("optimizer_ownership", {}) != ownership:
            raise ValueError("Checkpoint optimizer shard groups or owners changed")
        parameters = checkpoint.get("parameters", {})
        if set(parameters) != set(self.entries):
            raise ValueError("Checkpoint parameter identities do not match")
        # Validate everything before changing any authoritative state.
        for key, entry in self.entries.items():
            saved = parameters[key]
            if saved["owner_rank"] != entry.spec.owner_rank:
                raise ValueError(f"Optimizer ownership changed for {key}")
            if saved["optimizer"] != asdict(entry.spec.optimizer):
                raise ValueError(f"Optimizer configuration changed for {key}")
            # Older v1 checkpoints have no phase metadata. New checkpoints
            # also reject changed algorithm recipes or state/phase layouts.
            if ("optimizer_plan_signature" in saved and saved["optimizer_plan_signature"]
                    != get_optimizer(entry.spec.optimizer).plan(
                        tuple(entry.backing.shape), entry.spec.optimizer).signature):
                raise ValueError(f"Optimizer implementation plan changed for {key}")
            if (isinstance(saved["version"], bool) or not isinstance(saved["version"], int)
                    or saved["version"] < 0):
                raise ValueError("Checkpoint versions must be nonnegative integers")
            if (isinstance(saved["optimizer_step"], bool) or not isinstance(saved["optimizer_step"], int)
                    or saved["optimizer_step"] < 0):
                raise ValueError("Optimizer steps must be nonnegative integers")
            tensors = [(saved["backing"], entry.backing)]
            if (saved["master"] is None) != (entry.master is None):
                raise ValueError(f"Master state ownership mismatch for {key}")
            if entry.master is not None:
                tensors.append((saved["master"], entry.master))
            if set(saved["optimizer_state"]) != set(entry.optimizer_state):
                raise ValueError(f"Optimizer state names differ for {key}")
            tensors.extend((saved["optimizer_state"][name], tensor) for name, tensor in entry.optimizer_state.items())
            for source, target in tensors:
                if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
                        or source.shape != target.shape or source.dtype != target.dtype):
                    raise ValueError(f"Checkpoint tensor shape, dtype, or device mismatch for {key}")
        for bucket in self.buckets.values():
            versions = {parameters[key]["version"] for key in bucket.keys}
            steps = {parameters[key]["optimizer_step"] for key in bucket.keys}
            if len(versions) != 1 or len(steps) != 1:
                raise ValueError("Checkpoint bucket members must have matching versions and optimizer steps")
        return parameters

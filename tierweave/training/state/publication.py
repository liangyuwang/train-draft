"""Publish accepted owner weights and retire parameter/bucket versions.

These methods share ParameterStore's weights, arenas and publication leases.
Transport and authoritative optimizer writes remain separate operations; a
version becomes visible only at its existing publication commit boundary.
"""
from __future__ import annotations

from typing import Any

from ...core import TaskContext
from ...runtime.weights import HostPublication, PublicationStaging, Residency, _PublicationTransfer, _validate_source
from .layout import BucketLayout


class _PublicationLifecycle:
    """Private implementation fragment sharing the authoritative store state."""

    def prepare_unchanged_bucket_publication(self, bucket_id: str, version: int) -> None:
        """Prepare a successful training epoch without an optimizer update.

        Only the publication owner calls this, after finite acceptance and old
        readers retire. The current source already contains the exact value to
        publish. Device publication need not refresh its CPU mirror. Optimizer
        state and update counters stay unchanged; weight epochs commit normally
        at the existing publication boundary on every replica.
        """
        if type(version) is not int or version < 1:
            raise ValueError("Publication must advance to a positive integer version")
        with self.lock:
            self._validate_storage_bindings()
            bucket = self.buckets[bucket_id]
            entries = tuple(self.entries[key] for key in bucket.keys)
            if bucket_id in self._cpu_publication_mirrors or bucket_id in self._publication_buffers:
                raise RuntimeError("Unchanged publication conflicts with an outstanding publication")
            for entry in entries:
                self._require_owner(entry)
                if (entry.active_leases or version != entry.version + 1
                        or entry.master_version != entry.version
                        or (not bucket.device_publication and entry.weight.backing_version != entry.version)
                        or entry.weight.pending_version is not None
                        or (entry.spec.residency is Residency.RESIDENT
                            and entry.gpu_version != entry.version)):
                    raise RuntimeError("Unchanged publication conflicts with readers or version ordering")
            for entry in entries:
                entry.master_version = version
                if not bucket.device_publication:
                    entry.weight.backing_version = version
                    entry.weight.pending_version = version

    def prepare_device_bucket_publication(self, bucket_id: str, version: int, ctx: TaskContext) -> Any:
        """Reserve fixed resident storage. Sliced buckets receive every element via AG."""
        with self.lock:
            self._validate_bucket_bindings()
            bucket = self.buckets[bucket_id]
            # Sliced AG reads its device source after the local update, even
            # when that update uploaded an authoritative CPU master.
            if not bucket.device_publication and self.sliced_plan is None:
                raise ValueError("Bucket placement requires host publication")
            if self.sliced_plan is not None and self._sliced_version != version:
                raise RuntimeError("Sliced update must precede device publication")
            owner = self.sliced_plan is None and bucket.owner_for(self.rank) == self.rank
            for key in bucket.keys:
                entry = self.entries[key]
                if (entry.active_leases or entry.version + 1 != version
                        or entry.gpu_version != entry.version or entry.weight.pending_version is not None
                        or not 0 <= entry.weight.backing_version <= entry.version
                        or ((owner or entry.master is not None) and entry.master_version != version)):
                    raise RuntimeError("Device publication conflicts with readers or version ordering")
                _validate_source(entry.gpu_weight, entry.weight.spec, entry.backing.shape,
                                 device=self.device, exact=True)
                if owner:
                    _validate_source(entry.master, entry.weight.spec, entry.backing.shape, device=self.device)
            for key in bucket.keys:
                self.weights.prepare_resident_publication(
                    key, version, ctx, value=self.entries[key].master if owner else None)
            tensor = self._bucket_residents[bucket_id]
            ctx.retain(tensor)
            return tensor

    def commit_device_bucket_publication(self, bucket_id: str, version: int, tensor: Any) -> int:
        """CPU task after device publication and any replica broadcast finish."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            if ((not bucket.device_publication and self.sliced_plan is None)
                    or tensor is not self._bucket_residents[bucket_id]):
                raise ValueError("Device publication must commit its fixed resident arena")
            self._validate_bucket_publication(bucket_id, version, path="device")
            owner = self.sliced_plan is None and bucket.owner_for(self.rank) == self.rank
            for key in bucket.keys:
                entry = self.entries[key]
                if (entry.gpu_version != entry.version
                        or not 0 <= entry.weight.backing_version <= entry.version):
                    raise RuntimeError("Device publication has inconsistent replica versions")
                _validate_source(entry.gpu_weight, entry.weight.spec, entry.backing.shape,
                                 device=self.device, exact=True)
                if (owner or entry.master is not None) and entry.master_version != version:
                    raise RuntimeError("Owner master and device publication versions disagree")
            for key in bucket.keys:
                self.weights.commit_resident_publication(key, version, self.entries[key].gpu_weight)
            return version

    def prepare_cpu_publication(self, bucket_id: str, version: int) -> None:
        """Owner-only callback after the hierarchy's local old-reader barrier."""
        with self.lock:
            self._validate_storage_bindings()
            mirror = self._cpu_publication_mirrors.get(bucket_id)
            if mirror is not None and mirror[0] != version:
                raise RuntimeError("CPU publication mirror has a stale version")
            keys = self.buckets[bucket_id].keys
            for key in keys:
                entry = self.entries[key]
                self._require_owner(entry)
                if (entry.master_version != version or entry.active_leases
                        or entry.weight._publication is not None):
                    raise RuntimeError("CPU publication conflicts with master version, readers or an active transfer")
            transfer = _PublicationTransfer("cpu")
            for key in keys:
                entry = self.entries[key]
                if (entry.weight.backing_version == version
                        and entry.weight.pending_version == version):
                    # A no-update epoch certifies the unchanged CPU source
                    # directly, so even a device master needs no new D2H copy.
                    entry.weight._publication = transfer
                    continue
                if entry.spec.master_weight_residency == "device":
                    if mirror is None:
                        raise RuntimeError("Device master publication requires its completed CPU mirror")
                    source = mirror[1].tensors[f"backing:{key}"]
                else:
                    source = entry.master
                # Shared host transport may run after this lock is released.
                # Consumers of raw compute storage must not lease these new
                # bytes at the previous version during that interval.
                entry.weight.pending_version = version
                entry.weight._publication = transfer
                entry.backing.copy_(source)
            if mirror is not None:
                mirror[1].release()
                del self._cpu_publication_mirrors[bucket_id]

    def mark_cpu_publication(self, bucket_id: str, version: int) -> None:
        with self.lock:
            if self.sliced_plan is not None:
                raise RuntimeError("Sliced optimizer storage requires device publication")
            self._validate_storage_bindings()
            keys = self.buckets[bucket_id].keys
            for key in keys:
                entry = self.entries[key]
                if entry.active_leases or entry.version + 1 != version:
                    raise RuntimeError("CPU publication conflicts with readers/version")
                if entry.weight._publication is not None:
                    entry.weight._require_publication("cpu")
            transfer = _PublicationTransfer("cpu")
            for key in keys:
                entry = self.entries[key]
                entry.weight.pending_version = version
                entry.weight.backing_version = version
                entry.weight._publication = transfer

    def stage_cpu_publication(self, bucket_id: str, version: int) -> PublicationStaging:
        """Every resident replica stages its already-published shared backing."""
        self.mark_cpu_publication(bucket_id, version)
        host = self.pool.allocate({"payload": self._bucket_backings[bucket_id]}, copy=True,
                                  group="publication_in" if self.weights.slots_configured else None)
        return PublicationStaging(bucket_id, version, host)._issued_by(self)

    def load_cpu_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        staging._require_owner(self)
        with self.lock:
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            self._validate_bucket_publication(staging.key, staging.version, path="cpu")
            target = self._bucket_residents[staging.key]
            first = self.buckets[staging.key].keys[0]
            self.entries[first].weight._require_publication("cpu").load(target, staging, "payload")
        ctx.retain(staging, target)
        return target

    def commit_cpu_publication(self, bucket_id: str, version: int) -> int:
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.residency == Residency.RESIDENT.value:
                self._validate_bucket_publication(bucket_id, version, path="cpu")
                transfer = self.entries[bucket.keys[0]].weight._require_publication("cpu")
                transfer.validate(self._bucket_residents[bucket_id])
            else:
                self.mark_cpu_publication(bucket_id, version)
            return self._finish_bucket_publication(bucket_id, version)

    def publication_stage(self, key: str, version: int) -> PublicationStaging:
        with self.lock:
            if self.sliced_plan is not None:
                raise RuntimeError("Sliced optimizer storage requires device publication")
            entry = self.entries[key]
            if self.rank == entry.spec.owner_rank and entry.master_version != version:
                raise RuntimeError("Master update must precede publication")
            return self.weights.publication_stage(key, version)

    def load_publication(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        return self.weights.load_publication(staging, ctx)

    def copy_publication_to_cpu(self, key: str, version: int, tensor: Any, ctx: TaskContext) -> HostPublication:
        return self.weights.copy_publication_to_cpu(key, version, tensor, ctx)

    def commit_publication(self, publication: HostPublication) -> int:
        publication._require_owner(self.weights)
        with self.lock:
            entry = self.entries[publication.key]
            if self.rank == entry.spec.owner_rank and entry.master_version != publication.version:
                raise RuntimeError("Owner master and publication versions disagree")
            return self.weights.commit_publication(publication)

    def commit_local_publication(self, key: str, version: int, tensor: Any = None) -> int:
        """CPU commit for an owner with no remote parameter replicas."""
        with self.lock:
            entry = self.entries[key]
            self._require_owner(entry)
            if entry.master_version != version:
                raise RuntimeError("Owner master and local publication versions disagree")
            return self.weights.commit_local_publication(key, version, tensor)

    def publication_stage_bucket(self, bucket_id: str, version: int) -> PublicationStaging:
        with self.lock:
            if self.sliced_plan is not None:
                raise RuntimeError("Sliced optimizer storage requires device publication")
            self._validate_storage_bindings()
            bucket = self.buckets[bucket_id]
            for key in bucket.keys:
                entry = self.entries[key]
                if (entry.active_leases or version != entry.version + 1
                        or entry.weight.pending_version not in (None, version)
                        or entry.weight._publication is not None):
                    raise RuntimeError("Bucket publication conflicts with readers or version ordering")
                if bucket.owner_for(self.rank) == self.rank and (
                        entry.master_version != version or entry.weight.backing_version != version
                        or entry.weight.pending_version != version):
                    raise RuntimeError("Owner update must precede bucket publication")
            templates = {"payload": self._bucket_backings[bucket_id]} if bucket.owner_for(self.rank) == self.rank else {}
            host = self.pool.allocate(templates, copy=True,
                                      group="publication_in" if self.weights.slots_configured and templates else None)
            transfer = _PublicationTransfer("bucket")
            for key in bucket.keys:
                self.entries[key].weight.pending_version = version
                self.entries[key].weight._publication = transfer
            return PublicationStaging(bucket_id, version, host)._issued_by(self)

    def load_publication_bucket(self, staging: PublicationStaging, ctx: TaskContext) -> Any:
        import torch

        staging._require_owner(self)
        with self.lock:
            bucket = self.buckets[staging.key]
            if staging.host.released:
                raise RuntimeError("Publication staging has already been released")
            self._validate_bucket_publication(bucket.id, staging.version)
            source_key = "payload" if bucket.owner_for(self.rank) == self.rank else None
            if bucket.residency == Residency.STREAMED.value and self.weights.device_pool is not None:
                if bucket.id in self._publication_buffers:
                    raise RuntimeError("A publication slot is already leased for this bucket")
                buffers = self.weights.device_pool.allocate(
                    {"payload": self._bucket_backings[bucket.id]}, group="publication")
                self._publication_buffers[bucket.id] = buffers
                tensor = buffers.tensors["payload"]
                if source_key is not None:
                    tensor.copy_(staging.host.tensors[source_key], non_blocking=True)
            else:
                # Persistent storage remains fixed; never adopt a recycled slot.
                tensor = (self._bucket_residents[bucket.id] if bucket.residency == Residency.RESIDENT.value
                          else torch.empty(bucket.numel, dtype=getattr(torch, bucket.dtype), device=self.device))
                self.entries[bucket.keys[0]].weight._require_publication("bucket").load(tensor, staging, source_key)
        ctx.retain(staging, tensor)
        return tensor

    def copy_bucket_publication_to_cpu(
        self, bucket_id: str, version: int, tensor: Any, ctx: TaskContext,
    ) -> HostPublication:
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_for(self.rank) == self.rank:
                raise RuntimeError("Owners already have current CPU backing; commit without D2H")
            if (tuple(tensor.shape) != (bucket.numel,) or tensor.dtype != self._bucket_backings[bucket_id].dtype
                    or tensor.device != self.device):
                raise ValueError("Bucket publication payload has the wrong shape, dtype or device")
            self._validate_bucket_publication(bucket_id, version)
            self._validate_publication_payload(bucket, tensor)
            host = self.pool.allocate({"payload": tensor},
                                      group="publication_out" if self.weights.slots_configured else None)
            host.tensors["payload"].copy_(tensor, non_blocking=True)
            result = HostPublication(bucket_id, version, tensor, host)._issued_by(self)
            ctx.retain(result)
            return result

    def _validate_publication_payload(self, bucket: BucketLayout, tensor: Any) -> None:
        if bucket.residency == Residency.RESIDENT.value:
            if tensor is not self._bucket_residents[bucket.id]:
                raise ValueError("Resident publication must use the fixed resident arena")
        elif self.weights.device_pool is not None:
            # Local streamed commits without a device trip have neither a
            # payload nor a slot. A remote copy requires its own active slot.
            buffers = self._publication_buffers.get(bucket.id)
            if tensor is not (None if buffers is None else buffers.tensors["payload"]):
                raise ValueError("Streamed publication must use its active slot payload")
            return
        if tensor is not None:
            self.entries[bucket.keys[0]].weight._require_publication("bucket").validate(tensor)

    def _finish_bucket_publication(self, bucket_id: str, version: int) -> int:
        bucket = self.buckets[bucket_id]
        for key in bucket.keys:
            entry = self.entries[key]
            entry.weight.version = version
            entry.weight.backing_version = version
            entry.weight.pending_version = None
            entry.weight._publication = None
            if entry.spec.residency is Residency.RESIDENT:
                entry.weight.gpu_version = version
        buffers = self._publication_buffers.pop(bucket_id, None)
        if buffers is not None:
            buffers.release()
        return version

    def _validate_bucket_publication(self, bucket_id: str, version: int, *,
                                     path: str = "bucket", without_payload: bool = False) -> None:
        self._validate_bucket_bindings()
        for key in self.buckets[bucket_id].keys:
            entry = self.entries[key]
            if (entry.active_leases or entry.version + 1 != version
                    or entry.weight.pending_version != version):
                raise RuntimeError("Bucket publication conflicts with readers or version ordering")
            if without_payload and entry.weight._publication is None:
                continue
            entry.weight._require_publication(path)
            if without_payload:
                raise ValueError("Staged publication requires its loaded payload")

    def commit_bucket_publication(self, publication: HostPublication) -> int:
        publication._require_owner(self)
        with self.lock:
            if publication.consumed or publication.host.released:
                raise RuntimeError("Bucket publication has already been consumed")
            bucket = self.buckets[publication.key]
            if bucket.owner_for(self.rank) == self.rank:
                raise RuntimeError("Use the owner publication commit without D2H")
            self._validate_bucket_publication(bucket.id, publication.version)
            self._bucket_backings[bucket.id].copy_(publication.host.tensors["payload"])
            result = self._finish_bucket_publication(bucket.id, publication.version)
            publication.host.release()
            publication.tensor = None
            publication.consumed = True
            return result

    def commit_owner_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """CPU task after H2D/broadcast completion; owner backing needs no D2H."""
        with self.lock:
            bucket = self.buckets[bucket_id]
            if bucket.owner_for(self.rank) != self.rank:
                raise RuntimeError("Only the owner can commit its authoritative backing")
            self._validate_bucket_publication(bucket_id, version, without_payload=tensor is None)
            for key in bucket.keys:
                entry = self.entries[key]
                if entry.master_version != version or entry.weight.backing_version != version:
                    raise RuntimeError("Owner master and publication versions disagree")
            self._validate_publication_payload(bucket, tensor)
            return self._finish_bucket_publication(bucket_id, version)

    def commit_local_bucket_publication(self, bucket_id: str, version: int, tensor: Any = None) -> int:
        """Singleton streamed buckets publish CPU backing without a device trip."""
        return self.commit_owner_bucket_publication(bucket_id, version, tensor)

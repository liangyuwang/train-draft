"""Training checkpoint contracts and publication around PyTorch DCP.

Save: immutable CPU snapshot -> DCP save -> integrity -> manifest -> latest.
Async save returns after staging; a private Gloo group isolates background I/O.
Load: integrity checks -> DCP into staging -> validate every provider -> apply.
Full manifests stay off collectives; resharding exchanges target layout metadata.
One healthy, drained training job owns the directory. Staging stays synchronous
until training has a source-lifetime fence; persistence may overlap later steps.
"""
from __future__ import annotations

from pathlib import Path
from concurrent.futures import Future, ThreadPoolExecutor
from time import perf_counter
from typing import Any, Mapping

from . import dcp_backend, filesystem
from .contracts import (CheckpointError, CheckpointInfo, CheckpointState, StateDescriptor,
                        json_record, metadata_digest, state_tensor_bytes, validate_state_tree)
from .lifecycle import CheckpointSave

from .weights import CheckpointWeights, open_checkpoint_weights


FORMAT = "tierweave.training.checkpoint"
FORMAT_VERSION = 2
BACKEND = "torch.distributed.checkpoint"


def read_latest_step(directory: str | Path) -> int:
    """Read the local publication pointer. Load still validates the manifest and payload."""
    latest = filesystem.read_json(Path(directory) / "latest.json")
    if (set(latest) != {"format", "format_version", "step", "checkpoint"}
            or latest["format"] != FORMAT or type(latest["format_version"]) is not int
            or latest["format_version"] != FORMAT_VERSION
            or latest["checkpoint"] != filesystem.step_name(latest["step"])):
        raise ValueError("Checkpoint latest pointer is invalid")
    return latest["step"]


class CheckpointManager:
    """Coordinate named state owners; all training ranks call save/load together.

    ``compatibility`` is a caller-declared JSON contract, not the entire training
    configuration. Provider logical/layout descriptors enforce framework state
    compatibility independently. Resume restores state before constructing a new
    TrainingEngine; its version derives from the restored ParameterStore.
    """

    def __init__(self, directory: str | Path, *, rank: int = 0, world_size: int = 1,
                 control_group: Any = None, max_staging_bytes: int | None = None) -> None:
        if type(world_size) is not int or world_size < 1 or type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("Checkpoint rank/world_size are invalid")
        if max_staging_bytes is not None and (type(max_staging_bytes) is not int or max_staging_bytes < 0):
            raise ValueError("max_staging_bytes must be a nonnegative integer or None")
        import torch.distributed as dist

        if world_size == 1 and dist.is_initialized() and dist.get_world_size() != 1:
            raise ValueError("Checkpoint world_size must match the initialized training world")
        if world_size > 1:
            if (not dist.is_initialized() or dist.get_world_size() != world_size
                    or dist.get_world_size(control_group) != world_size
                    or dist.get_rank() != rank or dist.get_rank(control_group) != rank
                    or dist.get_backend(control_group) != "gloo"):
                raise ValueError("Checkpoint control group must be a world-sized Gloo group with matching ranks")
        self.directory = Path(directory).resolve()
        self.rank, self.world_size, self.control_group = rank, world_size, control_group
        self._running = False
        self.max_staging_bytes = max_staging_bytes
        self._pending = None
        self._executor = None
        self._async_group = None
        self._closed = False

    def _coordinate(self, phase: str, failure: Exception | None, *, agreement: Any = None,
                    record: Any = None, background: bool = False) -> list[dict]:
        packet = {"rank": self.rank, "failure": None if failure is None else f"{type(failure).__name__}: {failure}",
                  "agreement": agreement, "record": record}
        if self.world_size == 1:
            packets = [packet]
        else:
            import torch.distributed as dist

            packets = [None] * self.world_size
            group = self._async_group if background else self.control_group
            dist.all_gather_object(packets, packet, group=group)
        failures = [f"rank {item['rank']}: {item['failure']}" for item in packets if item["failure"] is not None]
        if failures:
            raise CheckpointError(f"Checkpoint {phase} failed: " + "; ".join(failures)) from failure
        if [item["rank"] for item in packets] != list(range(self.world_size)):
            raise CheckpointError("Checkpoint records do not cover the training world")
        if any(item["agreement"] != packets[0]["agreement"] for item in packets[1:]):
            raise CheckpointError(f"Checkpoint {phase} declarations disagree across ranks")
        return packets

    def _providers(self, states: Mapping[str, CheckpointState]) -> tuple[dict, dict, list]:
        if not isinstance(states, Mapping) or not states:
            raise ValueError("Checkpoint states must be a nonempty named mapping")
        if any(type(name) is not str or not name or name.strip() != name for name in states):
            raise ValueError("Checkpoint state names must be nonempty trimmed strings")
        priorities = {name: getattr(provider, "restore_priority", 0) for name, provider in states.items()}
        if any(type(priority) is not int for priority in priorities.values()):
            raise TypeError("Checkpoint restore_priority must be an integer")
        providers = {name: states[name] for name in sorted(states, key=lambda name: (priorities[name], name))}
        descriptors, registry = {}, []
        for name, provider in providers.items():
            for method in ("descriptor", "state_dict", "validate_state_dict", "load_state_dict"):
                if not callable(getattr(provider, method, None)):
                    raise TypeError(f"Checkpoint state {name!r} requires {method}()")
            descriptor = provider.descriptor()
            if not isinstance(descriptor, StateDescriptor):
                raise TypeError(f"Checkpoint state {name!r} must return a StateDescriptor")
            descriptors[name] = descriptor.as_dict()
            registry.append({"name": name, "kind": descriptor.kind, "version": descriptor.version,
                             "restore_priority": priorities[name],
                             "distributed_validation": callable(getattr(provider, "validate_distributed_state_dict", None))})
        return providers, descriptors, registry

    @staticmethod
    def _validate_provider(provider: CheckpointState, state: Any, step: int) -> None:
        validate_state_tree(state)
        provider.validate_state_dict(state)
        validate_step = getattr(provider, "validate_checkpoint_step", None)
        if callable(validate_step):
            validate_step(step, state)

    def _distributed_validation(self, providers: dict, records: dict, agreement: Any) -> None:
        for name, provider in providers.items():
            failure = None
            try:
                validate = getattr(provider, "validate_distributed_state_dict", None)
                if callable(validate):
                    validate(records[name]["state"])
            except Exception as error:
                failure = error
            self._coordinate(f"distributed validation of {name!r}", failure, agreement=agreement)

    def _begin(self) -> None:
        if self._closed:
            raise RuntimeError("CheckpointManager is closed")
        if self._running:
            raise RuntimeError("CheckpointManager is not reentrant")
        # Backpressure precedes provider capture and the next snapshot allocation.
        self.wait()
        self._running = True

    def _capture(self, step: int, states: Mapping[str, CheckpointState],
                 compatibility: Mapping, metadata: Mapping | None) -> tuple:
        failure, agreement, estimate = None, None, None
        try:
            step_dir = self.directory / filesystem.step_name(step)
            if (step_dir / "manifest.json").exists():
                raise FileExistsError(f"Checkpoint step already published: {step_dir}")
            if not isinstance(compatibility, Mapping) or (metadata is not None and not isinstance(metadata, Mapping)):
                raise TypeError("Checkpoint compatibility and metadata must be JSON mappings")
            compatibility, metadata = json_record(compatibility), json_record({} if metadata is None else metadata)
            providers, descriptors, registry = self._providers(states)
            if self.max_staging_bytes is not None:
                estimate = 0
                for name, provider in providers.items():
                    estimator = getattr(provider, "estimate_snapshot_bytes", None)
                    if not callable(estimator):
                        raise ValueError(f"Checkpoint state {name!r} requires estimate_snapshot_bytes for a staging budget")
                    size = estimator()
                    if type(size) is not int or size < 0:
                        raise ValueError("Checkpoint snapshot estimate must be a nonnegative integer")
                    estimate += size
                if estimate > self.max_staging_bytes:
                    raise ValueError(f"Checkpoint staging budget exceeded: {estimate} > {self.max_staging_bytes} bytes")
            agreement = (str(self.directory), step, metadata_digest(compatibility),
                         metadata_digest(metadata), metadata_digest(registry))
        except Exception as error:
            failure = error
        self._coordinate("snapshot admission", failure, agreement=agreement)
        failure = None
        try:
            records = {}
            for name, provider in providers.items():
                state = provider.state_dict()
                self._validate_provider(provider, state, step)
                records[name] = {"descriptor": descriptors[name], "state": state}
            tensor_bytes = sum(state_tensor_bytes(record["state"]) for record in records.values())
            if estimate is not None and tensor_bytes > estimate:
                raise ValueError("Checkpoint snapshot exceeded its declared staging estimate")
            payload = {"format": FORMAT, "format_version": FORMAT_VERSION, "rank": self.rank,
                       "step": step, "states": records}
        except Exception as error:
            failure = error
        self._coordinate("snapshot validation", failure, agreement=agreement)
        # These hooks inspect live layout/lifecycle and may use training groups.
        # They must retire before async_save returns and training can resume.
        self._distributed_validation(providers, records, agreement)
        header = {"format": FORMAT, "format_version": FORMAT_VERSION, "step": step,
                  "backend": BACKEND, "world_size": self.world_size, "compatibility": compatibility,
                  "metadata": metadata, "providers": registry}
        return step_dir, payload, header, agreement, tensor_bytes

    def _publish(self, step_dir: Path, header: dict, agreement: Any, *, background: bool = False) -> Path:
        failure, inventory, records = None, None, None
        try:
            paths = filesystem.data_files(step_dir / "data")
            inventory = metadata_digest([path.name for path in paths])
            records = [filesystem.file_record(path) for path in paths[self.rank::self.world_size]]
        except Exception as error:
            failure = error
        packets = self._coordinate("file integrity", failure,
            agreement=(agreement, inventory), record=records, background=background)
        failure = None
        if self.rank == 0:
            try:
                manifest = {**header, "files": sorted(
                    (record for item in packets for record in item["record"]), key=lambda record: record["file"])}
                filesystem.write_json(step_dir / "manifest.json", manifest)
                filesystem.write_json(self.directory / "latest.json", {
                    "format": FORMAT, "format_version": FORMAT_VERSION,
                    "step": header["step"], "checkpoint": step_dir.name})
            except Exception as error:
                failure = error
        self._coordinate("publication", failure, agreement=agreement, background=background)
        return step_dir

    def save(self, *, step: int, states: Mapping[str, CheckpointState],
             compatibility: Mapping[str, Any], metadata: Mapping[str, Any] | None = None) -> Path:
        self._begin()
        try:
            step_dir, payload, header, agreement, _ = self._capture(step, states, compatibility, metadata)
            failure = None
            try:
                dcp_backend.save(step_dir / "data", payload, rank=self.rank, process_group=self.control_group)
            except Exception as error:
                failure = error
            self._coordinate("DCP save", failure, agreement=agreement)
            return self._publish(step_dir, header, agreement)
        finally:
            self._running = False

    def _prepare_async(self) -> None:
        if self._executor is not None:
            return
        if self.world_size > 1:
            import torch.distributed as dist

            # Created collectively on the caller thread once, never reused by
            # training or provider validation. Closed only after background join.
            self._async_group = dist.new_group(ranks=list(range(self.world_size)), backend="gloo")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tierweave-checkpoint-publication")

    def _finish_async(self, uploads: list, step_dir: Path, header: dict, agreement: Any) -> Path:
        upload, failure = uploads.pop(), None
        try:
            dcp_backend.wait_save(upload)
        except Exception as error:
            # Keep no DCP traceback/frames which may retain the full CPU snapshot.
            failure = CheckpointError(str(error))
        finally:
            upload = None
        self._coordinate("DCP save", failure, agreement=agreement, background=True)
        return self._publish(step_dir, header, agreement, background=True)

    def async_save(self, *, step: int, states: Mapping[str, CheckpointState],
                   compatibility: Mapping[str, Any], metadata: Mapping[str, Any] | None = None) -> CheckpointSave:
        """Stage on the caller thread, then overlap persistence with training.

        All ranks call at a drained step boundary. One request may be in flight;
        a second save/load first waits for publication of the previous request.
        Providers own snapshot independence. Background code never reads them.
        """
        started = perf_counter()
        self._begin()
        backpressure = perf_counter() - started
        try:
            self._prepare_async()
            started = perf_counter()
            step_dir, payload, header, agreement, tensor_bytes = self._capture(step, states, compatibility, metadata)
            staging_seconds = perf_counter() - started
            upload = dcp_backend.async_save(step_dir / "data", payload, rank=self.rank,
                                            process_group=self._async_group)
            payload = None
            # DCP owns its upload thread. This worker handles only completion,
            # integrity and publication; its argument list contains no snapshot.
            try:
                completion = self._executor.submit(self._finish_async, [upload], step_dir, header, agreement)
            except Exception:
                # If the publication worker cannot start, still join DCP and
                # execute this rank's publication protocol. A one-save blocking
                # fallback is safer than abandoning peers in their collectives.
                completion = Future()
                try:
                    completion.set_result(self._finish_async([upload], step_dir, header, agreement))
                except Exception as error:
                    completion.set_exception(CheckpointError(str(error)))
            handle = CheckpointSave(step, step_dir, staging_seconds, tensor_bytes, backpressure, completion)
            self._pending = handle
            return handle
        finally:
            upload = None
            self._running = False

    def wait(self) -> Path | None:
        """Join the complete save at the same boundary on every training rank."""
        pending = self._pending
        if pending is None:
            return None
        try:
            return pending.result()
        finally:
            # An interrupted wait must not forget a still-active upload and
            # allow another snapshot allocation before it has completed.
            if pending.done():
                self._pending = None

    def close(self) -> None:
        """Wait before closing worker resources or training process groups."""
        if self._closed:
            return
        try:
            self.wait()
        finally:
            self._closed = True
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            if self._async_group is not None:
                import torch.distributed as dist

                dist.destroy_process_group(self._async_group)
                self._async_group = None

    def __enter__(self) -> "CheckpointManager":
        if self._closed:
            raise RuntimeError("CheckpointManager is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def _read_manifest(self, path: str | Path | None, expected_compatibility: Mapping | None,
                       *, reshard: bool = False) -> tuple[Path, dict]:
        if expected_compatibility is not None and not isinstance(expected_compatibility, Mapping):
            raise TypeError("Expected checkpoint compatibility must be a JSON mapping")
        directory = self.directory if path is None else Path(path).resolve()
        latest = None
        if not (directory / "manifest.json").is_file():
            latest = read_latest_step(directory)
            directory = directory / filesystem.step_name(latest)
        manifest = filesystem.read_json(directory / "manifest.json")
        if (set(manifest) != {"format", "format_version", "step", "world_size", "compatibility",
                              "metadata", "providers", "files", "backend"}
                or manifest["format"] != FORMAT or type(manifest["format_version"]) is not int
                or manifest["format_version"] != FORMAT_VERSION or manifest["backend"] != BACKEND
                or type(manifest["world_size"]) is not int
                or manifest["world_size"] < 1
                or directory.name != filesystem.step_name(manifest["step"])):
            raise ValueError("Checkpoint format, step or world size is invalid")
        if not reshard and manifest["world_size"] != self.world_size:
            raise ValueError("Checkpoint world size differs; use reshard=True for supported layout changes")
        if latest is not None and latest != manifest["step"]:
            raise ValueError("Checkpoint latest pointer and manifest disagree")
        if not isinstance(manifest["metadata"], dict) or not isinstance(manifest["compatibility"], dict):
            raise ValueError("Checkpoint metadata and compatibility must be objects")
        if (expected_compatibility is not None
                and metadata_digest(manifest["compatibility"]) != metadata_digest(expected_compatibility)):
            raise ValueError("Checkpoint compatibility contract differs")
        records = manifest["files"]
        if not isinstance(records, list) or not records:
            raise ValueError("Checkpoint manifest must cover DCP files")
        for item in records:
            if (not isinstance(item, dict) or set(item) != {"file", "size", "sha256"}
                    or type(item["file"]) is not str or not item["file"] or item["file"] in {".", ".."}
                    or "/" in item["file"] or "\\" in item["file"]
                    or type(item["size"]) is not int or item["size"] < 1
                    or type(item["sha256"]) is not str or len(item["sha256"]) != 64
                    or any(character not in "0123456789abcdef" for character in item["sha256"])):
                raise ValueError("Checkpoint DCP file record is invalid")
        names = [item["file"] for item in records]
        if names != sorted(set(names)) or ".metadata" not in names:
            raise ValueError("Checkpoint DCP file inventory is invalid")
        if [path.name for path in filesystem.data_files(directory / "data")] != names:
            raise ValueError("Checkpoint DCP files differ from the published inventory")
        for item in records[self.rank::self.world_size]:
            if filesystem.file_record(directory / "data" / item["file"]) != item:
                raise ValueError("Checkpoint DCP file size or checksum differs")
        return directory, manifest

    def open_weights(self, path: str | Path | None = None, *, provider: str = "store",
                     expected_compatibility: Mapping[str, Any] | None = None) -> CheckpointWeights:
        """Open committed compute weights by global identity without restoring a training store.

        All ranks in this manager open the same generation together. Subsequent
        rectangular reads use the shared filesystem independently on each rank.
        """
        self._begin()
        try:
            return open_checkpoint_weights(self, path, provider, expected_compatibility)
        finally:
            self._running = False

    def load(self, path: str | Path | None = None, *, states: Mapping[str, CheckpointState],
             expected_compatibility: Mapping[str, Any], reshard: bool = False,
             state_sources: Mapping[str, int | None] | None = None) -> CheckpointInfo:
        """Restore at a drained boundary, before constructing the training engine.

        ``reshard=True`` remaps explicitly global parameter/optimizer identities
        across supported parameter partitions, ownership and storage layouts
        while preserving optimizer mathematics. With a changed world size, every other provider
        needs an explicit ``state_sources`` entry: an old rank to restore or
        ``None`` to keep its caller-initialized state. Selected application
        states still require matching descriptors. No RNG/data policy is inferred.
        """
        self._begin()
        try:
            failure, agreement = None, None
            try:
                if type(reshard) is not bool:
                    raise TypeError("reshard must be a bool")
                if not isinstance(expected_compatibility, Mapping):
                    raise TypeError("Expected checkpoint compatibility must be a JSON mapping")
                if state_sources is not None and not reshard:
                    raise ValueError("state_sources requires reshard=True")
                providers, descriptors, registry = self._providers(states)
                directory, manifest = self._read_manifest(path, expected_compatibility, reshard=reshard)
                if metadata_digest(manifest["providers"]) != metadata_digest(registry):
                    raise ValueError("Checkpoint state provider registry differs")
                agreement = (str(directory), metadata_digest(manifest), reshard)
            except Exception as error:
                failure = error
            self._coordinate("read admission", failure, agreement=agreement)
            if reshard:
                from .resharding.restore import read_resharded

                providers, records = read_resharded(
                    self, directory, manifest, providers, descriptors, agreement, state_sources,
                )
            else:
                records = self._read_same_layout(directory, manifest, providers, descriptors, agreement)
            self._distributed_validation(providers, records, agreement)
            for name, provider in providers.items():
                failure = None
                try:
                    provider.load_state_dict(records[name]["state"])
                except Exception as error:
                    failure = error
                self._coordinate(f"apply {name!r}", failure, agreement=agreement)
            return CheckpointInfo(manifest["step"], directory, manifest["metadata"])
        finally:
            self._running = False

    def _read_same_layout(self, directory: Path, manifest: dict, providers: dict,
                          descriptors: dict, agreement: Any) -> dict:
        # DCP writes into supplied tensor storage. Allocate from saved
        # metadata, independently of live providers and their current shapes.
        failure = None
        try:
            staging = dcp_backend.prepare_load(directory / "data", rank=self.rank)
        except Exception as error:
            failure = error
        self._coordinate("staging preparation", failure, agreement=agreement)
        failure = None
        try:
            payload = dcp_backend.load(staging, process_group=self.control_group)
            if (not isinstance(payload, dict)
                    or set(payload) != {"format", "format_version", "rank", "step", "states"}
                    or payload["format"] != FORMAT or type(payload["format_version"]) is not int
                    or payload["format_version"] != FORMAT_VERSION or type(payload["rank"]) is not int
                    or payload["rank"] != self.rank or type(payload["step"]) is not int
                    or payload["step"] != manifest["step"] or not isinstance(payload["states"], dict)
                    or set(payload["states"]) != set(providers)):
                raise ValueError("Checkpoint rank payload differs from its manifest")
            records = payload["states"]
            for name, provider in providers.items():
                record = records[name]
                if not isinstance(record, dict) or set(record) != {"descriptor", "state"}:
                    raise ValueError(f"Checkpoint state record {name!r} is invalid")
                descriptor = record["descriptor"]
                expected = descriptors[name]
                if (not isinstance(descriptor, dict) or set(descriptor) != set(expected)
                        or descriptor["kind"] != expected["kind"] or type(descriptor["version"]) is not int
                        or descriptor["version"] != expected["version"]):
                    raise ValueError(f"Checkpoint state schema differs for {name!r}")
                if metadata_digest(descriptor["logical"]) != metadata_digest(expected["logical"]):
                    raise ValueError(f"Checkpoint logical state differs for {name!r}")
                if metadata_digest(descriptor["layout"]) != metadata_digest(expected["layout"]):
                    raise ValueError(f"Checkpoint physical layout differs for {name!r}; use reshard=True for supported layout changes")
                self._validate_provider(provider, record["state"], manifest["step"])
        except Exception as error:
            failure = error
        self._coordinate("read validation", failure, agreement=agreement)
        return records


__all__ = ("CheckpointManager", "read_latest_step")

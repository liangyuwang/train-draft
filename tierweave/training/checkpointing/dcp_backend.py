"""PyTorch DCP storage for isolated, explicitly rank-local CPU snapshots.

DCP owns tensor serialization, file layout, metadata and collective I/O plans.
A small tree description preserves tuple/list/empty-container distinctions while
every tensor remains a native DCP tensor. Rank namespaces prevent replica
deduplication from merging distinct shards or random streams. Metadata-only
catalogues and selective tensor reads support reshard planners without changing
the persisted format or loading every source tensor into memory.
"""
from __future__ import annotations

from concurrent.futures import Future
from collections.abc import Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .contracts import CheckpointError, validate_state_tree
from .tensor_references import TensorRead, TensorReference


def _rank_key(rank: int) -> str:
    if type(rank) is not int or rank < 0:
        raise ValueError("Checkpoint rank must be a nonnegative integer")
    return f"rank_{rank:05d}"


def _encode(payload: Any) -> dict[str, Any]:
    import torch

    validate_state_tree(payload)
    tensors = {}

    def visit(value: Any) -> list:
        if isinstance(value, torch.Tensor):
            if value.layout != torch.strided or value.is_quantized or value.is_nested:
                raise ValueError("DCP checkpoint tensors must be ordinary dense strided tensors")
            slot = f"{len(tensors):08d}"
            tensors[slot] = value
            return ["tensor", slot]
        if type(value) is dict:
            return ["dict", [[key, visit(item)] for key, item in value.items()]]
        if type(value) in (tuple, list):
            return ["tuple" if type(value) is tuple else "list", [visit(item) for item in value]]
        return ["scalar", value]

    structure = json.dumps(visit(payload), allow_nan=False, separators=(",", ":"))
    return {"structure": structure, "tensors": tensors}


def _decode(record: dict[str, Any], *, metadata_only: bool = False) -> Any:
    if set(record) != {"structure", "tensors"} or type(record["structure"]) is not str:
        raise ValueError("DCP checkpoint tree record is invalid")
    tensors, used = record["tensors"], set()
    if metadata_only and any(not isinstance(value, TensorReference) for value in tensors.values()):
        raise ValueError("Checkpoint catalogue tensor slots require metadata references")

    def visit(node: Any) -> Any:
        if type(node) is not list or len(node) != 2 or type(node[0]) is not str:
            raise ValueError("DCP checkpoint tree node is invalid")
        kind, value = node
        if kind == "tensor":
            if type(value) is not str or value not in tensors or value in used:
                raise ValueError("DCP checkpoint tensor reference is missing or repeated")
            used.add(value)
            return tensors[value]
        if kind == "scalar":
            if value is not None and type(value) not in (str, int, float, bool):
                raise ValueError("DCP checkpoint scalar node is invalid")
            validate_state_tree(value)
            return value
        if kind in ("list", "tuple") and type(value) is list:
            items = [visit(item) for item in value]
            return tuple(items) if kind == "tuple" else items
        if kind == "dict" and type(value) is list:
            result = {}
            for pair in value:
                if (type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str
                        or pair[0] in result):
                    raise ValueError("DCP checkpoint dictionary entry is invalid")
                result[pair[0]] = visit(pair[1])
            return result
        raise ValueError("DCP checkpoint tree node kind is invalid")

    result = visit(json.loads(record["structure"]))
    if used != set(tensors):
        raise ValueError("DCP checkpoint contains unreferenced tensor slots")
    if not metadata_only:
        validate_state_tree(result)
    return result


def _save_planner(rank: int) -> Any:
    """Build the shared public planning adapter without importing Torch eagerly."""
    import torch.distributed.checkpoint as dcp

    class SnapshotPlanner(dcp.DefaultSavePlanner):
        def set_up_planner(self, state_dict, storage_meta=None, is_coordinator=False):
            # This public hook executes inside DCP's coordinated planning phase,
            # so a bad local tree cannot leave other ranks waiting in DCP.save.
            encoded = {"rank_state": {_rank_key(rank): _encode(state_dict["rank_state"])}}
            super().set_up_planner(encoded, storage_meta, is_coordinator)

    return SnapshotPlanner()


def save(directory: str | Path, payload: Any, *, rank: int, process_group: Any = None) -> None:
    """Save through DCP; conversion failures are coordinated by its planner."""
    import torch.distributed.checkpoint as dcp

    try:
        dcp.save({"rank_state": payload}, process_group=process_group,
                 storage_writer=dcp.FileSystemWriter(directory, sync_files=True, overwrite=True),
                 planner=_save_planner(rank))
    except (Exception, dcp.CheckpointException) as error:
        # CheckpointException derives directly from BaseException in PyTorch 2.5.
        # Do not broaden this handler to unrelated process-control exceptions.
        raise CheckpointError(f"DCP save failed: {error}") from error


def async_save(directory: str | Path, payload: Any, *, rank: int,
               process_group: Any = None) -> Future:
    """Submit an owned CPU snapshot to PyTorch's asynchronous writer.

    The caller must have finished staging and validation, and must not mutate
    this payload until completion. DCP retains it while saving. The writer's
    public AsyncStager hook reuses that snapshot without another tree traversal
    or implicit staging allocation. It does not make live-state capture async.

    Distributed callers require a group isolated from training collectives.
    Submission/resource failures before every rank starts DCP are fatal to the
    operation; this adapter cannot cancel collectives already running elsewhere.
    """
    import torch.distributed.checkpoint as dcp

    class OwnedSnapshotWriter(dcp.FileSystemWriter):
        @property
        def should_synchronize_after_execute(self):
            return False

        def stage(self, state_dict):
            return state_dict

        def synchronize_staging(self):
            pass

    try:
        result = dcp.async_save({"rank_state": payload}, process_group=process_group,
            storage_writer=OwnedSnapshotWriter(directory, sync_files=True, overwrite=True),
            planner=_save_planner(rank))
        # Newer public DCP APIs may return separate staging/upload completions.
        # Our stage() is synchronous identity, so only upload remains pending.
        return getattr(result, "upload_completion", result)
    except (Exception, dcp.CheckpointException) as error:
        raise CheckpointError(f"DCP async save submission failed: {error}") from error


def wait_save(future: Future) -> Any:
    """Wait for DCP upload, normalizing its BaseException-derived error type."""
    import torch.distributed.checkpoint as dcp

    try:
        return future.result()
    except (Exception, dcp.CheckpointException) as error:
        raise CheckpointError(f"DCP async save failed: {error}") from error


@dataclass
class _Staging:
    reader: Any
    state: dict[str, Any]
    rank_key: str


def prepare_load(directory: str | Path, *, rank: int) -> _Staging:
    """Read saved metadata and allocate independent CPU storage, without collectives.

    The manager must coordinate failures from this phase before calling load.
    Shapes and keys come from saved metadata, never the current live state, so
    unexpected checkpoint tensors remain visible to provider validation.
    """
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata

    key = _rank_key(rank)
    reader = dcp.FileSystemReader(directory)
    metadata = reader.read_metadata()
    prefix = f"rank_state.{key}."
    tensor_prefix = prefix + "tensors."
    tensors, structure_present = {}, False
    for name, item in metadata.state_dict_metadata.items():
        if not name.startswith(prefix):
            continue
        if name == prefix + "structure" and isinstance(item, BytesStorageMetadata):
            structure_present = True
        elif name.startswith(tensor_prefix) and isinstance(item, TensorStorageMetadata):
            slot = name[len(tensor_prefix):]
            if (item.properties.layout != torch.strided
                    or any(type(size) is not int or size < 0 for size in item.size)
                    or len(item.chunks) != 1
                    or tuple(item.chunks[0].offsets) != (0,) * len(item.size)
                    or tuple(item.chunks[0].sizes) != tuple(item.size)):
                raise ValueError("DCP checkpoint tensor metadata is not a complete dense local tensor")
            tensors[slot] = torch.empty(item.size, dtype=item.properties.dtype, device="cpu")
        else:
            raise ValueError("DCP checkpoint contains an unexpected rank-state field")
    if (not structure_present
            or sorted(tensors) != [f"{index:08d}" for index in range(len(tensors))]):
        raise ValueError("DCP checkpoint rank state or tensor slots are incomplete")
    return _Staging(reader, {"rank_state": {key: {"structure": "", "tensors": tensors}}}, key)


def load(staging: _Staging, *, process_group: Any = None) -> Any:
    """Let DCP fill isolated staging, then reconstruct the complete saved tree."""
    import torch.distributed.checkpoint as dcp

    try:
        dcp.load(staging.state, storage_reader=staging.reader, process_group=process_group)
        return _decode(staging.state["rank_state"][staging.rank_key])
    except (Exception, dcp.CheckpointException) as error:
        raise CheckpointError(f"DCP load failed: {error}") from error


@dataclass
class _CatalogueStaging:
    reader: Any
    state: dict[str, Any]
    references: Mapping[str, TensorReference]
    world_size: int


def _rank_references(metadata: Any, rank: int) -> dict[str, TensorReference]:
    """Validate the saved dense tensor inventory without allocating payloads."""
    import torch
    from torch.distributed.checkpoint.metadata import BytesStorageMetadata, TensorStorageMetadata

    prefix = f"rank_state.{_rank_key(rank)}."
    tensor_prefix = prefix + "tensors."
    tensors, structure_present = {}, False
    for name, item in metadata.state_dict_metadata.items():
        if not name.startswith(prefix):
            continue
        if name == prefix + "structure" and isinstance(item, BytesStorageMetadata):
            structure_present = True
        elif name.startswith(tensor_prefix) and isinstance(item, TensorStorageMetadata):
            if (item.properties.layout != torch.strided
                    or any(type(size) is not int or size < 0 for size in item.size)
                    or len(item.chunks) != 1
                    or tuple(item.chunks[0].offsets) != (0,) * len(item.size)
                    or tuple(item.chunks[0].sizes) != tuple(item.size)):
                raise ValueError("DCP checkpoint tensor metadata is not a complete dense local tensor")
            slot = name[len(tensor_prefix):]
            tensors[slot] = TensorReference(rank, slot, tuple(item.size),
                                           str(item.properties.dtype).removeprefix("torch."))
        else:
            raise ValueError("DCP checkpoint contains an unexpected rank-state field")
    if (not structure_present
            or sorted(tensors) != [f"{index:08d}" for index in range(len(tensors))]):
        raise ValueError("DCP checkpoint rank state or tensor slots are incomplete")
    return tensors


def prepare_catalogue(directory: str | Path, *, world_size: int) -> _CatalogueStaging:
    """Prepare a metadata-only view of every saved rank; no collective or tensor allocation.

    ``world_size`` is the saved world size. Current readers may use a different
    process count. Every current rank must subsequently call ``load_catalogue``.
    """
    import torch.distributed.checkpoint as dcp

    if type(world_size) is not int or world_size < 1:
        raise ValueError("Saved checkpoint world size must be a positive integer")
    reader = dcp.FileSystemReader(directory)
    metadata = reader.read_metadata()
    state, references = {}, {}
    for rank in range(world_size):
        state[f"rank_state.{_rank_key(rank)}.structure"] = ""
        references.update((ref.fqn, ref) for ref in _rank_references(metadata, rank).values())
    if set(metadata.state_dict_metadata) != set(state) | set(references):
        raise ValueError("DCP checkpoint rank namespaces differ from the saved world size")
    return _CatalogueStaging(reader, state, MappingProxyType(references), world_size)


def load_catalogue(staging: _CatalogueStaging, *, process_group: Any = None) -> dict[int, Any]:
    """Read scalar/container metadata, replacing tensor leaves with references."""
    import torch.distributed.checkpoint as dcp

    try:
        dcp.load(staging.state, storage_reader=staging.reader, process_group=process_group,
                 planner=dcp.DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False))
        return {rank: _decode({
            "structure": staging.state[f"rank_state.{_rank_key(rank)}.structure"],
            "tensors": {ref.slot: ref for ref in staging.references.values() if ref.rank == rank},
        }, metadata_only=True) for rank in range(staging.world_size)}
    except (Exception, dcp.CheckpointException) as error:
        raise CheckpointError(f"DCP catalogue load failed: {error}") from error


@dataclass
class _ReadStaging:
    reader: Any
    state: dict[str, Any]
    requests: Mapping[str, TensorRead]


def prepare_reads(catalogue: _CatalogueStaging, requests: Mapping[str, TensorRead], *,
                  destinations: Mapping[str, Any] | None = None) -> _ReadStaging:
    """Allocate only requested CPU rectangles, validating every source first.

    Preparation is noncollective so a manager can exchange errors before DCP
    execution. Empty requests still participate in ``load_reads`` on the current
    world. Filesystem readers may decode a complete saved tensor chunk before
    extracting a region; this bounds destinations, not storage-reader scratch.
    """
    import torch

    if not isinstance(requests, Mapping):
        raise TypeError("Checkpoint tensor reads must be a mapping")
    requests = dict(requests)
    for key, request in requests.items():
        if type(key) is not str or not key or not isinstance(request, TensorRead):
            raise TypeError("Checkpoint tensor reads require string keys and TensorRead values")
        if catalogue.references.get(request.reference.fqn) != request.reference:
            raise ValueError("Checkpoint tensor reference is not in the source catalogue")
        if not isinstance(getattr(torch, request.reference.dtype, None), torch.dtype):
            raise ValueError("Checkpoint tensor reference has an unsupported dtype")
    # A multi-source restore owns an independent target buffer and binds
    # disjoint views of it so fragmented reads need no second payload buffer.
    state = dict(destinations or {})
    if not state.keys() <= requests.keys():
        raise ValueError("Checkpoint read destination has no request")
    for key, view in state.items():
        request = requests[key]
        if (not isinstance(view, torch.Tensor) or view.device.type != "cpu" or view.layout != torch.strided
                or view.dtype != getattr(torch, request.reference.dtype) or tuple(view.shape) != request.lengths):
            raise ValueError("Checkpoint read destination geometry or dtype differs from its request")
    for key, request in requests.items():
        if key not in state:
            state[key] = torch.empty(request.lengths, dtype=getattr(torch, request.reference.dtype), device="cpu")
    return _ReadStaging(catalogue.reader, state, MappingProxyType(requests))


def _read_item(key: str, request: TensorRead) -> Any:
    import torch
    from torch.distributed.checkpoint.metadata import MetadataIndex
    from torch.distributed.checkpoint.planner import LoadItemType, ReadItem

    ref = request.reference
    zeros = (0,) * len(ref.shape)
    return ReadItem(type=LoadItemType.TENSOR, dest_index=MetadataIndex(key),
                    dest_offsets=torch.Size(zeros), storage_index=MetadataIndex(ref.fqn, zeros, 0),
                    storage_offsets=torch.Size(request.offsets), lengths=torch.Size(request.lengths))


def read_local(catalogue: _CatalogueStaging, request: TensorRead) -> Any:
    """Read one CPU rectangle independently after collective catalogue admission."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.planner import LoadPlan

    staging = prepare_reads(catalogue, {"value": request})
    planner = dcp.DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False)
    planner.set_up_planner(staging.state)
    # load_catalogue has bound the immutable generation's storage metadata.
    # Local inference ranks can ask for different rectangles in any order.
    staging.reader.read_data(LoadPlan([_read_item("value", request)]), planner).wait()
    return staging.state["value"]


def _read_planner(requests: Mapping[str, TensorRead]) -> Any:
    """Use public DCP read items to map source rectangles to independent targets."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.planner import LoadPlan

    class SelectivePlanner(dcp.DefaultLoadPlanner):
        def __init__(self):
            super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)

        def create_local_plan(self):
            # The reader obtains metadata again during load. Reject a changed
            # inventory before resolving any user-supplied target tensor.
            checked = {}
            items = []
            for key, request in requests.items():
                ref = request.reference
                if ref.rank not in checked:
                    checked[ref.rank] = _rank_references(self.metadata, ref.rank)
                if checked[ref.rank].get(ref.slot) != ref:
                    raise ValueError("Checkpoint tensor metadata changed after catalogue preparation")
                items.append(_read_item(key, request))
            return LoadPlan(items)

        def resolve_tensor(self, read_item):
            return self.state_dict["reads"][read_item.dest_index.fqn]

    return SelectivePlanner()


def load_reads(staging: _ReadStaging, *, process_group: Any = None) -> dict[str, Any]:
    """Collectively fill selective staging; no live model tensors are supplied."""
    import torch.distributed.checkpoint as dcp

    try:
        # DCP requires matching top-level keys. The selective planner owns the
        # rank-local fragments, including an empty mapping on idle readers.
        dcp.load({"reads": staging.state}, storage_reader=staging.reader, process_group=process_group,
                 planner=_read_planner(staging.requests))
        return staging.state
    except (Exception, dcp.CheckpointException) as error:
        raise CheckpointError(f"DCP selective load failed: {error}") from error


__all__ = ("save", "async_save", "wait_save", "prepare_load", "load", "prepare_catalogue",
           "load_catalogue", "prepare_reads", "load_reads", "read_local")

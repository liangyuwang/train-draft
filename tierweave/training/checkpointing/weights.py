"""Project a published ParameterStore checkpoint onto its canonical compute weights."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from ...resharding.layout import Layout, Slot
from . import dcp_backend
from .contracts import metadata_digest
from .resharding.metadata import catalogue_stores, checkpoint_backings
from .resharding.restore import _audit_replicas, read_source_catalogue
from .resharding.transfers import source_layout
from .tensor_references import TensorRead


@dataclass(frozen=True)
class CheckpointWeights:
    """Stable source generation. read(slot, local_offset, extent) returns a CPU tensor."""

    step: int
    layout: Layout
    read: Callable[[Slot, tuple[int, ...], tuple[int, ...]], Any]


def open_checkpoint_weights(manager, path, provider, expected_compatibility) -> CheckpointWeights:
    failure, agreement = None, None
    try:
        directory, manifest = manager._read_manifest(path, expected_compatibility, reshard=True)
        providers = {item["name"]: item for item in manifest["providers"]}
        if (not isinstance(provider, str) or provider not in providers
                or providers[provider]["kind"] != "tierweave.parameter_store"):
            raise ValueError("Compute weights require a named ParameterStore checkpoint provider")
        agreement = (str(directory), metadata_digest(manifest), provider)
    except Exception as error:
        failure = error
    packets = manager._coordinate("weight source admission", failure, agreement=agreement,
                                  record=manager.max_staging_bytes)
    catalogue, payloads = read_source_catalogue(manager, directory, manifest, providers, agreement)
    failure = None
    try:
        records = [payloads[rank]["states"][provider] for rank in range(manifest["world_size"])]
        _, _, ranks = catalogue_stores([record["descriptor"] for record in records])
        checks, bindings = [], []
        for _, field, names in checkpoint_backings(enumerate(records), ranks, step=manifest["step"]):
            checks.append(field)
            bindings.append((field, {Slot(ref.rank, key): ref for ref, key in names.items()}))
        layout, references = source_layout(bindings)
    except Exception as error:
        failure = error
    manager._coordinate("weight layout validation", failure, agreement=agreement)
    _audit_replicas(manager, catalogue, checks, tuple(packet["record"] for packet in packets), agreement)
    budget = manager.max_staging_bytes

    def read(slot, offset, extent):
        request = TensorRead(references[slot], offset, extent)
        if budget is not None and request.nbytes > budget:
            raise ValueError("Checkpoint weight rectangle exceeds the staging budget")
        return dcp_backend.read_local(catalogue, request)

    return CheckpointWeights(manifest["step"], layout, read)

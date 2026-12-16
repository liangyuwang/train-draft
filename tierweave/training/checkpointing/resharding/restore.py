"""Coordinate metadata planning, replica audits and isolated reshard staging.

Only metadata and fingerprints cross the control group. Source tensors are read
in bounded batches for replica validation, then each rank reads its own target
state. No provider is applied until all ranks validate every staged state.
"""
from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import Any

from .. import dcp_backend
from ..contracts import metadata_digest
from ..store import ParameterStoreState
from ..tensor_references import TensorRead, TensorReference
from .contracts import TensorAssembly


def _references(tree: Any) -> tuple[TensorReference, ...]:
    found = {}

    def visit(value: Any) -> None:
        if isinstance(value, TensorReference):
            found[value] = None
        elif isinstance(value, dict):
            for child in value.values():
                visit(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                visit(child)

    visit(tree)
    return tuple(found)


def _materialize(tree: Any, tensors: Mapping[TensorReference, Any]) -> Any:
    if isinstance(tree, TensorReference):
        return tensors[tree]
    if isinstance(tree, dict):
        return {key: _materialize(value, tensors) for key, value in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(_materialize(value, tensors) for value in tree)
    return tree


def _check_budget(manager: Any, references: tuple[TensorReference | TensorAssembly, ...]) -> None:
    size = sum(reference.nbytes for reference in references)
    if manager.max_staging_bytes is not None and size > manager.max_staging_bytes:
        raise ValueError(f"Checkpoint restore staging budget exceeded: {size} > {manager.max_staging_bytes} bytes")


def _read(manager: Any, catalogue: Any, references: tuple[TensorReference | TensorAssembly, ...],
          agreement: Any, phase: str) -> dict[TensorReference | TensorAssembly, Any]:
    import torch

    failure = None
    try:
        _check_budget(manager, references)
        requests, destinations, result = {}, {}, {}
        for index, reference in enumerate(references):
            key = f"tensor{index:08d}"
            if isinstance(reference, TensorAssembly):
                output = torch.empty(reference.shape, dtype=getattr(torch, reference.dtype), device="cpu")
                result[reference] = output
                for part, (read, origin) in enumerate(reference.fragments):
                    part_key = f"{key}_{part}"
                    requests[part_key] = read
                    if isinstance(origin, int):
                        flat = output.view(-1).narrow(0, origin, prod(read.lengths))
                        destinations[part_key] = flat.view(read.lengths)
                    else:
                        slices = tuple(slice(start, start + size) for start, size in zip(origin, read.lengths))
                        destinations[part_key] = output[slices]
            else:
                requests[key] = TensorRead(reference)
        staging = dcp_backend.prepare_reads(catalogue, requests, destinations=destinations)
    except Exception as error:
        failure = error
    manager._coordinate(f"{phase} preparation", failure, agreement=agreement)
    failure = None
    try:
        values = dcp_backend.load_reads(staging, process_group=manager.control_group)
        for index, reference in enumerate(references):
            if isinstance(reference, TensorReference):
                result[reference] = values[f"tensor{index:08d}"]
    except Exception as error:
        failure = error
    manager._coordinate(f"{phase} read", failure, agreement=agreement)
    return result


def _batches(references: tuple[TensorReference, ...], budget: int | None) -> list[tuple[TensorReference, ...]]:
    # Bound retained validation payloads, not FileSystemReader decode scratch.
    # An individual larger tensor remains one batch and must fit the user's cap.
    limit = 64 << 20 if budget is None else min(64 << 20, budget)
    batches, batch, size = [], [], 0
    for reference in references:
        amount = reference.nbytes
        if batch and size + amount > limit:
            batches.append(tuple(batch))
            batch, size = [], 0
        batch.append(reference)
        size += amount
    if batch:
        batches.append(tuple(batch))
    return batches


def _audit_replicas(manager: Any, catalogue: Any, checks: tuple[Any, ...],
                    budgets: tuple[int | None, ...], agreement: Any) -> None:
    from ...state.snapshots import _tensor_fingerprint

    failure = None
    try:
        # Single-source tensors are validated when loaded into target staging;
        # checksums already cover their persisted bytes. Only replicas need an
        # extra read/comparison, including copies the new layout does not own.
        checks = tuple(check for check in checks if len(check.references) > 1)
        references = tuple(sorted({ref for check in checks for ref in check.references},
                                  key=lambda ref: (ref.rank, ref.slot)))
        batches = [_batches(references[rank::manager.world_size], budgets[rank])
                   for rank in range(manager.world_size)]
    except Exception as error:
        failure = error
    manager._coordinate("replica audit admission", failure, agreement=agreement)
    fingerprints = {}
    for wave in range(max(map(len, batches), default=0)):
        local = batches[manager.rank][wave] if wave < len(batches[manager.rank]) else ()
        values = _read(manager, catalogue, local, agreement, f"replica audit {wave}")
        failure, records = None, None
        try:
            records = [(ref.fqn, _tensor_fingerprint(value)) for ref, value in values.items()]
        except Exception as error:
            failure = error
        del values
        packets = manager._coordinate("replica fingerprints", failure, agreement=agreement, record=records)
        for packet in packets:
            fingerprints.update(packet["record"])
    failure = None
    try:
        for check in checks:
            expected = fingerprints[check.references[0].fqn]
            if any(fingerprints[ref.fqn] != expected for ref in check.references[1:]):
                raise ValueError(f"Checkpoint source replicas disagree for {check.identity!r}")
    except Exception as error:
        failure = error
    manager._coordinate("source replica validation", failure, agreement=agreement)


def read_source_catalogue(manager, directory, manifest, provider_names, agreement):
    """Load and verify all rank envelopes before interpreting provider-specific state."""
    failure = None
    try:
        catalogue = dcp_backend.prepare_catalogue(directory / "data", world_size=manifest["world_size"])
    except Exception as error:
        failure = error
    manager._coordinate("source catalogue preparation", failure, agreement=agreement)
    failure = None
    try:
        payloads = dcp_backend.load_catalogue(catalogue, process_group=manager.control_group)
        for rank, payload in payloads.items():
            if (not isinstance(payload, dict)
                    or set(payload) != {"format", "format_version", "rank", "step", "states"}
                    or payload["format"] != manifest["format"]
                    or type(payload["format_version"]) is not int
                    or payload["format_version"] != manifest["format_version"]
                    or type(payload["rank"]) is not int or payload["rank"] != rank
                    or type(payload["step"]) is not int or payload["step"] != manifest["step"]
                    or not isinstance(payload["states"], dict) or set(payload["states"]) != set(provider_names)):
                raise ValueError("Checkpoint source rank payload differs from its manifest")
    except Exception as error:
        failure = error
    manager._coordinate("source catalogue validation", failure, agreement=agreement)
    return catalogue, payloads


def read_resharded(manager: Any, directory: Any, manifest: dict, providers: dict,
                   descriptors: dict, agreement: Any,
                   state_sources: Mapping[str, int | None] | None) -> tuple[dict, dict]:
    """Plan and validate all state; the manager retains responsibility for apply."""
    from .planner import plan_store_reshard

    failure, sources, active = None, {}, None
    try:
        if state_sources is not None and not isinstance(state_sources, Mapping):
            raise TypeError("state_sources must map provider names to saved ranks or None")
        supplied = dict(state_sources or {})
        if set(supplied) - set(providers):
            raise ValueError("state_sources references an unknown provider")
        for name, provider in providers.items():
            if isinstance(provider, ParameterStoreState):
                if name in supplied:
                    raise ValueError("ParameterStoreState is mapped by logical identity, not state_sources")
                continue
            if name not in supplied and manifest["world_size"] != manager.world_size:
                raise ValueError(f"Changed world size requires explicit state_sources for {name!r}")
            source = supplied.get(name, manager.rank)
            if source is not None and (type(source) is not int or not 0 <= source < manifest["world_size"]):
                raise ValueError(f"Invalid saved rank in state_sources for {name!r}")
            sources[name] = source
        active = tuple(name for name in providers if name not in sources or sources[name] is not None)
    except Exception as error:
        failure = error
    packets = manager._coordinate("reshard target admission", failure, agreement=(agreement, active),
        record={"descriptors": descriptors, "budget": manager.max_staging_bytes})
    selected = {name: providers[name] for name in active}
    catalogue, payloads = read_source_catalogue(manager, directory, manifest, providers, agreement)
    failure, signature = None, None
    plans, trees, checks, references = {}, {}, [], {}
    try:
        for name, provider in selected.items():
            source_records = [payloads[rank]["states"][name] for rank in range(manifest["world_size"])]
            if isinstance(provider, ParameterStoreState):
                for record in source_records:
                    provider.validate_checkpoint_step(manifest["step"], record["state"])
                plan = plan_store_reshard(source_records, provider,
                    [packet["record"]["descriptors"][name] for packet in packets])
                plans[name] = plan
                checks.extend(plan.checks)
                for ref in plan.references:
                    references[ref] = None
            else:
                record = source_records[sources[name]]
                if (not isinstance(record, dict) or set(record) != {"descriptor", "state"}
                        or metadata_digest(record["descriptor"]) != metadata_digest(descriptors[name])):
                    raise ValueError(f"Checkpoint selected source descriptor differs for {name!r}")
                trees[name] = record["state"]
                for ref in _references(trees[name]):
                    references[ref] = None
        _check_budget(manager, tuple(references))
        signature = metadata_digest([[ref.fqn for ref in check.references] for check in checks])
    except Exception as error:
        failure = error
    manager._coordinate("reshard planning", failure, agreement=(agreement, signature))
    _audit_replicas(manager, catalogue, tuple(checks),
                    tuple(packet["record"]["budget"] for packet in packets), agreement)
    values = _read(manager, catalogue, tuple(references), agreement, "target state")
    failure, records = None, {}
    try:
        for name, provider in selected.items():
            state = plans[name].materialize(values) if name in plans else _materialize(trees[name], values)
            manager._validate_provider(provider, state, manifest["step"])
            records[name] = {"descriptor": descriptors[name], "state": state}
    except Exception as error:
        failure = error
    manager._coordinate("resharded state validation", failure, agreement=agreement)
    return selected, records


__all__ = ("read_resharded",)

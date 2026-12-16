"""Translate training parameter semantics to shared geometry and DCP reads."""
from __future__ import annotations

from collections import defaultdict
from math import prod

from ....resharding.layout import Layout, Slot, TensorLayout
from ....resharding.planner import plan_reshard
from ...optimizers.adamw import AdamWOptimizer
from ...state.field_coordinates import field_pieces
from ..contracts import metadata_digest
from ..tensor_references import TensorRead
from .contracts import TensorAssembly, TensorRegion


def _by_identity(parameters):
    groups = defaultdict(dict)
    for (identity, region), signature in parameters.items():
        groups[identity][region] = signature
    return groups


def _partition_signature(region, definition, signature):
    # Distributed optimizer fields have separate global unit declarations.
    # Their exact mathematics, unit ranges, field shapes and epochs are checked
    # by the store planner independently of the parameter's storage partition.
    if "optimizer_unit" in definition:
        return signature
    optimizer = definition.get("optimizer", {})
    states = optimizer.get("states", ())
    expected = {"first_moment", "second_moment"}
    if (optimizer.get("config", {}).get("kind") != AdamWOptimizer.kind
            or optimizer.get("recipe") != AdamWOptimizer.recipe
            or tuple(optimizer.get("math_shape", ())) != region.local_shape
            or len(states) != len(expected) or {spec["name"] for spec in states} != expected
            or any(tuple(spec["shape"]) != region.local_shape or spec["dtype"] != "float32" for spec in states)):
        raise ValueError("Changed parameter partitions require direct elementwise AdamW optimizer mathematics")
    # Strip only the shapes that the known elementwise rule changes.
    normalized = dict(definition, optimizer=dict(optimizer, math_shape=list(region.global_shape),
        states=[dict(spec, shape=list(region.global_shape)) for spec in states]))
    return (metadata_digest(normalized), *signature[1:])


def changed_partitions(source, target, source_ranks, target_ranks):
    groups, targets = _by_identity(source), _by_identity(target)
    if groups.keys() != targets.keys():
        raise ValueError("Resharding requires identical global parameters")
    changed = set()
    definitions = []
    for ranks in (source_ranks, target_ranks):
        definitions.append({marker: definition for entries, _, _ in ranks.values()
                            for marker, definition, _ in entries.values()})
    for identity, regions in groups.items():
        other = targets[identity]
        if regions.keys() == other.keys():
            if regions != other:
                raise ValueError("Resharding cannot change dtype, optimizer mathematics, device type or gradient precision")
            continue
        if len({region.global_shape for region in (*regions, *other)}) != 1:
            raise ValueError("Global parameters and TP/EP shard regions have different global shapes")
        signatures = set()
        for pieces, by_marker in zip((regions, other), definitions):
            for region, signature in pieces.items():
                signatures.add(_partition_signature(region, by_marker[identity, region], signature))
        if len(signatures) != 1:
            raise ValueError("Resharding cannot change parameter dtype, optimizer mathematics or gradient precision")
        changed.add(identity)
    return changed


def field_coordinates(marker, field, bounds=None, *, recipe=None):
    """Flat optimizer fields stay inside their original TP-local region."""
    identity, region = marker
    if field == "backing":
        return ("weight", identity), region
    identifier = (("master_weight", identity) if field == "master" else
                  ("optimizer_state", identity, recipe, field))
    if bounds is None:
        return identifier, region
    return (*identifier, repr(region)), TensorRegion((prod(region.local_shape),), 0, (tuple(bounds),))


def _flat_reads(reference, item):
    """Translate a flat planner copy into DCP rectangles in the actual saved shape."""
    start, length, offset = item.source_offset[0], item.extent[0], item.target_offset[0]
    if len(reference.shape) == 1:
        yield TensorRead(reference, (start,), (length,)), offset
        return
    # A whole tensor can be cut mid-row. Each box is contiguous in this
    # unsharded local shape, so the target advances by its element count.
    for piece in field_pieces(TensorRegion(reference.shape), start, start + length):
        yield TensorRead(reference, piece.local_offset, piece.extent), offset
        offset += prod(piece.extent)


def source_layout(bindings):
    """Build the source layout from fields and the physical slots exposed by this reader."""
    shards, metadata, references = defaultdict(list), {}, {}
    for field, slots in bindings:
        shards[field.identity].append(field.region.as_shard(slots))
        metadata[field.identity] = field.region.global_shape, field.references[0].dtype
        references.update(slots)
    return Layout(tuple(TensorLayout(key, *metadata[key], tuple(parts)) for key, parts in shards.items())), references


def parameter_transfers(selected, entries, changed, rank, *, sliced=False, target_slice=None):
    """Bind requested target fields to DCP rectangles and check their step counters."""
    sharded = target_slice is not None and target_slice.get("weight_partition") == "sharded"
    destinations, targets = {}, defaultdict(list)
    groups = defaultdict(list)
    for key, (marker, definition, mapping) in entries.items():
        identity, region = marker
        fields = [] if sharded or (sliced and selected[marker]["backing"] is None) else ["backing"]
        if mapping["master_present"]:
            fields.append("master")
            if (sliced or identity in changed) and "optimizer" in definition:
                fields.extend(item["name"] for item in definition["optimizer"]["states"])
        for field in fields:
            slot = Slot(rank, f"{field}/{key}")
            bounds, shape = None, region.local_shape
            if sliced and field != "backing":
                bounds = (0, prod(shape))
                if target_slice is not None:
                    bounds = target_slice["regions"][key]
                    shape = (bounds[1] - bounds[0],)
            recipe = definition.get("optimizer", {}).get("recipe")
            groups[field_coordinates(marker, field, bounds, recipe=recipe)].append(slot)
            destinations[slot] = (key, field, shape)
    for (tensor_id, region), slots in groups.items():
        targets[tensor_id].append(region.as_shard(slots))
    inputs, source_epochs = [], {}
    for saved in selected.values():
        for field in (saved["backing"], *saved["fields"]):
            if field is not None and field.identity in targets:
                ref = field.references[0]
                inputs.append((field, {Slot(ref.rank, ref.slot): ref}))
                if field is saved["backing"]:
                    source_epochs[ref] = (saved["version"], saved["optimizer_step"])
    source, by_slot = source_layout(inputs)
    target = Layout(tuple(TensorLayout(t.id, t.global_shape, t.dtype, tuple(targets[t.id])) for t in source.tensors))
    plan = plan_reshard(source, target)
    fragments, epochs = defaultdict(list), {}
    for item in plan.copies:
        reference = by_slot[item.source_slots[0]]
        key, field, _ = destinations[item.target_slot]
        if sliced and field != "backing":
            fragments[item.target_slot].extend(_flat_reads(reference, item))
            continue
        read = TensorRead(reference, item.source_offset, item.extent)
        fragments[item.target_slot].append((read, item.target_offset))
        if field == "backing":
            # A target entry has exactly one epoch even if it joins several sources.
            epoch = source_epochs[reference]
            if epochs.setdefault(key, epoch) != epoch:
                raise ValueError("Repartitioned parameter versions or optimizer steps disagree")
    values = defaultdict(dict)
    for slot, (key, field, shape) in destinations.items():
        pieces = fragments[slot]
        if not pieces:
            raise ValueError("Shared reshard plan omitted a checkpoint target")
        read, _ = pieces[0]
        whole = (shape == read.reference.shape and
                 all(part.reference == read.reference and part.offsets == origin for part, origin in pieces))
        values[key][field] = read.reference if whole else TensorAssembly(shape, read.reference.dtype, tuple(pieces))

    records = {}
    for key, (marker, _, mapping) in entries.items():
        fields = values[key]
        if sliced:
            saved = selected[marker]  # DP cuts preserve this TP-local region, even for empty ranks.
            version, step = saved["version"], saved["optimizer_step"]
            if not sharded and saved["backing"] is None:
                # Restore a replicated FP32 weight straight into its final destination.
                # The validated master intervals cover the local shape exactly once.
                reads = tuple((TensorRead(field.references[0]), field.region.ranges[0][0])
                              for field in saved["fields"] if field.identity[0] == "master_weight")
                fields["backing"] = TensorAssembly(marker[1].local_shape, "float32", reads)
        else:
            version, step = epochs[key]
        if target_slice is not None and not mapping["master_present"]:
            step = 0
        if sliced or marker[0] in changed:
            states = {name: fields[name] for name in mapping["local_state_names"]}
        else:
            states = selected[marker]["optimizer_state"] if mapping["master_present"] else {}
        records[key] = dict(version=version, optimizer_step=step, optimizer_state=states,
                            backing=None if sharded else fields["backing"], master=fields.get("master"))
    return records

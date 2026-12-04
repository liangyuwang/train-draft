"""Physical parameter views and bounded transfer allocations, without model math.

Navigation: packed_view verifies existing storage; split_packed exposes logical
views; allocate_layout_batch and copy_layout_tensors preserve packs in transit.
Recipes cache metadata; certified detached views are scoped to a lease or a
persistent pool slot. Temporary slot views never outlive their lease, and no
autograd leaves or parameter values are cached.
"""
from __future__ import annotations

from contextlib import nullcontext
from collections import OrderedDict
from typing import Any, Iterable, Mapping
from weakref import ref

from ..core.cache import VersionedDict
from ..core.parameter_layout import ParameterLayoutIndex
from .memory import AllocationRecipe
from .profiling import profile_span


def packed_view(tensors: Mapping[str, Any], layout: Any, *, strict: bool = True) -> Any | None:
    """Return a detached canonical view only when every logical region fits.

    Joining independent autograd leaves through the first member would lose
    gradients. This function intentionally returns no autograd connection;
    adapters must create one physical leaf and derive its logical views.
    """
    import torch

    # Mapping revisions do not certify tensor storage. Only a live runtime
    # owner promises that its current mapping cannot rebind/resize storage.
    owner_ref = getattr(tensors, "_stable_storage_owner", None)
    owner = None if owner_ref is None else owner_ref()
    cacheable = (isinstance(tensors, VersionedDict) and owner is not None
                 and not owner.released and owner.tensors is tensors)
    if cacheable:
        cache = getattr(tensors, "_packed_views", None)
        if cache is not None and cache[0] == tensors.revision:
            item = cache[1].get(layout.name)
            if item is not None and item[0] is layout:
                return item[1].detach()

    def fail(message: str):
        if strict:
            raise ValueError(f"Parameter layout {layout.name}: {message}")
        return None

    if any(member.key not in tensors for member in layout.members):
        return fail("missing logical members")
    first = tensors[layout.members[0].key]
    if not isinstance(first, torch.Tensor) or first.layout != torch.strided or first.device.type == "meta":
        return fail("requires materialized dense strided tensors")
    base = first.storage_offset() - layout.members[0].offset_elements
    storage = first.untyped_storage()
    for member in layout.members:
        tensor = tensors[member.key]
        if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
                or tuple(tensor.shape) != member.shape or not tensor.is_contiguous()
                or tensor.dtype != first.dtype or tensor.device != first.device
                or tensor.untyped_storage()._cdata != storage._cdata
                or tensor.storage_offset() != base + member.offset_elements):
            return fail(f"member {member.key!r} does not match contiguous physical storage")
    if base < 0 or (base + layout.numel) * first.element_size() > storage.nbytes():
        return fail("physical extent exceeds storage")
    if (storage.data_ptr() + base * first.element_size()) % layout.alignment_bytes:
        return fail("physical base does not satisfy alignment")
    result = first.detach().as_strided(layout.shape, layout.strides, base)
    if cacheable:
        cache = getattr(tensors, "_packed_views", None)
        if cache is None or cache[0] != tensors.revision:
            cache = (tensors.revision, {})
            tensors._packed_views = cache
        cache[1][layout.name] = (layout, result.detach())
    return result


def split_packed(tensor: Any, layout: Any) -> dict[str, Any]:
    """Expose canonical logical matrix views, preserving the physical graph."""
    import torch

    if (not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided
            or tuple(tensor.shape) != layout.shape or not tensor.is_contiguous()):
        raise ValueError(f"Parameter layout {layout.name}: expected contiguous canonical shape {layout.shape}")
    flat = tensor.view(-1)
    return {member.key: flat.narrow(0, member.offset_elements, member.numel).view(member.shape)
            for member in layout.members}


def complete_layouts(keys: Iterable[str], layouts: Iterable[Any]) -> tuple[Any, ...]:
    if isinstance(layouts, ParameterLayoutIndex):
        return layouts.complete(tuple(keys))
    available = set(keys)
    if not available:
        return ()
    return tuple(layout for layout in layouts if layout.key_set.issubset(available))


class LayoutTransferRecipe:
    """Compiled physical fields and lossless logical views; owns no payload data."""

    def __init__(self, templates: Mapping[str, Any], layouts: tuple[Any, ...], *, grouped: bool) -> None:
        import torch
        from ..core.parameter_layout import parameter_transfer_blocks

        self.keys = tuple(templates)
        self.layouts = layouts
        members = {key: layout for layout in layouts for key in layout.keys}
        physical = {}
        if grouped:
            descriptions = {key: (tensor.numel(), str(tensor.dtype).removeprefix("torch."))
                            for key, tensor in templates.items()}
            for key, count, dtype in parameter_transfer_blocks(descriptions, layouts):
                if key is None:
                    physical[object()] = torch.empty(count, device="meta", dtype=getattr(torch, dtype))
                elif key in members:
                    physical[key] = torch.empty(members[key].shape, device="meta", dtype=getattr(torch, dtype))
                else:
                    physical[key] = templates[key]
        else:
            for key, tensor in templates.items():
                layout = members.get(key)
                if layout is None:
                    physical[key] = tensor
                elif key == layout.first_key:
                    physical[key] = torch.empty(layout.shape, device="meta", dtype=tensor.dtype)
        self.allocation = AllocationRecipe.from_templates(physical)


def prepare_layout_transfer(pool: Any, templates: Mapping[str, Any], layouts: Iterable[Any], *,
                            group: str | None = None) -> LayoutTransferRecipe:
    """Bounded pool-scoped metadata cache, independent of source tensor values."""
    selected = complete_layouts(templates, layouts)
    signature = (group is not None, tuple((key, tuple(tensor.shape), tensor.dtype)
                                        for key, tensor in templates.items()), tuple(id(item) for item in selected))
    with pool.lock:
        cache = getattr(pool, "_layout_recipes", None)
        if cache is None:
            cache = pool._layout_recipes = OrderedDict()
        recipe = cache.get(signature)
        if recipe is None:
            recipe = LayoutTransferRecipe(templates, selected, grouped=group is not None)
            cache[signature] = recipe
            if len(cache) > 256:
                cache.popitem(last=False)
        else:
            cache.move_to_end(signature)
        return recipe


def allocate_layout_batch(pool: Any, templates: Mapping[str, Any], layouts: Iterable[Any], *,
                          copy: bool = False, group: str | None = None,
                          recipe: LayoutTransferRecipe | None = None) -> Any:
    """Reserve a fresh lease, reusing static geometry and persistent-slot views."""
    import torch

    if recipe is None:
        recipe = prepare_layout_transfer(pool, templates, layouts, group=group)
    selected = recipe.layouts
    if not selected:
        # Preserve the unmodified low-level allocator API for ordinary callers.
        return pool.allocate(templates, copy=copy, group=group)
    if copy and str(pool.device) == "cpu" and any(template.device.type != "cpu" for template in templates.values()):
        raise ValueError("CPU staging may only copy from a completed CPU tensor")
    batch = pool.allocate_recipe(recipe.allocation, group=group)
    try:
        def make_views():
            logical, canonical = dict(batch.tensors), {}
            for layout in selected:
                value = batch.tensors[layout.first_key]
                if value.data_ptr() % layout.alignment_bytes:
                    raise ValueError(f"Parameter layout {layout.name}: physical base does not satisfy alignment")
                logical.update(split_packed(value, layout))
                canonical[layout.name] = (layout, value.detach())
            return {key: logical[key] for key in recipe.keys}, canonical

        logical, canonical = pool.cached_views(batch, recipe, make_views)
        batch.tensors = VersionedDict(logical)
        batch.tensors._stable_storage_owner = ref(batch)
        batch.tensors._packed_views = (batch.tensors.revision, canonical)
        batch.canonical_views = {name: value for name, (_, value) in canonical.items()}
        if copy:
            span = (profile_span("staging.copy", "cpu_copy", bytes=batch.nbytes, group=group or "dynamic")
                    if str(pool.device) == "cpu" else nullcontext())
            with span:
                copy_layout_tensors(batch.tensors, templates, selected)
        return batch
    except BaseException:
        batch.release()
        raise


def copy_layout_tensors(targets: Mapping[str, Any], sources: Mapping[str, Any], layouts: Iterable[Any], *,
                        non_blocking: bool = False) -> None:
    """Copy one span per compatible complete pack; other values copy singly."""
    if set(targets) != set(sources):
        raise ValueError("Layout copy requires matching logical tensor keys")
    copied = set()
    for layout in complete_layouts(sources, layouts):
        source = packed_view(sources, layout, strict=False)
        target = packed_view(targets, layout, strict=False)
        if source is not None and target is not None:
            target.copy_(source, non_blocking=non_blocking)
            copied.update(layout.keys)
    for key, source in sources.items():
        if key not in copied:
            targets[key].copy_(source, non_blocking=non_blocking)


__all__ = ("packed_view", "split_packed", "complete_layouts", "LayoutTransferRecipe",
           "prepare_layout_transfer", "allocate_layout_batch", "copy_layout_tensors")

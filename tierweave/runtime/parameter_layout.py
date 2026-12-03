"""Physical parameter views and bounded transfer allocations, without model math.

Navigation: packed_view verifies existing storage; split_packed exposes logical
views; allocate_layout_batch and copy_layout_tensors preserve packs in transit.
No helper caches tensors or changes a parameter's optimizer identity.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Iterable, Mapping

from .profiling import profile_span


def packed_view(tensors: Mapping[str, Any], layout: Any, *, strict: bool = True) -> Any | None:
    """Return a detached canonical view only when every logical region fits.

    Joining independent autograd leaves through the first member would lose
    gradients. This function intentionally returns no autograd connection;
    adapters must create one physical leaf and derive its logical views.
    """
    import torch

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
    stride, strides = 1, []
    for dimension in reversed(layout.shape):
        strides.append(stride)
        stride *= dimension
    return first.detach().as_strided(layout.shape, tuple(reversed(strides)), base)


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
    available = set(keys)
    return tuple(layout for layout in layouts if set(layout.keys).issubset(available))


def allocate_layout_batch(pool: Any, templates: Mapping[str, Any], layouts: Iterable[Any], *,
                          copy: bool = False, group: str | None = None) -> Any:
    """Reserve one template per complete pack, then expose logical batch views."""
    import torch

    templates = dict(templates)
    selected = complete_layouts(templates, layouts)
    if not selected:
        return pool.allocate(templates, copy=copy, group=group)
    if copy and str(pool.device) == "cpu" and any(template.device.type != "cpu" for template in templates.values()):
        raise ValueError("CPU staging may only copy from a completed CPU tensor")
    members = {key: layout for layout in selected for key in layout.keys}
    physical = {}
    if group is not None:
        from ..core.parameter_layout import parameter_transfer_blocks

        descriptions = {key: (template.numel(), str(template.dtype).removeprefix("torch."))
                        for key, template in templates.items()}
        for key, count, dtype in parameter_transfer_blocks(descriptions, selected):
            if key is None:
                # Padding occupies the same typed slot and admission budget as
                # payloads, but is never exposed, copied, or treated as a parameter.
                physical[object()] = torch.empty(count, device="meta", dtype=getattr(torch, dtype))
            elif key in members:
                physical[key] = torch.empty(members[key].shape, device="meta", dtype=getattr(torch, dtype))
            else:
                physical[key] = templates[key]
    else:
        # Unpooled templates own separate allocations and have no preceding
        # typed-slot offset to align against.
        for key, template in templates.items():
            layout = members.get(key)
            if layout is None:
                physical[key] = template
            elif key == layout.keys[0]:
                physical[key] = torch.empty(layout.shape, device="meta", dtype=template.dtype)
    batch = pool.allocate(physical, group=group)
    try:
        logical = dict(batch.tensors)
        for layout in selected:
            logical.update(split_packed(batch.tensors[layout.keys[0]], layout))
        batch.tensors = {key: logical[key] for key in templates}
        for layout in selected:
            packed_view(batch.tensors, layout)  # Fail before any transfer if alignment is unsupported.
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


__all__ = ("packed_view", "split_packed", "complete_layouts", "allocate_layout_batch", "copy_layout_tensors")

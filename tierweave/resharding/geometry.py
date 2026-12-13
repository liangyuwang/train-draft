"""Intersections between axis-aligned boxes in logical element coordinates."""
from __future__ import annotations

from heapq import heappop, heappush
from typing import Iterator, Sequence


Coordinates = tuple[int, ...]
Box = tuple[Coordinates, Coordinates]  # origin, extent


def intersections(left: Sequence[Box], right: Sequence[Box] | None = None
                  ) -> Iterator[tuple[int, int, Coordinates, Coordinates]]:
    """Yield intersecting index pairs and rectangles, once per pair.

    With one collection, compare distinct boxes within it. With two, compare
    only across collections. All callers supply validated, equal-rank boxes.
    Sweep an axis with many distinct starts to avoid visiting disjoint strips.
    """
    if not left or (right is None and len(left) < 2) or (right is not None and not right):
        return
    dimensions = len(left[0][0])
    if dimensions == 0:
        # Each scalar box covers its sole element.
        for i in range(len(left)):
            peers = range(i + 1, len(left)) if right is None else range(len(right))
            for j in peers:
                yield i, j, (), ()
        return

    groups = (left,) if right is None else (left, right)
    axis = max(range(dimensions), key=lambda dim: len({
        origin[dim] for group in groups for origin, _ in group
    }))
    starts = sorted((origin[axis], side, index) for side, group in enumerate(groups)
                    for index, (origin, _) in enumerate(group))
    active: tuple[set[int], ...] = tuple(set() for _ in groups)
    ends: list[tuple[int, int, int]] = []
    for start, side, index in starts:
        while ends and ends[0][0] <= start:
            _, old_side, old_index = heappop(ends)
            active[old_side].remove(old_index)
        origin, extent = groups[side][index]
        other_side = 0 if right is None else 1 - side
        for peer in active[other_side]:
            other_origin, other_extent = groups[other_side][peer]
            begin = tuple(map(max, origin, other_origin))
            sizes = tuple(min(a + n, b + m) - first for a, n, b, m, first in
                          zip(origin, extent, other_origin, other_extent, begin))
            if all(size > 0 for size in sizes):
                if right is None or side == 1:
                    yield peer, index, begin, sizes
                else:
                    yield index, peer, begin, sizes
        active[side].add(index)
        heappush(ends, (start + extent[axis], side, index))

"""Eager calculation within a ready, single-owner optimizer group."""
from __future__ import annotations

from typing import Any

from .matrix_batch import matrix_batch_spans
from .registry import get_optimizer


def _calculate(request: tuple, mode: str, coefficient: Any) -> tuple:
    value, state, config, step = request
    algorithm = get_optimizer(config)
    if mode == "finish":
        return algorithm.finish(value, config, step), {}
    calculate = algorithm.prepare if mode == "prepare" else algorithm.update_direction
    return calculate(algorithm.scale_gradient(value, coefficient), state, config, step)


def _write_batch(items: tuple, mode: str, coefficient: Any) -> None:
    import torch

    # Only store-owned candidate buffers escape the chunk. Stacks, intermediates
    # and split results have no ownership of transfer slots or optimizer state.
    with torch.no_grad():
        requests, destinations = zip(*items)
        gradients, states, _, _ = zip(*requests)
        _, state, config, step = requests[0]
        values = torch.stack(gradients)
        packed_state = {name: torch.stack([member[name] for member in states]) for name in state}
        directions, new_states = _calculate((values, packed_state, config, step), mode, coefficient)
        for index, (target, target_state) in enumerate(destinations):
            target.copy_(directions[index])
            for name, updated in new_states.items():
                target_state[name].copy_(updated[index])


def eager_optimizer_math(requests: tuple, mode: str, coefficient: Any, destinations: tuple | list | None,
                         matrix_batch_bytes: int):
    import torch

    if not matrix_batch_bytes or destinations is None or len(requests) < 2:
        for request in requests:
            yield _calculate(request, mode, coefficient)
        return
    for start, stop, chunks in matrix_batch_spans(requests, mode, coefficient, destinations, matrix_batch_bytes):
        if not chunks:
            for i in range(start, stop):
                yield _calculate(requests[i], mode, coefficient)
            continue
        leaders = {chunk[0]: chunk for chunk in chunks}
        packed = {i for chunk in chunks for i in chunk}
        for index in range(start, stop):
            if index in leaders:
                indices = leaders[index]
                if destinations[index] is None:
                    for i in indices:
                        value, state, _, _ = requests[i]
                        destinations[i] = (torch.empty_like(value, dtype=torch.float32),
                                           {name: torch.empty_like(tensor) for name, tensor in state.items()})
                _write_batch(tuple((requests[i], destinations[i]) for i in indices), mode, coefficient)
            yield destinations[index] if index in packed else _calculate(requests[index], mode, coefficient)

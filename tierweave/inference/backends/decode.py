"""Prepared, local model-forward replay over a fixed cache and weight version."""
from __future__ import annotations

from functools import partial
from types import SimpleNamespace


def _forward(injection, slots, bindings, tokens, positions, *operands):
    # Executed only during native preparation. The model sees its ordinary
    # state interface, bound to device operations and the same position tensor
    # as the embedding. No live reservation or lease enters the capture.
    cache = {spec.key: SimpleNamespace(spec=spec, positions=positions, device=tokens.device,
                                       supports_attention=True, attention=attention)
             for spec, attention in bindings}
    parameters = {name: operands[index] for name, index in slots}
    return injection(parameters, tokens, kwargs={"positions": positions, "cache": cache})


class PreparedDecode:
    """One model graph per admitted batch size, sharing stable pages and weights."""

    def __init__(self):
        self._graphs = {}
        self._last = None

    def prepare(self, batches, lease, *, injection, aliases, cache, backends, device):
        import torch
        from ...runtime.backends.graphs import prepare_cuda_graph

        self._keys = tuple(dict.fromkeys(aliases.values()))
        key_indices = {key: index for index, key in enumerate(self._keys)}
        slots = tuple((name, key_indices[key]) for name, key in aliases.items())
        weights = tuple(lease.tensors[key] for key in self._keys)
        self._version = lease.version
        self._backends = tuple(dict.fromkeys(backends.values()))
        self._prepared_batch = cache.prepared_batch
        if torch.is_autocast_enabled("cuda"):
            raise ValueError("Model decode preparation requires explicit precision with CUDA autocast disabled")
        with torch.inference_mode(False), torch.no_grad():
            for batch in batches:
                # All pages are unused at this quiescent setup boundary.
                for backend in self._backends:
                    backend.prepare_decode(batch)
                bindings, metadata, resources = [], {}, {}
                for spec in cache.specs:
                    backend = backends[spec.key]
                    attention, read_only, mutable = backend.decode_binding(spec.key, batch)
                    bindings.append((spec, attention))
                    metadata.update((id(value), value) for value in read_only)
                    resources.update((id(value), value) for value in mutable)
                tokens = torch.zeros((batch, 1), device=device, dtype=torch.int64)
                fixed = tuple(metadata.values())
                operands = (tokens, torch.zeros_like(tokens), *weights, *fixed)
                call = partial(_forward, injection, slots, tuple(bindings))
                graph = prepare_cuda_graph(call, operands, borrowed_inputs=tuple(range(2, len(operands))),
                                           resources=tuple(resources.values()))
                self._graphs[batch] = graph, fixed

    def prepared(self, batch_size):
        return batch_size in self._graphs

    @property
    def nbytes(self):
        return sum(graph.nbytes for graph, _ in self._graphs.values())

    def wait(self):
        # Planning can update shared buffers before a different variant or
        # ordinary prefill/decode. Order that update after their last reader.
        if self._last is not None:
            self._last.wait()

    def run(self, tokens, positions, cache, lease):
        import torch

        entry = self._graphs.get(tokens.shape[0]) if tokens.ndim == 2 and tokens.shape[1] == 1 else None
        if entry is None:
            return None
        batch = self._prepared_batch(cache)
        if (batch is None or batch.phase != "decode" or lease.version != self._version
                or positions is not batch.positions):
            return None
        batch.validate()
        for backend in self._backends:
            backend.validate_plan(batch)
        graph, fixed = entry
        operands = (tokens, positions, *(lease.tensors[key] for key in self._keys), *fixed)
        with torch.inference_mode(False), torch.no_grad():
            result = graph(*operands, allow_miss=True)
        if result is not None:
            self._last = graph
        return result

    def close(self):
        for graph, _ in self._graphs.values():
            graph.close()
        self._graphs.clear()
        self._last = None
        self._prepared_batch = None

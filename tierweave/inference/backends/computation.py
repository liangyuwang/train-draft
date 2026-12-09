"""Prepared component bindings and optional native graph resources.

Model adapters admit implementations, shapes and weight mappings. This backend
owns the selected native instances, prepared operands and replay resources;
mathematical kernels remain in modeling and native capture stays in runtime.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial
from types import MappingProxyType

from ...modeling.gpt.components.utils import bind_component_kernels


class PreparedComputation:
    """Adapter-owned resources for explicitly selected component implementations.

    A prepared group belongs to one engine and one weight version. Actual
    parameters come from live leases, never model templates. Compatible tied
    projections share their prepared weights; native graphs retain explicitly
    borrowed storage until close.
    """

    def __init__(self, requests, moe_requests, operations, head_graph=None, *,
                 graph_rows=(), bias_keys=None):
        from ...modeling.backends.flashinfer_linear import FlashInferLinearBackend

        self._backends = {}
        self._head_graphs = {}
        self._graphs = {}
        self._graph_rows = graph_rows
        self._graph_requests = {}
        self._graphs_prepared = False
        self._graph_preparation_started = False
        self._version = None
        try:
            kernels = {}
            for identifier, keys, implementation, inputs, outputs, dtype, input_dtype, quantized in requests:
                identity = (keys, implementation, inputs, outputs, dtype, input_dtype, quantized)
                if identity not in self._backends:
                    options = {"quantized": True, "input_dtype": input_dtype} if quantized else {}
                    self._backends[identity] = FlashInferLinearBackend(
                        implementation, inputs, outputs, dtype, operations.device, **options)
                backend = self._backends[identity]
                kernels[identifier] = partial(self._linear, backend) if graph_rows else backend.run
                if graph_rows:
                    bias_key = bias_keys.get(identifier)
                    self._graph_requests[id(backend), bias_key is not None] = (backend, keys, bias_key, False)
            if moe_requests:
                from ...modeling.backends.flashinfer_moe import FlashInferMoEBackend

                for identifier, keys, implementation, hidden, intermediate, experts, top_k, dtype, quantized in moe_requests:
                    identity = (keys, implementation, hidden, intermediate, experts, top_k, dtype, quantized)
                    if identity not in self._backends:
                        options = {"quantized": True} if quantized else {}
                        self._backends[identity] = FlashInferMoEBackend(
                            implementation, hidden, intermediate, experts, top_k, dtype, operations.device, **options)
                    backend = self._backends[identity]
                    kernels[identifier] = partial(self._moe, backend) if graph_rows else backend.run
                    if graph_rows:
                        self._graph_requests[id(backend), False] = (backend, keys, None, True)
            if head_graph is not None:
                import torch
                from torch.nn import functional as F
                from ...runtime.backends.graphs import prepare_cuda_graph

                identifier, shapes, inputs, outputs, dtype = head_graph
                with torch.inference_mode():
                    for batch, query in shapes:
                        shape = (batch, query, inputs)
                        arguments = (torch.zeros(shape, dtype=dtype, device=operations.device),
                                     torch.zeros((outputs, inputs), dtype=dtype, device=operations.device))
                        graph = prepare_cuda_graph(F.linear, arguments)
                        self._head_graphs[shape] = graph
                        self._backends["head_graph", shape] = graph
                kernels[identifier] = self._head
            self._kernels = MappingProxyType(kernels)
        except BaseException:
            self.close()
            raise

    @property
    def nbytes(self):
        return (sum(backend.nbytes for backend in self._backends.values())
                + sum(graph.nbytes for graph in self._graphs.values()))

    def prepare_weights(self, lease):
        """Prepare bounded native calls from loaded weights at a drained boundary."""
        if not self._graph_rows:
            return
        import torch
        from ...runtime.backends.graphs import prepare_cuda_graph

        with self.bind(lease), torch.inference_mode(False), torch.no_grad():
            if self._graphs_prepared:
                return
            if self._graph_preparation_started:
                raise RuntimeError("Computation graph preparation failed; rebuild the adapter")
            self._graph_preparation_started = True
            for backend, keys, bias_key, moe in self._graph_requests.values():
                weights = tuple(lease.tensors[key] for key in keys)
                for rows in self._graph_rows:
                    if moe:
                        hidden = torch.zeros(rows, backend.hidden_size, dtype=backend.dtype, device=backend.device)
                        ids = torch.arange(backend.top_k, dtype=torch.int64, device=backend.device)
                        ids = ids.expand(rows, -1).contiguous()
                        gates = torch.full((rows, backend.top_k), 1 / backend.top_k,
                                           dtype=torch.float32, device=backend.device)
                        operands = backend.operands(hidden, ids, gates, weights)
                    else:
                        width = backend.in_features // 2 if backend.input_dtype == torch.uint8 else backend.in_features
                        hidden = torch.zeros(rows, width, dtype=backend.input_dtype, device=backend.device)
                        options = {}
                        if backend.quantized:
                            options["weight_scale"] = weights[1]
                            if len(weights) == 3:
                                options["weight_global_scale"] = weights[2]
                        if backend.input_dtype == torch.float8_e4m3fn:
                            options["input_scale"] = torch.ones(1, dtype=torch.float32, device=backend.device)
                        elif backend.input_dtype == torch.uint8:
                            options["input_scale"] = torch.ones(rows, backend.in_features // 16,
                                dtype=torch.float8_e4m3fn, device=backend.device)
                            options["input_global_scale"] = torch.ones(1, dtype=torch.float32, device=backend.device)
                        bias = None if bias_key is None else lease.tensors[bias_key]
                        operands = backend.operands(hidden, weights[0], bias, **options)
                    key = id(backend), rows, bias_key is not None
                    self._graphs[key] = prepare_cuda_graph(backend.calculate, operands,
                                                           borrowed_inputs=backend.borrowed_inputs)
            self._graphs_prepared = True

    def _linear(self, backend, hidden, weight, bias=None, **scales):
        import torch

        if not self._graphs_prepared:
            raise RuntimeError("Prepare loaded computation weights before native graph execution")
        with torch.inference_mode(False), torch.no_grad():
            operands = backend.operands(hidden, weight, bias, **scales)
            shape = (*hidden.shape[:-1], backend.out_features)
            flat = hidden.reshape(-1, hidden.shape[-1]).contiguous()
            operands = (flat, *operands[1:])
            graph = self._graphs.get((id(backend), flat.shape[0], bias is not None))
            result = (graph(*operands) if graph is not None and graph.matches(operands)
                      else backend.calculate(*operands))
        return result.reshape(shape)

    def _moe(self, backend, hidden, ids, gates, weights):
        import torch

        if not self._graphs_prepared:
            raise RuntimeError("Prepare loaded computation weights before native graph execution")
        with torch.inference_mode(False), torch.no_grad():
            operands = backend.operands(hidden, ids, gates, weights)
            graph = self._graphs.get((id(backend), hidden.shape[0], False))
            return (graph(*operands) if graph is not None and graph.matches(operands)
                    else backend.calculate(*operands))

    def _head(self, hidden, weight, bias):
        from torch.nn import functional as F

        graph = self._head_graphs.get(tuple(hidden.shape))
        if bias is None and graph is not None and graph.matches((hidden, weight)):
            return graph(hidden, weight)
        return F.linear(hidden, weight, bias)

    @contextmanager
    def bind(self, lease):
        if lease.released:
            raise RuntimeError("Component kernels require a live weight lease")
        if self._version is None:
            self._version = lease.version
        elif lease.version != self._version:
            raise RuntimeError("Prepared computation weight version changed; rebuild the inference adapter")
        with bind_component_kernels(self._kernels):
            yield

    def close(self):
        for graph in self._graphs.values():
            graph.close()
        for backend in self._backends.values():
            backend.close()
        self._graphs.clear()
        self._graph_requests.clear()
        self._backends.clear()
        self._head_graphs.clear()
        self._kernels = MappingProxyType({})


__all__ = ("PreparedComputation",)

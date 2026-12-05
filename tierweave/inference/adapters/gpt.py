"""Reference GPT admission and optional cached-kernel adaptation."""
from __future__ import annotations

from contextlib import contextmanager
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from ...modeling.gpt.components.registry import get_component_binding
from ...modeling.gpt.components.utils import bind_component_kernels
from ..contracts import ModelLimits
from .functional import TorchModelAdapter


class _ComputeKernels:
    """Adapter-owned resources for explicitly selected component implementations.

    A prepared group belongs to one engine and one weight version. Actual
    parameters are borrowed only inside bind/forward; model templates are never
    quantized. Compatible tied projections share their prepared weight copy.
    """

    def __init__(self, requests, moe_requests, dtype, operations):
        from ..backends.low_precision import FlashInferLinearBackend

        self._backends = {}
        self._version = None
        try:
            kernels = {}
            for identifier, key, implementation, inputs, outputs in requests:
                identity = (key, implementation, inputs, outputs)
                if identity not in self._backends:
                    self._backends[identity] = FlashInferLinearBackend(
                        implementation, inputs, outputs, dtype, operations)
                kernels[identifier] = self._backends[identity].run
            if moe_requests:
                from ..backends.moe import FlashInferMoEBackend

                for identifier, keys, implementation, hidden, intermediate, experts, top_k in moe_requests:
                    identity = (keys, implementation, hidden, intermediate, experts, top_k)
                    if identity not in self._backends:
                        self._backends[identity] = FlashInferMoEBackend(
                            implementation, hidden, intermediate, experts, top_k, dtype, operations)
                    kernels[identifier] = self._backends[identity].run
            self._kernels = MappingProxyType(kernels)
        except BaseException:
            self.close()
            raise

    @property
    def nbytes(self):
        return sum(backend.nbytes for backend in self._backends.values())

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
        for backend in self._backends.values():
            backend.close()
        self._backends.clear()
        self._kernels = MappingProxyType({})


def gpt_adapter(model: Any, *, dtype: Any = None,
                parameter_names: Mapping[str, str] | None = None,
                guard_attributes: Sequence[tuple[str, str]] = (),
                backend_options: Mapping[str, Mapping[str, Any]] | None = None) -> TorchModelAdapter:
    """Prepare GPT's explicit cache/precision declarations for inference.

    Modeling owns model computation and state requirements. This adapter maps
    them to serving limits, compute-weight names and optional cache backends;
    the engine consumes the resulting contract without knowing GPT's structure.
    ``backend_options`` supplies constructor options for selected cache backends,
    e.g. {"flashinfer": {"workspace_bytes": 64 << 20}}. Options are copied at
    adaptation; defaults and validation belong to the backend.
    """
    if backend_options is not None and not isinstance(backend_options, Mapping):
        raise TypeError("backend_options must map backend names to option mappings")
    options = {}
    for name, values in (backend_options or {}).items():
        if not isinstance(values, Mapping):
            raise TypeError("Backend options must be mappings of constructor arguments")
        options[name] = dict(values)
    specs = tuple(model.cache_specs())
    adapter = TorchModelAdapter(model,
        limits=ModelLimits(model.config.vocab_size, model.config.max_seq_len),
        cache_specs=specs, dtype=dtype, parameter_names=parameter_names,
        guard_attributes=(("", "config"), *guard_attributes))
    dtype_name = str(adapter.dtype).removeprefix("torch.")
    projections, mixtures = [], []
    for path, module in adapter._nodes:
        projection = getattr(module, "projection_backend", None)
        if projection is not None:
            if projection not in ("flashinfer_fp8", "flashinfer_nvfp4"):
                raise ValueError("GPT projection backend declaration is unsupported by this adapter")
            adapter._guard_attributes(module, ("in_features", "out_features"))
            weight_name = (path + "." if path else "") + "weight"
            projections.append((id(module), adapter._aliases[weight_name], projection,
                                module.in_features, module.out_features))
        mixture = getattr(module, "moe_backend", None)
        if mixture is not None:
            if mixture not in ("flashinfer_fp8_moe", "flashinfer_nvfp4_moe"):
                raise ValueError("GPT MoE backend declaration is unsupported by this adapter")
            adapter._guard_attributes(module, ("hidden_size", "intermediate_size", "num_experts", "top_k"))
            prefix = path + "." if path else ""
            keys = tuple(adapter._aliases[f"{prefix}experts.{index}.{name}.weight"]
                         for index in range(module.num_experts) for name in ("gate", "up", "down"))
            mixtures.append((id(module), keys, mixture, module.hidden_size, module.intermediate_size,
                             module.num_experts, module.top_k))
        if any(hasattr(module, field) for field in
               ("parallel_group", "parallel_process_group", "parallel_signature", "parallel_adapter")):
            raise ValueError("Distributed components need an inference communication adapter")
        if getattr(module, "_tierweave_contracts_unknown", False):
            raise ValueError("GPT inference requires explicit contracts for customized components")
        info = getattr(module, "_tierweave_component_info", None)
        bound = get_component_binding(module)
        if info is None:
            continue  # Unregistered custom computations retain their author's contract.
        if (info.kind, info.name) == ("norm", "liger_rms_norm"):
            adapter._guard_attributes(module, ("variance_epsilon", "offset", "casting_mode"))
            if hasattr(module, "row_mode"):
                adapter._guard_attributes(module, ("row_mode",))
        inputs = {"activation": "int64" if info.kind == "embedding" else dtype_name,
                  "weight": dtype_name}
        outputs = {"activation": dtype_name}
        for phase in ("prefill", "decode"):
            if bound is None:
                choices = info.find_contracts(mode=phase, inputs=inputs, outputs=outputs)
            else:
                contract = bound.contract
                choices = (contract,) if (phase in contract.modes
                    and all(contract.forward.inputs.get(port) == value for port, value in inputs.items())
                    and all(contract.forward.outputs.get(port) == value for port, value in outputs.items())) else ()
            if not choices or any(contract.communication or contract.autocast != "disabled" for contract in choices):
                raise ValueError(f"Component {info.name!r} selected contract does not support local {phase} with {dtype_name}")

    requests = {}
    known = {spec.key: spec for spec in specs}
    for block in getattr(model, "blocks", ()):
        attention = getattr(block, "attention", None)
        request = getattr(attention, "cache_backend", None)
        if request is None:
            continue
        if request != "flashinfer":
            raise ValueError("GPT cache backend declaration is unsupported by this adapter")
        for spec in block.cache_specs():
            if known.get(spec.key) != spec:
                raise ValueError("Block cache backend specification differs from the model declaration")
            requests[spec.key] = request

    if set(options) - set(requests.values()):
        raise ValueError("Backend options must target a backend selected by the model")
    if requests:
        def prepare_backends(operations):
            from ..backends.flashinfer import FlashInferBackend

            shared, result = {}, {}
            try:
                for key, backend in requests.items():
                    spec = known[key]
                    geometry = (spec.schema, spec.num_heads, spec.head_dim)
                    if geometry not in shared:
                        shared[geometry] = FlashInferBackend(spec, adapter.dtype, operations,
                                                            **options.get(backend, {}))
                    result[key] = shared[geometry]
                return result
            except BaseException:
                for backend in shared.values():
                    backend.close()
                raise
        adapter._prepare_backends = prepare_backends
    if projections or mixtures:
        projection_requests = tuple(projections)
        moe_requests = tuple(mixtures)
        adapter._prepare_compute = lambda operations: _ComputeKernels(
            projection_requests, moe_requests, adapter.dtype, operations)
    return adapter


__all__ = ("gpt_adapter",)

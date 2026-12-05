"""Reference GPT admission and optional cached-kernel adaptation."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from ...modeling.gpt.components.registry import get_component_binding
from ..contracts import ModelLimits
from .functional import TorchModelAdapter


def gpt_adapter(model: Any, *, dtype: Any = None,
                parameter_names: Mapping[str, str] | None = None,
                guard_attributes: Sequence[tuple[str, str]] = ()) -> TorchModelAdapter:
    """Prepare GPT's explicit cache/precision declarations for inference.

    Modeling owns model computation and state requirements. This adapter maps
    them to serving limits, compute-weight names and optional cache backends;
    the engine consumes the resulting contract without knowing GPT's structure.
    """
    specs = tuple(model.cache_specs())
    adapter = TorchModelAdapter(model,
        limits=ModelLimits(model.config.vocab_size, model.config.max_seq_len),
        cache_specs=specs, dtype=dtype, parameter_names=parameter_names,
        guard_attributes=(("", "config"), *guard_attributes))
    dtype_name = str(adapter.dtype).removeprefix("torch.")
    for _, module in adapter._nodes:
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
        if not isinstance(request, tuple) or len(request) != 2 or request[0] != "flashinfer":
            raise ValueError("GPT cache backend declaration is unsupported by this adapter")
        for spec in block.cache_specs():
            if known.get(spec.key) != spec:
                raise ValueError("Block cache backend specification differs from the model declaration")
            if spec.key in requests and requests[spec.key] != request:
                raise ValueError("Shared state requires one compatible cache backend")
            requests[spec.key] = request

    if requests:
        def prepare_backends(operations):
            from ..backends.flashinfer import FlashInferBackend

            shared, result = {}, {}
            try:
                for key, (_, workspace_bytes) in requests.items():
                    spec = known[key]
                    geometry = (spec.schema, spec.num_heads, spec.head_dim, workspace_bytes)
                    if geometry not in shared:
                        shared[geometry] = FlashInferBackend(spec, adapter.dtype, operations,
                                                            workspace_bytes=workspace_bytes)
                    result[key] = shared[geometry]
                return result
            except BaseException:
                for backend in shared.values():
                    backend.close()
                raise
        adapter._prepare_backends = prepare_backends
    return adapter


__all__ = ("gpt_adapter",)

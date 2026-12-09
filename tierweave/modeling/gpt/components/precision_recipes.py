"""Builders for explicit component precision declarations; no backend imports.

Index:
    _matching_contracts: canonical equal activation/parameter dtype signatures.
    _embedding_contracts: integer token IDs with floating embedding tables.
    _channel: one identity-coded communication payload with an explicit dtype.

Leaves select these builders explicitly in their registration records. They do
not infer recipes from registry names or restrict existing eager/autocast use.
The declared subset uses disabled autocast and one common parameter dtype.
Internal accumulation is backend-defined unless the leaf states a local cast
or arithmetic guarantee; a tensor's dtype alone is not an accumulation claim.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

from ....core.precision import AdapterCommunicationPrecision, AdapterComputePrecision
from .contracts import ComponentCommunication, ComponentContract


_FLOAT_DTYPES = ("float16", "bfloat16", "float32", "float64")
_ALL_MODES = ("training", "prefill", "decode")
_Guarantees = Mapping[str, str] | Callable[[str], Mapping[str, str]]


def _channel(name: str, dtype: str, *, reduction: str = "none") -> AdapterCommunicationPrecision:
    return AdapterCommunicationPrecision(name, dtype, reduction=reduction)


def _matching_contracts(
    recipe: str,
    *,
    modes: tuple[str, ...] = _ALL_MODES,
    dtypes: tuple[str, ...] = _FLOAT_DTYPES,
    forward_guarantees: _Guarantees,
    backward_guarantees: _Guarantees,
    communication: Callable[[str], tuple[ComponentCommunication, ...]] | None = None,
    constraints: tuple[str, ...] = (),
    native_graph_backends: tuple[str, ...] = (),
) -> tuple[ComponentContract, ...]:
    """Describe complete modules with equal activation, output and weight dtype."""
    result = []
    for dtype in dtypes:
        forward = forward_guarantees(dtype) if callable(forward_guarantees) else forward_guarantees
        backward = backward_guarantees(dtype) if callable(backward_guarantees) else backward_guarantees
        result.append(ComponentContract(
            name=dtype,
            modes=modes,
            forward=AdapterComputePrecision(
                recipe=f"{recipe}.forward.v1",
                inputs={"activation": dtype, "weight": dtype},
                outputs={"activation": dtype},
                guarantees=forward,
            ),
            backward=AdapterComputePrecision(
                recipe=f"{recipe}.backward.v1",
                inputs={"output_gradient": dtype, "activation": dtype, "weight": dtype},
                outputs={"input_gradient": dtype, "weight_gradient": dtype},
                guarantees=backward,
            ) if "training" in modes else None,
            communication=communication(dtype) if communication is not None else (),
            constraints=(
                "Canonical declared subset: autocast disabled; activation and all trainable parameters share this dtype.",
                "Other eager or autocast combinations are not described by this contract.",
            ) + constraints,
            autocast="disabled",
            native_graph_backends=native_graph_backends,
        ))
    return tuple(result)


def _embedding_contracts() -> tuple[ComponentContract, ...]:
    """The activation input is a token-index tensor, never a floating weight."""
    result = []
    for index_dtype in ("int32", "int64"):
        for weight_dtype in _FLOAT_DTYPES:
            result.append(ComponentContract(
                name=f"{index_dtype}-{weight_dtype}",
                modes=_ALL_MODES,
                forward=AdapterComputePrecision(
                    recipe="tierweave.embedding.learned.forward.v1",
                    inputs={"activation": index_dtype, "weight": weight_dtype},
                    outputs={"activation": weight_dtype},
                    guarantees={"token_index": index_dtype, "position_index": "int64",
                                "table_add_output": weight_dtype, "arithmetic": "backend_defined"},
                ),
                backward=AdapterComputePrecision(
                    recipe="tierweave.embedding.learned.backward.v1",
                    inputs={"output_gradient": weight_dtype, "activation": index_dtype,
                            "weight": weight_dtype},
                    outputs={"weight_gradient": weight_dtype},
                    guarantees={"gradient_accumulation": "backend_defined"},
                ),
                constraints=(
                    "Activation input is integer token IDs; it has no input gradient.",
                    "Canonical declared subset: autocast disabled; both embedding tables share the weight dtype.",
                    "Positions use the caller-provided offset (default zero) or explicit int32/int64 IDs converted to int64.",
                ),
                autocast="disabled",
            ))
    return tuple(result)

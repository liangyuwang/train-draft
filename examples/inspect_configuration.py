"""Inspect the public interfaces with an explicit, small PP/offload description.

This example was not executed during source-only development. It needs no
tensor values, model modules, CUDA devices, or distributed process groups.
Shapes and invocation costs below are illustrative inputs, not model presets.
"""
from __future__ import annotations

import argparse
import sys
from typing import Sequence

from tierweave.core import ParallelMesh, TensorSpec
from tierweave.training.parameter_contracts import ParameterPlacement
from tierweave.runtime import Residency
from tierweave.training import (
    InvocationDescription,
    OptimizerConfig,
    ParameterDescription,
    RankDescription,
    TrainingDescription,
    get_training_capabilities,
    get_training_registry,
    validate_training_candidate,
)


def training_description() -> TrainingDescription:
    """Two stages, resident matrices, streamed biases and repeated matrix uses."""
    mesh = ParallelMesh(nodes=2, gpus_per_node=1, pp_degree=2)
    parameters = []
    ranks = []
    for stage in range(mesh.pp_degree):
        weight, bias = f"stage{stage}.weight", f"stage{stage}.bias"
        parameters.extend((
            ParameterDescription(
                ParameterPlacement(weight, stage, f"dense_dp/{stage}", stage, (4, 4)),
                Residency.RESIDENT, OptimizerConfig(kind="muon"),
            ),
            ParameterDescription(
                ParameterPlacement(bias, stage, f"dense_dp/{stage}", stage, (4,)),
                Residency.STREAMED, OptimizerConfig(kind="adamw"),
            ),
        ))
        ranks.append(RankDescription(stage, (
            InvocationDescription("projection", (weight, bias)),
            InvocationDescription("shared_projection", (weight,)),
        )))
    return TrainingDescription(
        mesh, tuple(parameters), tuple(ranks), (TensorSpec((2, 4)),), microbatches=3,
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("schema", "capabilities", "validate", "preview"))
    selected = parser.parse_args(arguments[:1])
    registry = get_training_registry()
    if selected.mode in {"schema", "capabilities"}:
        if len(arguments) > 1:
            parser.error("schema and capabilities do not accept configuration values")
        print(registry.to_json() if selected.mode == "schema" else get_training_capabilities().to_json())
        return 0
    parsed = registry.parse_args(arguments[1:])
    if not parsed.valid:
        print(parsed.to_json())
        return 2
    # Keep the caller/default provenance when passing parsed values onward.
    candidate = {name: value for name, value in parsed.resolved.items() if parsed.origins[name] == "explicit"}
    validation = validate_training_candidate(candidate, description=training_description())
    if selected.mode == "preview" and validation.preview is not None:
        print(validation.preview.to_json(indent=2))
    else:
        print(validation.to_json())
    return 0 if validation.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())

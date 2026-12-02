"""Preview module groups separately from whole-parameter replica groups.

This example declares an EP-shaped mapping, not an EP implementation. It neither
imports PyTorch nor implements routing, dispatch/combine, or a fused kernel.
Run: python -m examples.inspect_module_groups
"""
from tierweave.training.block_contracts import BlockCommunication
from tierweave.core import FusedOpContract, GroupRegistry, GroupSpec, ParallelTopology, SchedulingPolicy
from tierweave.training.parameter_contracts import ParameterPlacement
from tierweave.training.preview import (
    InvocationDescription, ParameterDescription, RankDescription, TrainingDescription,
    compile_training_preview,
)


def module_description() -> TrainingDescription:
    registry = GroupRegistry(4, (
        GroupSpec("module/moe0", "module", (0, 1)),
        GroupSpec("module/moe1", "module", (2, 3)),
        GroupSpec("replica/expertA", "replica", (0, 2)),
        GroupSpec("replica/expertB", "replica", (1, 3)),
        GroupSpec("replica/dense", "replica", (0, 1, 2, 3)),
    ))
    # Omitted paths mean one pipeline stage, with one local path per rank.
    topology = ParallelTopology(registry)
    parameters = (
        ParameterDescription(ParameterPlacement("dense.weight", 0, "replica/dense", 0, (4, 4), "float32")),
        ParameterDescription(ParameterPlacement("expertA.weight", 0, "replica/expertA", 0, (4, 4), "float32")),
        ParameterDescription(ParameterPlacement("expertB.weight", 0, "replica/expertB", 1, (4, 4), "float32")),
    )
    ranks = []
    for rank in range(4):
        group = "module/moe0" if rank < 2 else "module/moe1"
        expert = "expertA.weight" if rank % 2 == 0 else "expertB.weight"
        protocol = BlockCommunication(
            forward=FusedOpContract("example.moe.forward.v1", group, "whole-parameters;fp32[2,4]"),
            backward=FusedOpContract("example.moe.backward.v1", group, "whole-parameters;fp32[2,4]"),
        )
        ranks.append(RankDescription(rank, (
            InvocationDescription("dense", ("dense.weight",)),
            InvocationDescription("moe", (expert,), communication=protocol),
        )))
    return TrainingDescription(topology, parameters, tuple(ranks), (), microbatches=3,
                               scheduling=SchedulingPolicy(max_in_flight=64))


def main() -> None:
    print(compile_training_preview(module_description()).to_json(indent=2))


if __name__ == "__main__":
    main()

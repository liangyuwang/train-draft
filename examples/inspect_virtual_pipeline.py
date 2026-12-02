"""Plan unequal VPP chunks and certify their inert training preview.

Run: python -m examples.inspect_virtual_pipeline
All durations below are synthetic cost inputs, not measured hardware timings.
No PyTorch import, allocation, distributed initialization or download occurs.
"""
from dataclasses import asdict
import json

from tierweave.core import GroupRegistry, GroupSpec, ParallelTopology, PipelinePath, TensorSpec
from tierweave.training.parameter_contracts import ParameterPlacement
from tierweave.training.planning import (
    BandwidthProfile,
    InvocationProfile,
    ParameterProfile,
    VirtualPipelineConfig,
    partition_virtual_pipeline,
)
from tierweave.training import (
    InvocationDescription, ParameterDescription, RankDescription, TrainingDescription,
    compile_training_preview, make_interleaved_1f1b_schedule,
)


def planned_description():
    topology = ParallelTopology(GroupRegistry(4, (
        GroupSpec("pp/a", "pipeline", (0, 1)), GroupSpec("pp/b", "pipeline", (2, 3)),
        GroupSpec("copies/0", "replica", (0, 2)), GroupSpec("copies/1", "replica", (1, 3)),
    )), (PipelinePath((0, 1), "pp/a"), PipelinePath((2, 3), "pp/b")))
    weights = tuple(ParameterProfile(f"p{index}", 64, 64, 128, optimizer_workspace_bytes=512)
                    for index in range(6))
    calls = tuple(InvocationProfile(f"block{index}", (f"p{index}",), cost, 2 * cost,
                                    activation_bytes=128, output_bytes=32)
                  for index, cost in enumerate((1., 1., 6., 1., 1., 1.)))
    plan = partition_virtual_pipeline(weights, calls, topology,
        VirtualPipelineConfig({rank: 1 << 20 for rank in range(4)}, microbatches=4, input_bytes=32,
            bandwidth=BandwidthProfile(pipeline_bytes_per_second=1 << 20)),
        schedule_factory=make_interleaved_1f1b_schedule)
    parameters = []
    for stage, (start, stop) in enumerate(zip((0, *plan.cuts[:-1]), plan.cuts)):
        group = topology.registry.resolve(f"copies/{plan.layout.physical_stage(stage)}")
        for call in calls[start:stop]:
            parameters.append(ParameterDescription(ParameterPlacement(
                call.parameters[0], stage, group.name, group.ranks[0], (4, 4), "float32")))
    by_id = {call.id: call for call in calls}
    ranks = tuple(RankDescription(rank, tuple(InvocationDescription(
        name, by_id[name].parameters, by_id[name].forward_seconds, by_id[name].backward_seconds,
        activation_bytes=by_id[name].activation_bytes)
        for names in plan.layout.chunks_for_rank(rank).values() for name in names))
        for rank in range(topology.world_size))
    description = TrainingDescription(topology, tuple(parameters), ranks,
        (TensorSpec((2, 4), "float32"),) * (plan.layout.logical_stages - 1), microbatches=4,
        pipeline_layout=plan.layout, stage_costs=plan.stage_costs)
    return plan, description


def main() -> None:
    plan, description = planned_description()
    preview = compile_training_preview(description)
    print(json.dumps({
        "profile_source": "synthetic, not measured",
        "cuts": plan.cuts,
        "stage_costs": plan.stage_costs,
        "search_complete": plan.search_complete,
        "evaluated_candidates": plan.evaluated_candidates,
        "assumptions": plan.assumptions,
        "rank_memory": [{**asdict(row), "modeled_device_bytes": row.modeled_device_bytes}
                        for row in plan.rank_memory],
        "preview": preview.to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()

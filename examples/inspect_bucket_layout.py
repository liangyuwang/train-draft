"""Describe bucket ownership and memory offsets without importing PyTorch.

This metadata example has not been executed in the source-only development
environment. It creates no process groups or tensors and installs nothing.
"""
from __future__ import annotations

import json

from tierweave.core import GroupSpec, ParallelMesh
from tierweave.training.state.layout import ParameterLayoutSpec
from tierweave.training.planning import plan_bucket_layout


def main() -> None:
    mesh = ParallelMesh(4, 2, 2, extra_groups=(
        GroupSpec("module/example/exchange", "module_internal", (0, 1)),
    ))
    parameters = []
    for stage in range(mesh.pp_degree):
        for index in range(4):
            parameters.append(ParameterLayoutSpec(
                f"stage{stage}.dense{index}", (16, 16), stage, f"dense_dp/{stage}",
                residency="streamed", ready_order=4 - index,
            ))
        for expert_lane in range(mesh.ep_degree):
            for index in range(2):
                parameters.append(ParameterLayoutSpec(
                    f"stage{stage}.expert{expert_lane}.{index}", (16, 32), stage,
                    f"expert_dp/{stage}/{expert_lane}", residency="streamed", ready_order=index,
                ))
    plan = plan_bucket_layout(
        parameters, mesh.groups(), bucket_target_bytes=2048,
        rank_stages={rank: mesh.coordinates(rank)[1] for rank in range(mesh.world_size)},
    )
    print(json.dumps(plan.to_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

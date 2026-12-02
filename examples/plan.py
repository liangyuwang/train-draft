"""Run ``python -m examples.plan``. No torch, CUDA, or downloads are required.

Numbers are deliberately synthetic local profiles, not hardware benchmarks.
Replace them with measured per-invocation profiles for a real deployment.
"""
from __future__ import annotations

from tierweave.training import make_1f1b_schedule
from tierweave.training.planning import (
    BandwidthProfile,
    InvocationProfile,
    ParameterProfile,
    PlacementConfig,
    assign_optimizer_owners,
    search_pipeline_plans,
)


def main() -> None:
    mib = 1024 * 1024
    profiles = [(80, .008), (160, .003), (40, .012), (120, .004),
                (200, .007), (40, .009), (60, .005), (100, .006)]
    parameters = [ParameterProfile(f"weight{i}", size * mib, size * 2 * mib,
                                   size * 4 * mib, optimizer_seconds=.001,
                                   optimizer_workspace_bytes=size * 3 * mib)
                  for i, (size, _) in enumerate(profiles)]
    invocations = [InvocationProfile(f"block{i}", (f"weight{i}",), cost, 2 * cost,
                                     activation_bytes=8 * mib, workspace_bytes=4 * mib,
                                     output_bytes=2 * mib)
                   for i, (_, cost) in enumerate(profiles)]
    bandwidth = BandwidthProfile(h2d_bytes_per_second=20e9, pipeline_bytes_per_second=10e9)
    candidates = [PlacementConfig(
        stage_memory_bytes=(4 * 1024 * mib,) * pp,
        microbatches=4 * pp,
        data_parallel_degree=4 // pp,
        bandwidth=bandwidth,
        # The same API supports per-parameter mixed policies.
        residency={"weight1": "streamed", "weight4": "streamed"},
    ) for pp in (1, 2, 4)]
    print("Synthetic estimates; DP sync, optimizer tail, and shared-link contention excluded.")
    for plan in search_pipeline_plans(parameters, invocations, candidates, schedule_factory=make_1f1b_schedule):
        print(f"PP={len(plan.stages)} DP={plan.data_parallel_degree} "
              f"microbatches={plan.schedule.microbatches} "
              f"estimated step={plan.estimated_step_seconds:.4f}s")
        for stage in plan.stages:
            print(f"  stage {stage.stage}: {', '.join(stage.invocations)}; "
                  f"peak modeled GPU={stage.peak_gpu_bytes / mib:.0f} MiB; "
                  f"live microbatches={stage.max_live_microbatches}")
    owners = assign_optimizer_owners(parameters, [0, 8, 16, 24])
    print("Complete-parameter optimizer owners:", dict(owners.owners))


if __name__ == "__main__":
    main()

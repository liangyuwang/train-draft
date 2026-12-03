"""Model-independent invariants; these tests require only the standard library."""
from __future__ import annotations

import itertools
import math
from dataclasses import replace
import unittest

from tierweave.training.planning.profiles import (
    BandwidthProfile,
    InvocationProfile,
    InfeasiblePlacementError,
    ParameterProfile,
)
from tierweave.training.planning.placement import (
    PlacementConfig,
    assign_optimizer_owners,
    partition_pipeline,
    search_pipeline_plans,
)
from tierweave.training import Phase, make_1f1b_schedule


def model(costs: list[float]) -> tuple[list[ParameterProfile], list[InvocationProfile]]:
    parameters = [ParameterProfile(f"p{i}", 100, 200, 400, optimizer_workspace_bytes=10)
                  for i in range(len(costs))]
    invocations = [InvocationProfile(f"call{i}", (f"p{i}",), cost, 2 * cost, 10)
                   for i, cost in enumerate(costs)]
    return parameters, invocations


class PipelineScheduleTests(unittest.TestCase):
    def test_dependencies_and_activation_bound_for_small_and_large_batches(self) -> None:
        for stages in range(1, 9):
            for microbatches in range(1, 8):
                with self.subTest(stages=stages, microbatches=microbatches):
                    schedule = make_1f1b_schedule(stages, microbatches)
                    order = schedule.topological_order()
                    self.assertEqual(len(order), 2 * stages * microbatches)
                    positions = {operation.id: index for index, operation in enumerate(order)}
                    for key, deps in schedule.dependencies().items():
                        self.assertTrue(all(positions[dep] < positions[key] for dep in deps))
                    for stage in range(stages):
                        self.assertEqual(schedule.max_live_microbatches(stage),
                                         min(microbatches, stages - stage))

    def test_single_stage_alternates_forward_backward(self) -> None:
        schedule = make_1f1b_schedule(1, 3)
        self.assertEqual([(op.microbatch, op.phase) for op in schedule.per_stage[0]], [
            (0, Phase.FORWARD), (0, Phase.BACKWARD),
            (1, Phase.FORWARD), (1, Phase.BACKWARD),
            (2, Phase.FORWARD), (2, Phase.BACKWARD),
        ])

    def test_invalid_dimensions_fail_before_scheduling(self) -> None:
        for stages, microbatches in [(0, 1), (1, 0), (-1, 4), (True, 3)]:
            with self.assertRaises(ValueError):
                make_1f1b_schedule(stages, microbatches)


class PlacementTests(unittest.TestCase):
    def test_mixed_dtype_windows_need_separate_capacity(self) -> None:
        parameters = [ParameterProfile("fp32", 100, 0),
                      ParameterProfile("bf16", 100, 0, weight_dtype="bfloat16")]
        calls = [InvocationProfile("first", ("fp32",), 1, 2),
                 InvocationProfile("second", ("bf16",), 1, 2)]
        config = PlacementConfig((400,), 2, residency={key.id: "streamed" for key in parameters},
                                 streaming_slots=2, bandwidth=BandwidthProfile(h2d_bytes_per_second=100))
        stage = partition_pipeline(parameters, calls, config, schedule_factory=make_1f1b_schedule).stages[0]
        self.assertEqual(stage.streaming_buffer_bytes, 400)
        with self.assertRaises(InfeasiblePlacementError):
            partition_pipeline(parameters, calls, replace(config, stage_memory_bytes=(399,)),
                               schedule_factory=make_1f1b_schedule)

    def test_packed_optimizer_workspace_counts_all_unique_parameters(self) -> None:
        parameters = [ParameterProfile("a", 0, 0, optimizer_workspace_bytes=100),
                      ParameterProfile("b", 0, 0, optimizer_workspace_bytes=200)]
        calls = [InvocationProfile("first", ("a", "b"), 1, 2),
                 InvocationProfile("shared_again", ("a",), 1, 2)]
        config = PlacementConfig((600,), 2, optimizer_slots=2)
        stage = partition_pipeline(parameters, calls, config, schedule_factory=make_1f1b_schedule).stages[0]
        self.assertEqual(stage.workspace_bytes, 600)
        with self.assertRaises(InfeasiblePlacementError):
            partition_pipeline(parameters, calls, replace(config, stage_memory_bytes=(599,)),
                               schedule_factory=make_1f1b_schedule)

    def test_cpu_backing_includes_resident_and_streamed_weights_once(self) -> None:
        parameters = [ParameterProfile("resident", 100, 0), ParameterProfile("streamed", 200, 0)]
        calls = [InvocationProfile("first", ("resident", "streamed"), 1, 2),
                 InvocationProfile("shared_again", ("resident",), 1, 2)]
        config = PlacementConfig((1000,), 2, residency={"streamed": "streamed"},
                                 bandwidth=BandwidthProfile(h2d_bytes_per_second=100))
        stage = partition_pipeline(parameters, calls, config, schedule_factory=make_1f1b_schedule).stages[0]
        self.assertEqual(stage.cpu_weight_backing_bytes, 300)

    def test_uneven_work_is_not_partitioned_by_layer_count(self) -> None:
        parameters, invocations = model([1, 1, 1, 9])
        plan = partition_pipeline(parameters, invocations,
                                  PlacementConfig((10_000, 10_000), microbatches=4), schedule_factory=make_1f1b_schedule)
        self.assertEqual([stage.invocations for stage in plan.stages], [
            ("call0", "call1", "call2"), ("call3",),
        ])
        self.assertEqual(plan.bottleneck_seconds, 27)

    def test_dynamic_program_matches_exhaustive_minimax(self) -> None:
        costs = [2, 7, 1, 5, 3, 4]
        parameters, invocations = model(costs)
        plan = partition_pipeline(parameters, invocations,
                                  PlacementConfig((100_000,) * 3, microbatches=5), schedule_factory=make_1f1b_schedule)
        exhaustive = math.inf
        for cut1, cut2 in itertools.combinations(range(1, len(costs)), 2):
            exhaustive = min(exhaustive, max(3 * sum(costs[:cut1]),
                                             3 * sum(costs[cut1:cut2]),
                                             3 * sum(costs[cut2:])))
        self.assertEqual(plan.bottleneck_seconds, exhaustive)

    def test_reused_parameter_counts_once_but_work_and_activations_repeat(self) -> None:
        parameters = [ParameterProfile("shared", 100, 200, 400)]
        calls = [InvocationProfile("first", ("shared",), 2, 3, 10),
                 InvocationProfile("again", ("shared",), 2, 3, 10)]
        plan = partition_pipeline(parameters, calls, PlacementConfig((1000,), 4), schedule_factory=make_1f1b_schedule)
        stage = plan.stages[0]
        self.assertEqual(stage.resident_weight_bytes, 100)
        self.assertEqual(stage.gradient_bytes, 200)
        self.assertEqual(stage.cpu_optimizer_bytes_unsharded, 400)
        self.assertEqual(stage.activation_bytes, 20)
        self.assertEqual(stage.service_seconds, 10)
        with self.assertRaisesRegex(ValueError, "shared-parameter affinity"):
            partition_pipeline(parameters, calls, PlacementConfig((1000, 1000), 4), schedule_factory=make_1f1b_schedule)

    def test_shared_parameter_span_prevents_unsafe_middle_cut(self) -> None:
        params = [ParameterProfile("a", 10, 20), ParameterProfile("b", 10, 20),
                  ParameterProfile("c", 10, 20)]
        calls = [InvocationProfile("a0", ("a",), 1, 1),
                 InvocationProfile("b", ("b",), 1, 1),
                 InvocationProfile("a1", ("a",), 1, 1),
                 InvocationProfile("c", ("c",), 1, 1)]
        plan = partition_pipeline(params, calls, PlacementConfig((1000, 1000), 2), schedule_factory=make_1f1b_schedule)
        self.assertEqual(plan.stages[0].stop, 3)

    def test_streamed_memory_includes_current_and_prefetch_windows(self) -> None:
        parameters, invocations = model([1, 1, 1])
        resident = partition_pipeline(parameters, invocations, PlacementConfig((10_000,), 4), schedule_factory=make_1f1b_schedule)
        streamed = partition_pipeline(parameters, invocations, PlacementConfig(
            (10_000,), 4, residency={p.id: "streamed" for p in parameters}, streaming_slots=2,
            bandwidth=BandwidthProfile(h2d_bytes_per_second=1000)), schedule_factory=make_1f1b_schedule)
        resident_stage, streamed_stage = resident.stages[0], streamed.stages[0]
        self.assertEqual(streamed_stage.resident_weight_bytes, 0)
        self.assertEqual(streamed_stage.streaming_buffer_bytes, 200)
        self.assertEqual(streamed_stage.gradient_bytes, resident_stage.gradient_bytes)
        self.assertEqual(streamed_stage.cpu_weight_backing_bytes, 300)
        self.assertEqual(streamed_stage.h2d_bytes_per_microbatch, 600)
        self.assertEqual(streamed_stage.peak_gpu_bytes, resident_stage.peak_gpu_bytes - 100)
        self.assertAlmostEqual(streamed_stage.service_seconds, resident_stage.service_seconds + .6)

    def test_activation_memory_uses_actual_1f1b_liveness(self) -> None:
        parameters, invocations = model([1, 1, 1, 1])
        plan = partition_pipeline(parameters, invocations,
                                  PlacementConfig((10_000,) * 4, microbatches=8), schedule_factory=make_1f1b_schedule)
        self.assertEqual([stage.activation_bytes for stage in plan.stages], [40, 30, 20, 10])

    def test_retain_streamed_weights_use_one_shared_step_cache(self) -> None:
        parameters = [ParameterProfile("shared", 100, 200), ParameterProfile("other", 40, 80)]
        calls = [InvocationProfile("save", ("shared",), 1, 1, 60, activation_policy="retain"),
                 InvocationProfile("replay", ("shared", "other"), 1, 2, 20)]
        config = PlacementConfig((1000,), 4, residency={"shared": "streamed", "other": "streamed"},
                                 streaming_slots=2, bandwidth=BandwidthProfile(h2d_bytes_per_second=100))
        stage = partition_pipeline(parameters, calls, config, schedule_factory=make_1f1b_schedule).stages[0]
        self.assertEqual(stage.retained_weight_bytes, 100)
        self.assertEqual(stage.streaming_buffer_bytes, 80)
        self.assertEqual(stage.activation_bytes, 80)
        self.assertEqual(stage.peak_gpu_bytes, 540)
        self.assertEqual(stage.h2d_bytes_per_microbatch, 80)
        self.assertAlmostEqual(stage.service_seconds, 5 + .8 + .25)

    def test_retain_cache_is_included_in_placement_capacity(self) -> None:
        parameters = [ParameterProfile("weight", 100, 200)]
        calls = [InvocationProfile("save", ("weight",), 1, 1, 60, activation_policy="retain")]
        config = PlacementConfig((359,), 2, residency={"weight": "streamed"},
                                 bandwidth=BandwidthProfile(h2d_bytes_per_second=100))
        with self.assertRaises(InfeasiblePlacementError):
            partition_pipeline(parameters, calls, config, schedule_factory=make_1f1b_schedule)

    def test_memory_constraints_are_enforced(self) -> None:
        parameters, invocations = model([1, 1])
        with self.assertRaisesRegex(ValueError, "No feasible"):
            partition_pipeline(parameters, invocations, PlacementConfig((1, 1), 2), schedule_factory=make_1f1b_schedule)
        # The first stage retains two microbatches; the second only one.
        with self.assertRaisesRegex(ValueError, "No feasible"):
            partition_pipeline(parameters, invocations, PlacementConfig((329, 10_000), 2), schedule_factory=make_1f1b_schedule)
        plan = partition_pipeline(parameters, invocations, PlacementConfig((330, 320), 2), schedule_factory=make_1f1b_schedule)
        self.assertEqual([stage.peak_gpu_bytes for stage in plan.stages], [330, 320])

    def test_unknown_transfer_bandwidth_is_not_assumed_free(self) -> None:
        parameters, invocations = model([1, 1])
        with self.assertRaisesRegex(ValueError, "H2D bandwidth"):
            partition_pipeline(parameters, invocations, PlacementConfig(
                (10000,), 1, residency={"p0": "streamed"}), schedule_factory=make_1f1b_schedule)
        calls = [InvocationProfile("a", ("p0",), 1, 1, output_bytes=1024), invocations[1]]
        with self.assertRaisesRegex(ValueError, "pipeline bandwidth"):
            partition_pipeline(parameters, calls, PlacementConfig((10000, 10000), 1), schedule_factory=make_1f1b_schedule)

    def test_single_stage_needs_no_pipeline_bandwidth_for_internal_outputs(self) -> None:
        parameters, _ = model([1, 1])
        calls = [InvocationProfile("a", ("p0",), 1, 2, output_bytes=1024),
                 InvocationProfile("b", ("p1",), 3, 4, output_bytes=2048)]
        plan = partition_pipeline(parameters, calls, PlacementConfig((10000,), 2),
                                  schedule_factory=make_1f1b_schedule)
        self.assertEqual(len(plan.stages), 1)
        stage = plan.stages[0]
        self.assertEqual((stage.start, stage.stop, stage.invocations), (0, 2, ("a", "b")))
        self.assertEqual(stage.pipeline_bytes_per_microbatch, 0)
        self.assertEqual((stage.forward_seconds, stage.backward_seconds), (4, 6))

    def test_pipeline_bandwidth_is_charged_at_boundaries(self) -> None:
        parameters, _ = model([1, 1])
        calls = [InvocationProfile("a", ("p0",), 1, 1, output_bytes=100),
                 InvocationProfile("b", ("p1",), 1, 1)]
        plan = partition_pipeline(parameters, calls, PlacementConfig(
            (10000, 10000), 1, bandwidth=BandwidthProfile(pipeline_bytes_per_second=100)), schedule_factory=make_1f1b_schedule)
        self.assertEqual([stage.pipeline_bytes_per_microbatch for stage in plan.stages], [200, 200])
        self.assertEqual([stage.service_seconds for stage in plan.stages], [4, 4])

    def test_candidate_search_preserves_global_work_and_hardware(self) -> None:
        parameters, invocations = model([1, 1, 1, 1])
        candidates = [PlacementConfig((10000,) * pp, microbatches=2 * pp,
                                      data_parallel_degree=4 // pp) for pp in (1, 2, 4)]
        plans = search_pipeline_plans(parameters, invocations, candidates, schedule_factory=make_1f1b_schedule)
        self.assertEqual({len(plan.stages) for plan in plans}, {1, 2, 4})
        self.assertEqual([plan.estimated_step_seconds for plan in plans],
                         sorted(plan.estimated_step_seconds for plan in plans))
        with self.assertRaisesRegex(ValueError, "preserve global"):
            search_pipeline_plans(parameters, invocations, [
                candidates[0], PlacementConfig((10000, 10000), microbatches=2,
                                                data_parallel_degree=2)], schedule_factory=make_1f1b_schedule)

    def test_invalid_profiles_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ParameterProfile("x", -1, 0)
        with self.assertRaises(ValueError):
            InvocationProfile("x", (), float("nan"), 0)
        parameters, invocations = model([1])
        with self.assertRaisesRegex(ValueError, "unknown parameter"):
            partition_pipeline(parameters, [InvocationProfile("x", ("missing",), 1, 1)],
                               PlacementConfig((10000,), 1), schedule_factory=make_1f1b_schedule)
        with self.assertRaisesRegex(ValueError, "must be used"):
            partition_pipeline(parameters, [InvocationProfile("x", (), 1, 1)],
                               PlacementConfig((10000,), 1), schedule_factory=make_1f1b_schedule)


class OwnerAssignmentTests(unittest.TestCase):
    def test_whole_parameters_use_global_rank_ids_and_balance_state(self) -> None:
        params = [ParameterProfile(str(i), 1, 1, size) for i, size in enumerate([8, 7, 6, 5])]
        assignment = assign_optimizer_owners(params, [9, 2])
        self.assertEqual(set(assignment.owners), {parameter.id for parameter in params})
        self.assertEqual(assignment.state_bytes_by_rank, {2: 13, 9: 13})
        self.assertEqual(assignment.owners["0"], 2)

    def test_owner_state_memory_limits_and_compute_cost(self) -> None:
        params = [ParameterProfile("a", 1, 1, 5, optimizer_seconds=10),
                  ParameterProfile("b", 1, 1, 5, optimizer_seconds=1)]
        assignment = assign_optimizer_owners(params, [0, 1], balance_by="compute_seconds",
                                             state_memory_limits={0: 5, 1: 5})
        self.assertEqual(assignment.owners, {"a": 0, "b": 1})
        with self.assertRaisesRegex(ValueError, "No owner"):
            assign_optimizer_owners(params, [0], state_memory_limits={0: 9})


if __name__ == "__main__":
    unittest.main()

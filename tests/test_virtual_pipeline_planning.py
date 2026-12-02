"""Auto chunk boundaries honor work profiles and shared physical devices."""
from dataclasses import replace
from itertools import combinations
import unittest

from tierweave.core import ParallelMesh
from tierweave.planning import (
    BandwidthProfile, InfeasiblePlacementError, InvocationProfile, ParameterProfile,
    PipelineSearchLimitError, PlacementConfig, VirtualPipelineConfig, evaluate_virtual_pipeline,
    partition_pipeline, partition_virtual_pipeline, search_virtual_pipeline_plans,
)
from tierweave.training import make_1f1b_schedule, make_interleaved_1f1b_schedule


def model(costs, *, weight=100, gradient=200, activation=10):
    parameters = tuple(ParameterProfile(f"p{i}", weight, gradient, 400) for i in range(len(costs)))
    calls = tuple(InvocationProfile(f"block{i}", (f"p{i}",), cost, 2 * cost, activation)
                  for i, cost in enumerate(costs))
    return parameters, calls


def mesh(physical=2, replicas=1):
    return ParallelMesh.from_logical_shape(expert_dp_degree=replicas, pp_degree=physical)


def automatic(parameters, calls, topology=None, config=None):
    topology = topology or mesh()
    config = config or VirtualPipelineConfig({rank: 10**6 for rank in range(topology.world_size)}, 4)
    return partition_virtual_pipeline(parameters, calls, topology, config,
                                       schedule_factory=make_interleaved_1f1b_schedule)


def manual(parameters, calls, cuts, topology=None, config=None):
    topology = topology or mesh()
    config = config or VirtualPipelineConfig({rank: 10**6 for rank in range(topology.world_size)}, 4)
    return evaluate_virtual_pipeline(parameters, calls, topology, config, cuts=cuts,
                                      schedule_factory=make_interleaved_1f1b_schedule)


class VirtualPipelinePlanningTests(unittest.TestCase):
    def test_v1_uses_the_same_segment_accounting_as_ordinary_pp(self):
        parameters = tuple(ParameterProfile(f"p{i}", 20 * (i + 1), 40, 80,
            optimizer_workspace_bytes=10 * (i + 1), weight_dtype="float32" if i % 2 else "bfloat16")
            for i in range(6))
        calls = tuple(InvocationProfile(f"b{i}", (f"p{i}",), 1 + i, 2 + i,
            activation_bytes=10, workspace_bytes=7 * i, output_bytes=16,
            activation_policy="retain" if i == 1 else "recompute") for i in range(6))
        shared = dict(microbatches=4, streaming_slots=2, optimizer_slots=2,
            fixed_workspace_bytes=128, residency={f"p{i}": "streamed" for i in (0, 1, 2, 4, 5)},
            bandwidth=BandwidthProfile(h2d_bytes_per_second=1000, pipeline_bytes_per_second=2000),
            h2d_overlap_fraction=.2, pipeline_overlap_fraction=.3)
        for physical in (1, 2):
            ordinary = partition_pipeline(parameters, calls,
                PlacementConfig((10000,) * physical, **shared), schedule_factory=make_1f1b_schedule)
            virtual = evaluate_virtual_pipeline(parameters, calls, mesh(physical),
                VirtualPipelineConfig({rank: 10000 for rank in range(physical)}, virtual_chunks=1, **shared),
                cuts=tuple(stage.stop for stage in ordinary.stages),
                schedule_factory=make_interleaved_1f1b_schedule)
            self.assertEqual(virtual.stage_costs,
                tuple((stage.forward_seconds, stage.backward_seconds) for stage in ordinary.stages))
            for stage, report in zip(ordinary.stages, virtual.rank_memory):
                for name in ("resident_weight_bytes", "gradient_bytes", "retained_weight_bytes",
                             "streaming_buffer_bytes", "activation_bytes", "workspace_bytes",
                             "cpu_weight_backing_bytes", "cpu_optimizer_bytes_unsharded"):
                    with self.subTest(physical=physical, rank=report.rank, field=name):
                        self.assertEqual(getattr(stage, name), getattr(report, name))
                self.assertEqual(report.modeled_device_bytes,
                                 stage.peak_gpu_bytes + report.boundary_buffer_bytes)

    def test_profile_module_keeps_existing_import_identity(self):
        from tierweave.planning.placement import ParameterProfile as legacy
        from tierweave.planning.profiles import ParameterProfile as shared
        self.assertIs(ParameterProfile, legacy)
        self.assertIs(legacy, shared)

    def test_nonuniform_costs_produce_unequal_whole_block_chunks(self):
        parameters, calls = model((1, 1, 6, 1, 1, 1))
        plan = automatic(parameters, calls)
        sizes = tuple(stop - start for start, stop in zip((0, *plan.cuts[:-1]), plan.cuts))
        self.assertGreater(len(set(sizes)), 1)
        self.assertEqual(plan.cuts, (1, 2, 3, 6))
        self.assertTrue(plan.search_complete)
        self.assertEqual(plan.evaluated_candidates, 10)
        self.assertEqual(plan.layout.chunks_for_rank(1)[3], ("block3", "block4", "block5"))

    def test_exhaustive_choice_minimizes_full_schedule_not_only_largest_chunk(self):
        for costs in ((1, 8, 2, 3, 1, 2), (1, 1, 6, 1, 1, 1), (3, 2, 1, 1, 3, 2)):
            parameters, calls = model(costs)
            plan = automatic(parameters, calls)
            candidates = [manual(parameters, calls, (*cuts, len(calls)))
                          for cuts in combinations(range(1, len(calls)), 3)]
            self.assertEqual(plan.estimated_step_seconds,
                             min(candidate.estimated_step_seconds for candidate in candidates))
            self.assertEqual(plan.estimated_step_seconds, max(
                candidate.estimated_step_seconds for candidate in candidates if candidate.cuts == plan.cuts))

    def test_chunks_cannot_each_spend_a_full_physical_rank_budget(self):
        parameters, calls = model((1, 1, 1, 1), activation=0)
        config = VirtualPipelineConfig({0: 400, 1: 400}, 4)
        with self.assertRaisesRegex(InfeasiblePlacementError, "shared physical-rank"):
            automatic(parameters, calls, config=config)
        plan = automatic(parameters, calls, config=replace(config, rank_memory_bytes={0: 600, 1: 600}))
        self.assertEqual([report.modeled_device_bytes for report in plan.rank_memory], [600, 600])
        self.assertEqual([report.cpu_optimizer_bytes_unsharded for report in plan.rank_memory], [800, 800])

    def test_shared_streaming_window_uses_largest_local_working_set_once(self):
        parameters = tuple(ParameterProfile(f"p{i}", size, 0) for i, size in enumerate((100, 10, 150, 10)))
        calls = tuple(InvocationProfile(f"block{i}", (f"p{i}",), 1, 2) for i in range(4))
        config = VirtualPipelineConfig({0: 300, 1: 20}, 4,
            residency={parameter.id: "streamed" for parameter in parameters}, streaming_slots=2,
            bandwidth=BandwidthProfile(h2d_bytes_per_second=1000))
        plan = automatic(parameters, calls, config=config)
        self.assertEqual(plan.rank_memory[0].streaming_buffer_bytes, 300)
        self.assertEqual(plan.rank_memory[0].resident_weight_bytes, 0)
        self.assertAlmostEqual(plan.stage_costs[2][0], 1.15)

    def test_shared_parameters_are_never_split_across_chunks(self):
        parameters, calls = model((1, 2, 3, 4))
        repeated = (replace(calls[0], id="first"), replace(calls[0], id="again"), *calls[1:])
        plan = automatic(parameters, repeated)
        self.assertEqual(plan.cuts, (2, 3, 4, 5))
        with self.assertRaisesRegex(ValueError, "legal chunk stops"):
            manual(parameters, repeated, (1, 3, 4, 5))

    def test_mixed_weight_dtypes_reserve_separate_shared_slot_families(self):
        parameters, calls = model((1, 1, 1, 1), weight=100, gradient=0, activation=0)
        parameters = tuple(replace(parameter, weight_dtype="bfloat16" if index >= 2 else "float32")
                           for index, parameter in enumerate(parameters))
        config = VirtualPipelineConfig({0: 400, 1: 400}, 4,
            residency={parameter.id: "streamed" for parameter in parameters}, streaming_slots=2,
            bandwidth=BandwidthProfile(h2d_bytes_per_second=1000))
        plan = automatic(parameters, calls, config=config)
        self.assertEqual([report.streaming_buffer_bytes for report in plan.rank_memory], [400, 400])
        with self.assertRaises(InfeasiblePlacementError):
            automatic(parameters, calls, config=replace(config, rank_memory_bytes={0: 399, 1: 400}))

    def test_optimizer_workspace_bounds_packed_whole_parameter_buckets(self):
        parameters, calls = model((1, 1, 1, 1), weight=0, gradient=0, activation=0)
        parameters = tuple(replace(parameter, optimizer_workspace_bytes=100) for parameter in parameters)
        config = VirtualPipelineConfig({0: 400, 1: 400}, 4, optimizer_slots=2)
        plan = automatic(parameters, calls, config=config)
        self.assertEqual([report.workspace_bytes for report in plan.rank_memory], [400, 400])

    def test_activation_bytes_use_shared_physical_slot_occupants(self):
        parameters, calls = model((1, 1, 1, 1), weight=0, gradient=0)
        calls = tuple(replace(call, activation_bytes=10 * (index + 1)) for index, call in enumerate(calls))
        plan = automatic(parameters, calls)
        schedule = make_interleaved_1f1b_schedule(2, 4, 2)
        for report in plan.rank_memory:
            slot_bytes = {}
            for (stage, _), slot in schedule.activation_slots(report.rank).items():
                slot_bytes[slot] = max(slot_bytes.get(slot, 0), calls[stage].activation_bytes)
            self.assertEqual(report.activation_bytes, sum(slot_bytes.values()))

    def test_all_physical_replicas_obey_their_own_limits_and_rank_order(self):
        topology = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, rank_order=(3, 1, 2, 0))
        parameters, calls = model((1, 1, 1, 1), activation=0)
        config = VirtualPipelineConfig({0: 600, 1: 600, 2: 599, 3: 600}, 4)
        with self.assertRaises(InfeasiblePlacementError):
            automatic(parameters, calls, topology, config)
        plan = automatic(parameters, calls, topology, replace(config, rank_memory_bytes={rank: 600 for rank in range(4)}))
        self.assertEqual(plan.layout.stages_for_rank(3), (0, 2))
        self.assertEqual(plan.layout.stages_for_rank(0), (1, 3))

    def test_bounded_search_is_deterministic_and_never_claims_infeasibility(self):
        parameters, calls = model((1, 1, 5, 2, 3, 1, 1, 4, 2, 1))
        config = VirtualPipelineConfig({0: 10000, 1: 10000}, 4, max_candidates=3)
        left, right = automatic(parameters, calls, config=config), automatic(parameters, calls, config=config)
        self.assertEqual(left, right)
        self.assertFalse(left.search_complete)
        self.assertEqual(left.selection, "bounded")
        self.assertLessEqual(left.evaluated_candidates, 3)
        with self.assertRaisesRegex(PipelineSearchLimitError, "infeasibility is unproven"):
            automatic(parameters, calls, config=replace(config, rank_memory_bytes={0: 0, 1: 0}))

    def test_transfer_bandwidth_is_required_and_charged(self):
        parameters, calls = model((1, 1, 1, 1))
        calls = tuple(replace(call, output_bytes=100) for call in calls)
        with self.assertRaisesRegex(ValueError, "pipeline bandwidth"):
            automatic(parameters, calls)
        with self.assertRaisesRegex(ValueError, "pipeline bandwidth"):
            automatic(parameters, calls, config=VirtualPipelineConfig({0: 0, 1: 0}, 4))
        config = VirtualPipelineConfig({0: 10000, 1: 10000}, 4,
                                       bandwidth=BandwidthProfile(pipeline_bytes_per_second=100))
        plan = automatic(parameters, calls, config=config)
        self.assertEqual(plan.stage_costs, ((2, 3), (3, 4), (3, 4), (2, 3)))
        self.assertTrue(all(item.boundary_buffer_bytes > 0 for item in plan.rank_memory))

    def test_explicit_v_candidates_preserve_workload(self):
        parameters, calls = model((1,) * 8)
        config = VirtualPipelineConfig({0: 10000, 1: 10000}, 8)
        candidates = tuple(replace(config, virtual_chunks=count) for count in (1, 2, 3))
        plans = search_virtual_pipeline_plans(parameters, calls, mesh(), candidates,
                                               schedule_factory=make_interleaved_1f1b_schedule)
        self.assertEqual({plan.layout.virtual_chunks for plan in plans}, {1, 2, 3})
        self.assertEqual([plan.estimated_step_seconds for plan in plans], sorted(plan.estimated_step_seconds for plan in plans))
        with self.assertRaisesRegex(ValueError, "workload"):
            search_virtual_pipeline_plans(parameters, calls, mesh(), (config, replace(config, microbatches=4)),
                                          schedule_factory=make_interleaved_1f1b_schedule)

    def test_invalid_config_and_schedule_dimensions_rejected(self):
        for kwargs in ({"virtual_chunks": True}, {"max_candidates": 0}, {"rank_memory_bytes": {False: 10}},
                       {"rank_memory_bytes": {}}, {"h2d_overlap_fraction": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                VirtualPipelineConfig(**{**dict(rank_memory_bytes={0: 10000, 1: 10000}, microbatches=4), **kwargs})
        parameters, calls = model((1, 1, 1, 1))
        with self.assertRaisesRegex(ValueError, "Schedule dimensions"):
            partition_virtual_pipeline(parameters, calls, mesh(), VirtualPipelineConfig({0: 10000, 1: 10000}, 4),
                schedule_factory=lambda p, m, v: make_interleaved_1f1b_schedule(p, m, 1))

    def test_planned_layout_compiles_through_the_real_preview_adapter(self):
        from examples.inspect_virtual_pipeline import planned_description
        from tierweave.training import compile_training_preview

        plan, description = planned_description()
        payload = compile_training_preview(description).to_dict()
        self.assertEqual(len(payload["ranks"]), 4)
        self.assertEqual(description.pipeline_layout, plan.layout)
        self.assertEqual(description.stage_costs, plan.stage_costs)
        self.assertFalse(payload["metadata"]["runtime_verified"])


if __name__ == "__main__":
    unittest.main()

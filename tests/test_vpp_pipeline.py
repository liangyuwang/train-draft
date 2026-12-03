"""Static VPP schedules, physical buffer bounds and cross-rank wire safety."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_rank_graph, validate_joint_graphs
from tierweave.core import (
    GroupRegistry,
    GroupSpec,
    Lane,
    ParallelMesh,
    ParallelTopology,
    PipelinePath,
    SchedulingPolicy,
    Task,
    TensorSpec,
    validate_manifests,
)
from tierweave.training.state.ownership import ParameterPlacement
from tierweave.training.pipeline.builder import PipelineGraphBuilder, StageCallbacks, _topological_order
from tierweave.training.compilation.joint import plan_joint_communication
from tierweave.training.pipeline.schedules import Phase, make_1f1b_schedule, make_interleaved_1f1b_schedule


def build(layout, rank, microbatches, chunks, *, lowerers=None, fence=True, costs=()):
    physical = layout.pp_degree
    stage = layout.stage_of(rank)
    builder = PipelineGraphBuilder(layout, rank,
        (TensorSpec((2, 4), "bfloat16"),) * (physical * chunks - 1),
        SimpleNamespace(groups=SimpleNamespace(mesh=layout, rank=rank)),
        gradient_boundaries=(TensorSpec((2, 4), "float32"),) * (physical * chunks - 1),
        virtual_chunks=chunks, stage_costs=costs)
    if lowerers is not None:
        return builder.build(microbatches, lowerer=lowerers, synchronize_step=fence)
    callbacks = {logical: StageCallbacks(lambda *_: None, lambda *_: None)
                 for logical in range(stage, physical * chunks, physical)}
    return builder.build(microbatches, callbacks=callbacks, input_fn=lambda _: None,
                         loss_grad_fn=lambda *_: None, synchronize_step=fence)


class RetirementLowerer:
    def setup(self, graph):
        pass

    def input(self, graph, task_id, microbatch, dependencies):
        graph.add(Task(task_id, Lane.H2D, lambda _: None, dependencies))

    def forward(self, graph, task_id, microbatch, input_id, dependencies):
        graph.add(Task(task_id, Lane.COMPUTE, lambda _: None, dependencies))

    def backward(self, graph, task_id, microbatch, gradient_id, dependencies):
        graph.add(Task(task_id, Lane.COMPUTE, lambda _: None, dependencies))
        retired = task_id + ".retired"
        graph.add(Task(retired, Lane.CPU, lambda _: None, (task_id,)))
        return retired

    def loss_gradient(self, graph, task_id, microbatch, output_id):
        graph.add(Task(task_id, Lane.COMPUTE, lambda _: None, (output_id,)))


class VPPScheduleTests(unittest.TestCase):
    def test_one_chunk_is_exactly_existing_schedule_for_all_microbatch_counts(self):
        for physical in (1, 2, 4):
            for microbatches in (1, 2, 7):
                self.assertEqual(make_interleaved_1f1b_schedule(physical, microbatches, 1),
                                 make_1f1b_schedule(physical, microbatches))

    def test_grouped_interleaving_and_physical_order(self):
        schedule = make_interleaved_1f1b_schedule(2, 4, 2)
        rank_zero = tuple((op.stage, op.microbatch, op.phase.value) for op in schedule.per_rank[0])
        self.assertEqual(rank_zero[:6], (
            (0, 0, "forward"), (0, 1, "forward"), (2, 0, "forward"),
            (2, 1, "forward"), (0, 2, "forward"), (2, 0, "backward")))
        for sequence in schedule.per_rank:
            for previous, operation in zip(sequence, sequence[1:]):
                self.assertIn(previous.id, schedule.dependencies()[operation.id])
        self.assertGreater(schedule.max_live_on_rank(0), schedule.max_live_microbatches(0))

    def test_grid_covers_every_chunk_once_and_is_acyclic(self):
        for physical in (1, 2, 3, 4):
            for chunks in (2, 3):
                for microbatches in (physical, physical * 2, physical * 3):
                    with self.subTest(physical=physical, chunks=chunks, microbatches=microbatches):
                        schedule = make_interleaved_1f1b_schedule(physical, microbatches, chunks)
                        self.assertEqual(len(schedule.topological_order()), 2 * physical * chunks * microbatches)
                        for stage in range(schedule.stages):
                            for phase in Phase:
                                self.assertEqual([op.microbatch for op in schedule.per_stage[stage] if op.phase is phase],
                                                 list(range(microbatches)))

    def test_unsupported_and_invalid_dimensions_are_explicit(self):
        for args in ((2, 3, 2), (4, 2, 2), (2, 0, 2), (False, 2, 2), (2, 2, 0)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                make_interleaved_1f1b_schedule(*args)


class VPPPipelineTests(unittest.TestCase):
    def test_unequal_profile_costs_drive_wire_order_without_extra_compute_barriers(self):
        topology = ParallelMesh(2, 1, 2).to_topology()
        costs = ((1.0, 3.0), (9.0, 2.0), (2.0, 7.0), (0.0, 0.0))
        plans = {rank: build(topology, rank, 8, 2, costs=costs, fence=False) for rank in range(2)}
        dependencies, durations = {}, {}
        for rank, plan in plans.items():
            def key(task_id):
                order = plan.graph.tasks[task_id].communication_order
                return f"wire{order}" if order is not None else f"rank{rank}/{task_id}"

            for task_id, deps in plan.graph.effective_dependencies().items():
                dependencies.setdefault(key(task_id), set()).update(key(dep) for dep in deps)
                durations[key(task_id)] = plan.graph.tasks[task_id].estimated_seconds
            for (stage, _), task_id in plan.forward_ids.items():
                self.assertEqual(plan.graph.tasks[task_id].estimated_seconds, costs[stage][0])
            for (stage, _), task_id in plan.backward_ids.items():
                self.assertEqual(plan.graph.tasks[task_id].estimated_seconds, costs[stage][1])
        elapsed = {}
        for node in _topological_order(dependencies):
            elapsed[node] = durations[node] + max((elapsed[dep] for dep in dependencies[node]), default=0)
        schedule = make_interleaved_1f1b_schedule(2, 8, 2)
        expected, logical = {}, schedule.dependencies()
        for operation in schedule.topological_order():
            cost = costs[operation.stage][0 if operation.phase is Phase.FORWARD else 1]
            expected[operation.id] = cost + max((expected[dep] for dep in logical[operation.id]), default=0)
        self.assertEqual(max(elapsed.values()), max(expected.values()))
        nominal = build(topology, 0, 8, 2, fence=False)
        self.assertNotEqual(plans[0].global_communication, nominal.global_communication)

    def test_single_chunk_builder_preserves_existing_graph(self):
        layout = ParallelMesh(2, 1, 2).to_topology()
        for rank in range(2):
            callback = StageCallbacks(lambda *_: None, lambda *_: None)
            builder = PipelineGraphBuilder(layout, rank, (TensorSpec((2, 4), "bfloat16"),),
                SimpleNamespace(groups=SimpleNamespace(mesh=layout, rank=rank)))
            ordinary = builder.build(3, callback, input_fn=lambda _: None, loss_grad_fn=lambda *_: None)
            mapped = builder.build(3, {rank: callback}, input_fn=lambda _: None, loss_grad_fn=lambda *_: None)
            self.assertEqual(ordinary.graph.execution_signature(), mapped.graph.execution_signature())
            self.assertEqual(ordinary.manifests, mapped.manifests)
            self.assertEqual(set(mapped.forward_ids), {0, 1, 2})

    def test_cross_rank_certification_with_serial_and_concurrent_communication(self):
        # Certifies host issue order, wire matching and resources, including a
        # one-task in-flight limit. No CUDA/NCCL performance is inferred here.
        for physical, chunks, microbatches in ((1, 2, 2), (2, 2, 2), (2, 3, 6), (4, 2, 8), (4, 3, 12)):
            layout = ParallelMesh(physical, 1, physical).to_topology()
            plans = {rank: build(layout, rank, microbatches, chunks) for rank in range(physical)}
            reference = plans[0].manifests
            validate_manifests(layout.groups(), reference)
            for concurrent in (False, True):
                for limit in (1, 2, 64):
                    with self.subTest(physical=physical, chunks=chunks, microbatches=microbatches,
                                      concurrent=concurrent, limit=limit):
                        for plan in plans.values():
                            self.assertEqual(plan.manifests, reference)
                            plan.graph.communication_concurrency = concurrent
                            plan.graph.scheduling = SchedulingPolicy(max_in_flight=limit)
                        validate_joint_graphs(layout,
                            {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()}, reference)

    def test_wire_order_preserves_interleaving_critical_path(self):
        # Zero wire cost isolates accidental ordering barriers. Normalize the
        # full model's forward/backward work across V chunks (1/V and 2/V).
        # This is a graph regression test, not a measured speedup prediction.
        for physical, chunks, microbatches in ((2, 2, 8), (4, 2, 16), (4, 3, 12), (8, 2, 16)):
            layout = ParallelMesh(physical, 1, physical).to_topology()
            plans = {rank: build(layout, rank, microbatches, chunks, fence=False)
                     for rank in range(physical)}
            placements = tuple(ParameterPlacement(f"p{stage}", stage,
                f"dense_dp/{stage % physical}", stage % physical, (2, 2), "float32")
                for stage in range(physical * chunks))
            joint = plan_joint_communication(layout, plans[0], placements,
                microbatches=microbatches, parameter_order=tuple(item.key for item in placements), statistics=False)
            # Inserting DP/owner work must preserve the chosen PP wire order.
            self.assertEqual(sorted(joint.pp_orders.values()),
                             [joint.pp_orders[index] for index in sorted(joint.pp_orders)])
            schedule = make_interleaved_1f1b_schedule(physical, microbatches, chunks)
            logical = schedule.dependencies()
            expected = {}
            for operation in schedule.topological_order():
                cost = (1 if operation.phase is Phase.FORWARD else 2) / chunks
                expected[operation.id] = cost + max((expected[dep] for dep in logical[operation.id]), default=0)
            for integrated in (False, True):
                dependencies, costs = {}, {}
                for rank, plan in plans.items():
                    graph = plan.graph.copy()
                    if integrated:
                        for task_id, task in graph.tasks.items():
                            if task.communication_order is not None:
                                graph.tasks[task_id] = replace(task, communication_order=joint.pp_orders[task.communication_order])

                    def key(task_id):
                        ordinal = graph.tasks[task_id].communication_order
                        return f"wire{ordinal}" if ordinal is not None else f"rank{rank}/{task_id}"

                    for task_id, deps in graph.effective_dependencies().items():
                        dependencies.setdefault(key(task_id), set()).update(key(dep) for dep in deps)
                        costs[key(task_id)] = ((1 if task_id.endswith(".forward") else 2) / chunks
                                              if task_id in {*plan.forward_ids.values(), *plan.backward_ids.values()} else 0)
                elapsed = {}
                for node in _topological_order(dependencies):
                    elapsed[node] = costs[node] + max((elapsed[dep] for dep in dependencies[node]), default=0)
                with self.subTest(physical=physical, chunks=chunks, integrated=integrated):
                    self.assertAlmostEqual(max(elapsed.values()), max(expected.values()))

    def test_wraparound_uses_physical_paths_and_declared_wire_dtypes(self):
        paths = (PipelinePath((2, 0), "route/a"), PipelinePath((3, 1), "route/b"))
        layout = ParallelTopology(GroupRegistry(4, tuple(
            GroupSpec(path.group, "opaque", tuple(sorted(path.ranks))) for path in paths)), paths)
        plans = {rank: build(layout, rank, 4, 2) for rank in range(4)}
        for rank, plan in plans.items():
            self.assertEqual(plan.virtual_chunks, 2)
            self.assertEqual(len(plan.forward_ids), 8)
            path = layout.path_for_rank(rank)
            physical = layout.stage_of(rank)
            self.assertEqual({stage for stage, mb in plan.forward_ids}, {physical, physical + 2})
            for call in plan.manifests[rank]:
                if call.group != "world":
                    self.assertEqual(call.group, path.group)
                    self.assertEqual(call.peer, path.ranks[1 - physical])
            if physical == 1:
                task = plan.graph.tasks["pipeline.transfer.stage1.mb0.forward.send"]
                call = next(call for call in plan.manifests[rank] if call.order == task.communication_order)
                self.assertEqual((call.operation, call.dtype, call.peer), ("send", "bfloat16", path.ranks[0]))
            else:
                task = plan.graph.tasks["pipeline.transfer.stage2.mb0.backward.send"]
                call = next(call for call in plan.manifests[rank] if call.order == task.communication_order)
                self.assertEqual((call.operation, call.dtype, call.peer), ("send", "float32", path.ranks[1]))
        for plan in plans.values():
            plan.graph.scheduling = SchedulingPolicy(max_in_flight=64)
        validate_joint_graphs(layout, {rank: describe_rank_graph(plan.graph) for rank, plan in plans.items()},
                              plans[0].manifests)

    def test_combined_activation_slots_wait_for_real_retirement_across_chunks(self):
        layout = ParallelMesh(2, 1, 2).to_topology()
        schedule = make_interleaved_1f1b_schedule(2, 8, 3)
        for rank in range(2):
            plan = build(layout, rank, 8, 3, lowerers={stage: RetirementLowerer() for stage in range(rank, 6, 2)})
            self.assertEqual(plan.max_live_microbatches, schedule.max_live_on_rank(rank))
            activation_gates = [task for key, task in plan.graph.tasks.items() if key.endswith(".activation_slot")]
            self.assertEqual(len(activation_gates), 8 * 3 - schedule.max_live_on_rank(rank))
            cross_chunk = False
            for task in activation_gates:
                predecessor = task.dependencies[0]
                self.assertIs(task.lane, Lane.CPU)
                self.assertIn(predecessor + ".retired", task.dependencies)
                cross_chunk |= task.id.split(".")[1] != predecessor.split(".")[1]
            self.assertTrue(cross_chunk)
            for key, task in plan.graph.tasks.items():
                if key.endswith(".gradient_slot"):
                    self.assertIn(task.dependencies[0] + ".retired", task.dependencies)

    def test_single_physical_stage_uses_local_edges_and_no_self_send(self):
        layout = ParallelMesh(1, 1, 1).to_topology()
        plan = build(layout, 0, 3, 2, fence=False)
        self.assertEqual(plan.global_communication, ())
        self.assertEqual(plan.manifests, {0: ()})
        self.assertEqual(plan.graph.tasks["pipeline.transfer.stage0.mb0.forward"].lane, Lane.COMPUTE)
        self.assertEqual(plan.graph.tasks["pipeline.transfer.stage1.mb0.backward"].lane, Lane.COMPUTE)

    def test_chunk_mapping_and_boundary_count_are_checked(self):
        layout = ParallelMesh(2, 1, 2).to_topology()
        communicator = SimpleNamespace(groups=SimpleNamespace(mesh=layout, rank=0))
        with self.assertRaisesRegex(ValueError, "specification"):
            PipelineGraphBuilder(layout, 0, (TensorSpec((2, 2), "float32"),), communicator, virtual_chunks=2)
        builder = PipelineGraphBuilder(layout, 0, (TensorSpec((2, 2), "float32"),) * 3,
                                       communicator, virtual_chunks=2)
        with self.assertRaisesRegex(ValueError, "mapping"):
            builder.build(2, StageCallbacks(lambda *_: None, lambda *_: None), input_fn=lambda _: None)
        with self.assertRaisesRegex(ValueError, "mapping"):
            builder.build(2, {0: StageCallbacks(lambda *_: None, lambda *_: None)}, input_fn=lambda _: None)


if __name__ == "__main__":
    unittest.main()

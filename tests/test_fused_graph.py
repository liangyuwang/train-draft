"""Fused graph contract and scheduling definitions; no runtime is required."""
from dataclasses import FrozenInstanceError, replace
import unittest

from tierweave.core import (
    FusedOpContract, Lane, SchedulingPolicy, Task, TaskContext, TaskGraph,
    ordered_completion_predecessors,
)


def contract(*, ordering="completion", domain=None, **changes):
    fields = dict(protocol="example.fused.v1", group="world", signature="fp32:4x4",
                  ordering=ordering, launch_domain=domain)
    fields.update(changes)
    return FusedOpContract(**fields)


def action(_):
    raise AssertionError("Graph inspection must never execute actions")


class FusedContractTests(unittest.TestCase):
    def test_contract_has_explicit_whole_task_and_progress_semantics(self):
        declared = contract()
        self.assertEqual(declared.ordering, "completion")
        self.assertIsNone(declared.launch_domain)
        self.assertEqual(declared.completion, "task")
        self.assertEqual(declared.progress, "self_contained")
        with self.assertRaises(FrozenInstanceError):
            declared.signature = "changed"
        for changes in (
            {"protocol": ""}, {"group": " "}, {"signature": 4},
            {"ordering": "unknown"}, {"completion": "partial"},
            {"progress": "needs_next_task"}, {"launch_domain": "domain"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                contract(**changes)
        for domain in (None, "", " ", 1):
            with self.subTest(domain=domain), self.assertRaises(ValueError):
                contract(ordering="launch", domain=domain)

    def test_launch_cohorts_only_share_adjacent_identical_domains(self):
        launch_a = contract(ordering="launch", domain="a")
        launch_b = contract(ordering="launch", domain="b")
        sequence = (None, launch_a, launch_a, launch_b, launch_b, None,
                    contract(), launch_a)
        self.assertEqual(ordered_completion_predecessors(sequence), (
            (), (0,), (0,), (1, 2), (1, 2), (3, 4), (5,), (6,),
        ))
        self.assertEqual(ordered_completion_predecessors(()), ())
        self.assertEqual(ordered_completion_predecessors((None, None)), ((), (0,)))
        with self.assertRaises(TypeError):
            ordered_completion_predecessors((object(),))

    def test_task_lanes_orders_and_legacy_positionals_remain_explicit(self):
        declared = contract()
        for lane in (Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.COMM):
            task = Task("fused", lane, action, communication_order=0, fused=declared)
            self.assertIs(task.fused, declared)
        for lane in (Lane.CPU, Lane.H2D, Lane.D2H):
            with self.subTest(lane=lane), self.assertRaises(ValueError):
                Task("fused", lane, action, communication_order=0, fused=declared)
        with self.assertRaisesRegex(ValueError, "communication_order"):
            Task("fused", Lane.COMPUTE, action, fused=declared)
        with self.assertRaises(TypeError):
            Task("fused", Lane.COMPUTE, action, communication_order=0, fused="protocol")
        with self.assertRaisesRegex(ValueError, "communication lane"):
            Task("legacy", Lane.COMPUTE, action, communication_order=0)
        legacy = Task("legacy", Lane.COMM, action, (), 0, 0.0, {}, 3)
        self.assertEqual(legacy.communication_order, 3)
        self.assertIsNone(legacy.fused)
        context = TaskContext("fused", {}, None, fused=declared)
        self.assertIs(context.fused, declared)

    def test_scheduling_policy_snapshots_positive_integer_budgets(self):
        capacities = {"scratch": 2}
        policy = SchedulingPolicy(capacities, max_in_flight=3)
        capacities["scratch"] = 99
        self.assertEqual(dict(policy.capacities), {"scratch": 2})
        with self.assertRaises(TypeError):
            policy.capacities["scratch"] = 4
        for capacities in ({"": 1}, {"scratch": 0}, {"scratch": True}, {"scratch": 1.5}):
            with self.subTest(capacities=capacities), self.assertRaises(ValueError):
                SchedulingPolicy(capacities)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                SchedulingPolicy(max_in_flight=limit)
        with self.assertRaises(TypeError):
            SchedulingPolicy([("scratch", 1)])


class FusedGraphTests(unittest.TestCase):
    def test_every_fused_graph_requires_physical_scheduling_metadata(self):
        for declared in (contract(), contract(ordering="launch", domain="domain")):
            with self.subTest(ordering=declared.ordering):
                graph = TaskGraph()
                graph.add(Task("fused", Lane.COMPUTE, action, communication_order=0, fused=declared))
                with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
                    graph.validate()
                with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
                    graph.effective_dependencies()

    def test_launch_order_is_separate_from_tensor_completion_dependencies(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        declared = contract(ordering="launch", domain="domain")
        graph.add(Task("a", Lane.COMPUTE, action, communication_order=0, fused=declared))
        graph.add(Task("b", Lane.AUX_COMPUTE, action, communication_order=1, fused=declared))
        graph.add(Task("consume", Lane.CPU, action, ("a",)))
        graph.validate()
        self.assertEqual(graph.launch_dependencies(), {"a": (), "b": ("a",), "consume": ()})
        self.assertEqual(graph.effective_dependencies()["b"], ())
        self.assertEqual(graph.effective_dependencies()["consume"], ("a",))
        self.assertEqual(graph.topological_order(include_communication=True), ("a", "b", "consume"))

    def test_leaving_a_launch_cohort_waits_for_every_member(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        declared = contract(ordering="launch", domain="domain")
        graph.add(Task("a", Lane.COMPUTE, action, communication_order=0, fused=declared))
        graph.add(Task("b", Lane.AUX_COMPUTE, action, communication_order=1, fused=declared))
        graph.add(Task("legacy", Lane.COMM, action, communication_order=2))
        graph.validate()
        self.assertEqual(graph.effective_dependencies()["legacy"], ("a", "b"))
        self.assertEqual(graph.launch_dependencies()["legacy"], ("b",))

    def test_launch_order_cannot_reverse_an_explicit_completion_dependency(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        declared = contract(ordering="launch", domain="domain")
        graph.add(Task("early", Lane.COMPUTE, action, ("later",), communication_order=0, fused=declared))
        graph.add(Task("later", Lane.AUX_COMPUTE, action, communication_order=1, fused=declared))
        with self.assertRaisesRegex(ValueError, "Communication order conflicts"):
            graph.validate()

    def test_cuda_lane_fifo_does_not_serialize_independent_cpu_tasks(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        declared = contract(ordering="launch", domain="domain")
        graph.add(Task("a", Lane.COMPUTE, action, communication_order=0, fused=declared))
        graph.add(Task("b", Lane.COMPUTE, action, communication_order=1, fused=declared))
        graph.add(Task("cpu_a", Lane.CPU, action))
        graph.add(Task("cpu_b", Lane.CPU, action))
        graph.validate()
        dependencies = graph.effective_dependencies()
        self.assertIn("a", dependencies["b"])
        self.assertEqual(dependencies["cpu_a"], ())
        self.assertEqual(dependencies["cpu_b"], ())

    def test_every_non_cpu_lane_retains_completion_fifo(self):
        for lane in Lane:
            if lane is Lane.CPU:
                continue
            with self.subTest(lane=lane):
                graph = TaskGraph(scheduling=SchedulingPolicy())
                ordered = lane in {Lane.COMM, Lane.CPU_COMM}
                graph.add(Task("a", lane, action, communication_order=0 if ordered else None))
                graph.add(Task("b", lane, action, communication_order=1 if ordered else None))
                self.assertEqual(graph.effective_dependencies()["b"], ("a",))

    def test_cpu_dependencies_and_admission_bounds_remain_completion_gates(self):
        cases = (
            (SchedulingPolicy(), ("a",), {}),
            (SchedulingPolicy(max_in_flight=1), (), {}),
            (SchedulingPolicy({"slot": 1}), (), {"slot": 1}),
        )
        for policy, dependencies, resources in cases:
            with self.subTest(policy=policy, dependencies=dependencies):
                graph = TaskGraph(scheduling=policy)
                graph.add(Task("a", Lane.CPU, action, resources=resources))
                graph.add(Task("b", Lane.CPU, action, dependencies, resources=resources))
                self.assertEqual(graph.effective_dependencies()["b"], ("a",))
                graph.validate()

    def test_resource_admission_wave_waits_for_all_previous_members(self):
        graph = TaskGraph(scheduling=SchedulingPolicy({"scratch": 2}))
        lanes = (Lane.H2D, Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.D2H)
        for key, lane in zip("abcd", lanes):
            graph.add(Task(key, lane, action, resources={"scratch": 1}))
        graph.add(Task("e", Lane.CPU, action))
        dependencies = graph.effective_dependencies()
        self.assertEqual(dependencies["a"], ())
        self.assertEqual(dependencies["b"], ())
        for key in "cde":
            self.assertEqual(dependencies[key], ("a", "b"))
        graph.validate()

    def test_in_flight_admission_wave_includes_tasks_without_resource_claims(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=2))
        lanes = (Lane.H2D, Lane.COMPUTE, Lane.AUX_COMPUTE, Lane.D2H, Lane.CPU)
        for key, lane in zip("abcde", lanes):
            graph.add(Task(key, lane, action))
        dependencies = graph.effective_dependencies()
        self.assertEqual(dependencies["c"], ("a", "b"))
        self.assertEqual(dependencies["d"], ("a", "b"))
        self.assertEqual(dependencies["e"], ("c", "d"))
        graph.validate()

    def test_admission_respects_ready_priority_without_bypassing_completion(self):
        for policy, resources in ((SchedulingPolicy(max_in_flight=1), {}),
                                  (SchedulingPolicy({"slot": 1}), {"slot": 1})):
            with self.subTest(policy=policy):
                graph = TaskGraph(scheduling=policy)
                graph.add(Task("producer", Lane.COMPUTE, action, resources=resources))
                graph.add(Task("a_later", Lane.COMPUTE, action, ("producer",), resources=resources))
                graph.add(Task("z_ready", Lane.COMM, action, ("producer",), priority=10,
                               resources=resources))
                dependencies = graph.effective_dependencies()
                self.assertEqual(dependencies["z_ready"], ("producer",))
                self.assertIn("z_ready", dependencies["a_later"])
                graph.validate()

    def test_admission_priority_cannot_reorder_collective_sequence(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=1))
        graph.add(Task("first", Lane.COMM, action, communication_order=0))
        graph.add(Task("second", Lane.COMM, action, priority=100, communication_order=1))
        self.assertIn("first", graph.effective_dependencies()["second"])
        self.assertEqual(graph.topological_order(include_communication=True), ("first", "second"))

    def test_unknown_and_oversized_claims_fail_before_execution(self):
        for capacities, resources, message in (
            ({}, {"scratch": 1}, "No scheduling capacity"),
            ({"scratch": 1}, {"scratch": 2}, "exceeds scheduling capacity"),
        ):
            with self.subTest(resources=resources):
                graph = TaskGraph(scheduling=SchedulingPolicy(capacities))
                graph.add(Task("a", Lane.COMPUTE, action, resources=resources))
                with self.assertRaisesRegex(ValueError, message):
                    graph.effective_dependencies()

    def test_legacy_completion_chain_and_cost_scoring_are_preserved(self):
        graph = TaskGraph()
        graph.add(Task("a", Lane.COMM, action, estimated_seconds=2, communication_order=0))
        graph.add(Task("b", Lane.COMM, action, estimated_seconds=3, communication_order=1))
        self.assertEqual(graph.effective_dependencies(), {"a": (), "b": ("a",)})
        self.assertEqual(graph.critical_paths(), {"b": 3, "a": 5})

    def test_execution_signature_covers_scheduling_but_excludes_action_identity(self):
        graph = TaskGraph(scheduling=SchedulingPolicy({"scratch": 2}, max_in_flight=3))
        declared = contract(ordering="launch", domain="domain")
        graph.add(Task("source", Lane.H2D, action))
        graph.add(Task("fused", Lane.COMPUTE, action, ("source",), resources={"scratch": 1},
                       communication_order=0, fused=declared))
        signature = graph.execution_signature()
        self.assertIsInstance(hash(signature), int)
        same = graph.copy()
        same.tasks["fused"] = replace(same.tasks["fused"], action=lambda _: None)
        self.assertEqual(same.execution_signature(), signature)
        for changes in (
            {"lane": Lane.AUX_COMPUTE}, {"dependencies": ()}, {"resources": {"scratch": 2}},
            {"priority": 1}, {"estimated_seconds": 0.1}, {"communication_order": 2},
            {"fused": replace(declared, signature="fp16:4x4")},
            {"fused": replace(declared, launch_domain="another")},
        ):
            with self.subTest(changes=changes):
                changed = graph.copy()
                changed.tasks["fused"] = replace(changed.tasks["fused"], **changes)
                self.assertNotEqual(changed.execution_signature(), signature)
        for policy in (SchedulingPolicy({"scratch": 3}, max_in_flight=3),
                       SchedulingPolicy({"scratch": 2}, max_in_flight=4)):
            changed = graph.copy()
            changed.scheduling = policy
            self.assertNotEqual(changed.execution_signature(), signature)

    def test_copy_preserves_certificate_and_add_invalidates_it(self):
        graph = TaskGraph(scheduling=SchedulingPolicy())
        graph.add(Task("fused", Lane.COMPUTE, action, communication_order=0, fused=contract()))
        graph.fused_certificate = graph.execution_signature()
        copied = graph.copy()
        self.assertIs(copied.scheduling, graph.scheduling)
        self.assertEqual(copied.fused_certificate, graph.fused_certificate)
        copied.add(Task("later", Lane.CPU, action, ("fused",)))
        self.assertIsNone(copied.fused_certificate)
        self.assertEqual(graph.fused_certificate, graph.execution_signature())


if __name__ == "__main__":
    unittest.main()

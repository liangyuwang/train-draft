"""Fused contract/certification specifications for later external validation.

These definitions were authored through source inspection only. They exercise
metadata and pre-execution rejection, never tensor kernels or network traffic.
"""
from dataclasses import replace
import unittest

from tierweave.compiler import (
    certify_distributed_graphs,
    certify_rank_graph,
    describe_rank_graph,
    deterministic_topological_order,
    validate_joint_graphs,
)
from tierweave.core import (
    CommunicationCall,
    FusedOpContract,
    Lane,
    ParallelMesh,
    SchedulingPolicy,
    Task,
    TaskGraph,
    validate_manifests,
)
from tierweave.runtime import Executor


def must_not_execute(context):
    raise AssertionError("Certification and rejected executions must not run actions")


def contract(*, ordering="launch", domain="test.concurrent.v1", signature="tensor[4]:float32"):
    return FusedOpContract(
        protocol="test.fused.v1", group="world", signature=signature,
        ordering=ordering, launch_domain=domain if ordering == "launch" else None,
    )


def fused_task(name, order, lane, *, specification=None, dependencies=(), resources=None):
    return Task(name, lane, must_not_execute, dependencies,
                resources=resources or {}, communication_order=order,
                fused=specification or contract())


def manifests_for(graphs):
    return {
        rank: tuple(CommunicationCall(
            graph.tasks[key].communication_order, graph.tasks[key].fused.group,
            "fused", (), "fused", fused=graph.tasks[key].fused,
        ) for key in graph.communication_sequence())
        for rank, graph in graphs.items()
    }


def paired_graphs(*, resources=None, capacities=None, max_in_flight=8):
    graphs = {}
    for rank in range(2):
        graph = TaskGraph(scheduling=SchedulingPolicy(
            capacities=capacities or {}, max_in_flight=max_in_flight,
        ))
        graph.add(fused_task("first", 0, Lane.COMPUTE, resources=resources))
        graph.add(fused_task("second", 1, Lane.AUX_COMPUTE, resources=resources))
        graphs[rank] = graph
    return graphs


class NeverRunBackend:
    """Only verify that rejection occurs before consulting execution support."""

    def __init__(self):
        self.validations = 0

    def validate_graph(self, graph):
        self.validations += 1
        raise AssertionError("Invalid certificates/budgets must be rejected first")

    def can_submit(self, task, dependencies):
        raise AssertionError("No task may be submitted")

    def submit(self, task, dependencies):
        raise AssertionError("No task may execute")

    def close(self):
        raise AssertionError("No runtime was opened")


class FusedCertificationTests(unittest.TestCase):
    def test_launch_order_is_not_a_tensor_completion_dependency(self):
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs()
        manifests = manifests_for(graphs)
        for graph in graphs.values():
            description = describe_rank_graph(graph)
            self.assertEqual(description.launch_dependencies["second"], ("first",))
            self.assertNotIn("first", description.dependencies["second"])
            self.assertEqual(description.fused_tasks["first"], contract())
            self.assertIsNotNone(description.scheduling)
        certified = certify_distributed_graphs(mesh, graphs, manifests)
        for rank, graph in certified.items():
            self.assertIsNot(graph, graphs[rank])
            self.assertIsNone(graphs[rank].fused_certificate)
            self.assertEqual(graph.fused_certificate, graph.execution_signature())

    def test_explicit_data_dependency_is_preserved_inside_launch_cohort(self):
        graph = paired_graphs()[0]
        graph.tasks["second"] = replace(graph.tasks["second"], dependencies=("first",))
        description = describe_rank_graph(graph)
        self.assertIn("first", description.dependencies["second"])
        self.assertIn("first", description.launch_dependencies["second"])

    def test_every_member_of_previous_cohort_precedes_every_member_of_next(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(max_in_flight=16))
        graph.add(Task("legacy.before", Lane.COMM, must_not_execute, communication_order=0))
        graph.add(fused_task("a", 1, Lane.COMPUTE))
        graph.add(fused_task("b", 2, Lane.AUX_COMPUTE))
        next_domain = contract(domain="test.other.v1")
        graph.add(fused_task("c", 3, Lane.COMM, specification=next_domain))
        graph.add(fused_task("d", 4, Lane.COMPUTE, specification=next_domain))
        graph.add(Task("legacy.after", Lane.COMM, must_not_execute, communication_order=5))
        dependencies = graph.effective_dependencies()
        for key in ("a", "b"):
            self.assertIn("legacy.before", dependencies[key])
        self.assertNotIn("a", dependencies["b"])
        for key in ("c", "d"):
            self.assertTrue({"a", "b"} <= set(dependencies[key]))
        self.assertTrue({"c", "d"} <= set(dependencies["legacy.after"]))

    def test_physical_lane_fifo_remains_a_completion_dependency(self):
        graph = paired_graphs()[0]
        graph.tasks["second"] = replace(graph.tasks["second"], lane=Lane.COMPUTE)
        self.assertIn("first", describe_rank_graph(graph).dependencies["second"])

    def test_resource_waves_include_ordinary_local_work(self):
        graph = TaskGraph(scheduling=SchedulingPolicy(capacities={"staging": 1}, max_in_flight=8))
        graph.add(Task("00.local_copy", Lane.CPU, must_not_execute, resources={"staging": 1}))
        graph.add(fused_task("first", 0, Lane.COMPUTE, resources={"staging": 1}))
        graph.add(fused_task("second", 1, Lane.AUX_COMPUTE, resources={"staging": 1}))
        dependencies = describe_rank_graph(graph).dependencies
        self.assertIn("00.local_copy", dependencies["first"])
        self.assertIn("first", dependencies["second"])

    def test_in_flight_limit_is_part_of_certified_admission(self):
        narrow = paired_graphs(max_in_flight=1)[0]
        wide = paired_graphs(max_in_flight=2)[0]
        self.assertIn("first", describe_rank_graph(narrow).dependencies["second"])
        self.assertNotIn("first", describe_rank_graph(wide).dependencies["second"])
        self.assertNotEqual(narrow.execution_signature(), wide.execution_signature())

    def test_opposed_physical_waits_are_rejected_despite_matching_protocols(self):
        # Each completion-only rank description is acyclic. The physical waits
        # become impossible once matching remote operations and launch order are
        # considered together; a manifest signature check alone cannot find it.
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs()
        manifests = manifests_for(graphs)
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        descriptions[0] = replace(descriptions[0], dependencies={"first": (), "second": ("first",)})
        descriptions[1] = replace(descriptions[1], dependencies={"first": ("second",), "second": ()})
        for description in descriptions.values():
            deterministic_topological_order(description.dependencies)
        validate_manifests(mesh.groups(), manifests)
        with self.assertRaisesRegex(ValueError, "cycle"):
            validate_joint_graphs(mesh, descriptions, manifests)

    def test_missing_rank_and_protocol_signature_mismatch_are_rejected(self):
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs()
        manifests = manifests_for(graphs)
        with self.assertRaisesRegex(ValueError, "every global rank"):
            certify_distributed_graphs(mesh, {0: graphs[0]}, manifests)
        changed = dict(manifests)
        changed[1] = (replace(manifests[1][0], fused=contract(signature="tensor[8]:float32")),
                      manifests[1][1])
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            certify_distributed_graphs(mesh, graphs, changed)
        changed[1] = ()
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            certify_distributed_graphs(mesh, graphs, changed)

    def test_task_contract_must_equal_manifest_contract(self):
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs()
        manifests = manifests_for(graphs)
        graphs[0].tasks["first"] = replace(graphs[0].tasks["first"],
                                          fused=contract(signature="another algorithm"))
        with self.assertRaisesRegex(ValueError, "contract differs"):
            certify_distributed_graphs(mesh, graphs, manifests)

    def test_local_certification_requires_the_gathered_local_description(self):
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs()
        manifests = manifests_for(graphs)
        descriptions = {rank: describe_rank_graph(graph) for rank, graph in graphs.items()}
        certified = certify_rank_graph(mesh, 0, graphs[0], descriptions, manifests)
        self.assertEqual(certified.fused_certificate, certified.execution_signature())
        graphs[0].tasks["second"] = replace(graphs[0].tasks["second"], lane=Lane.COMPUTE)
        with self.assertRaisesRegex(ValueError, "Local graph differs"):
            certify_rank_graph(mesh, 0, graphs[0], descriptions, manifests)

    def test_certificate_mutation_and_runtime_budget_change_fail_before_actions(self):
        mesh = ParallelMesh(2, 1)
        graphs = paired_graphs(resources={"slot": 1}, capacities={"slot": 2})
        certified = certify_distributed_graphs(mesh, graphs, manifests_for(graphs))[0]
        for changes in ({"lane": Lane.COMM}, {"resources": {"slot": 2}}, {"priority": 9},
                        {"fused": contract(signature="changed")}):
            with self.subTest(changes=changes):
                changed = certified.copy()
                changed.tasks["first"] = replace(changed.tasks["first"], **changes)
                backend = NeverRunBackend()
                with self.assertRaisesRegex(ValueError, "certification"):
                    Executor(backend, capacities={"slot": 2}, max_in_flight=8).run(changed)
                self.assertEqual(backend.validations, 0)
        added = certified.copy()
        added.add(Task("local", Lane.CPU, must_not_execute))
        self.assertIsNone(added.fused_certificate)
        changed_policy = certified.copy()
        changed_policy.scheduling = SchedulingPolicy(capacities={"slot": 2}, max_in_flight=9)
        backend = NeverRunBackend()
        with self.assertRaisesRegex(ValueError, "certification"):
            Executor(backend, capacities={"slot": 2}, max_in_flight=9).run(changed_policy)
        self.assertEqual(backend.validations, 0)
        for limits in ({"capacities": {"slot": 3}, "max_in_flight": 8},
                       {"capacities": {"slot": 2}, "max_in_flight": 9}):
            with self.subTest(limits=limits):
                backend = NeverRunBackend()
                with self.assertRaisesRegex(ValueError, "certified scheduling policy"):
                    Executor(backend, **limits).run(certified)
                self.assertEqual(backend.validations, 0)

    def test_unsupported_partial_completion_and_external_progress_are_rejected(self):
        for values in ({"completion": "local_only"}, {"completion": "phased"},
                       {"progress": "needs_later_task"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(contract(), **values)
        graph = TaskGraph()
        graph.add(fused_task("first", 0, Lane.COMPUTE))
        with self.assertRaisesRegex(ValueError, "SchedulingPolicy"):
            graph.validate()

    def test_legacy_p2p_keeps_completion_order_without_scheduling_policy(self):
        mesh = ParallelMesh(2, 1)
        graphs = {}
        manifests = {}
        for rank in range(2):
            graph = TaskGraph()
            graph.add(Task("first", Lane.COMM, must_not_execute, communication_order=0))
            graph.add(Task("second", Lane.COMM, must_not_execute, communication_order=1))
            graphs[rank] = graph
            manifests[rank] = (
                CommunicationCall(0, "world", "send" if rank == 0 else "recv",
                                  (4,), "float32", peer=1 - rank),
                CommunicationCall(1, "world", "recv" if rank == 0 else "send",
                                  (4,), "float32", peer=1 - rank),
            )
            self.assertIn("first", describe_rank_graph(graph).dependencies["second"])
        validate_joint_graphs(mesh, {rank: describe_rank_graph(graph) for rank, graph in graphs.items()},
                              manifests)


if __name__ == "__main__":
    unittest.main()

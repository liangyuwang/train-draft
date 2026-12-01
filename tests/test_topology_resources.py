"""Topology admission-envelope definitions; no runtime execution in development."""
from types import SimpleNamespace
import unittest

from tierweave.core import CommunicationCall, GroupSpec, Lane, MemoryDomain, ParallelMesh, ParameterPlacement, ResourceTopology, Task, TaskGraph, TopologyLink
from tierweave.core.fused import FusedOpContract, SchedulingPolicy
from tierweave.training import EngineConfig, InvocationDescription, ParameterDescription, RankDescription, TrainingDescription, compile_training_preview
from tierweave.training.topology import bind_topology_resources


def mesh_with_links(links=(), *, size=2):
    topology = ResourceTopology({rank: rank for rank in range(size)},
        tuple(MemoryDomain(f"rank{rank}", (rank,)) for rank in range(size)), links)
    return ParallelMesh.from_logical_shape(expert_dp_degree=size, topology=topology)


def task_graph(*tasks, capacities=None):
    graph = TaskGraph(scheduling=None if capacities is None else SchedulingPolicy(capacities))
    for key, lane, order, resources in tasks:
        graph.add(Task(key, lane, lambda _: None, communication_order=order, resources=resources))
    return graph


def bind(graph, mesh, manifest=(), *, rank=0, layout=None, cpu_buckets=None, device_type="cuda"):
    bind_topology_resources(graph, rank=rank, mesh=mesh, layout=layout, manifest=manifest,
                            cpu_buckets={} if cpu_buckets is None else cpu_buckets, device_type=device_type)


class TopologyResourceTests(unittest.TestCase):
    def test_p2p_uses_direction_and_merges_whole_task_claims(self):
        mesh = mesh_with_links((TopologyLink("device", 0, 1, transport="nvlink", resources=("fabric",)),
                                TopologyLink("device", 1, 0, resources=("reverse",))))
        graph = task_graph(("send", Lane.COMM, 0, {"fabric": 2, "adapter": 1}),
                           capacities={"fabric": 2, "adapter": 1})
        bind(graph, mesh, (CommunicationCall(0, "world", "send", (4,), "float32", peer=1),))
        self.assertEqual(dict(graph.tasks["send"].resources), {"fabric": 2, "adapter": 1})
        receiving = task_graph(("recv", Lane.COMM, 0, {}), capacities={"fabric": 1})
        bind(receiving, mesh, (CommunicationCall(0, "world", "recv", (4,), "float32", peer=0),), rank=1)
        self.assertEqual(dict(receiving.tasks["recv"].resources), {"fabric": 1})

    def test_collective_envelopes_require_complete_paths_and_deduplicate_resources(self):
        call = CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32")
        partial = mesh_with_links((TopologyLink("device", 0, 1, resources=("fabric",)),), size=3)
        graph = task_graph(("reduce", Lane.COMM, 0, {}), capacities={"fabric": 1})
        before = graph.tasks["reduce"]
        with self.assertRaisesRegex(ValueError, "require complete device paths"):
            bind(graph, partial, (call,))
        self.assertIs(graph.tasks["reduce"], before)
        complete = mesh_with_links(tuple(TopologyLink("device", a, b, resources=("fabric",))
                                        for a in range(3) for b in range(3) if a != b), size=3)
        bind(graph, complete, (call,))
        self.assertEqual(dict(graph.tasks["reduce"].resources), {"fabric": 1})

    def test_cpu_hierarchy_uses_actual_local_and_representative_subgroups(self):
        pairs = ((0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 0))
        mesh = mesh_with_links(size=4)
        topology = mesh_with_links(tuple(TopologyLink("cpu", a, b, resources=("cpu_fabric",))
                                        for a, b in pairs), size=4).topology
        hierarchy = SimpleNamespace(
            local_groups=(GroupSpec("local0", "cpu", (0, 1)), GroupSpec("local1", "cpu", (2, 3))),
            representative_group=GroupSpec("representatives", "cpu", (0, 2)))
        layout = SimpleNamespace(topology=topology, groups=(), buffers_for_rank=lambda _: (), hierarchy=lambda _: hierarchy)
        graph = task_graph(("reduce", Lane.CPU_COMM, 0, {}), capacities={"cpu_fabric": 1})
        bind(graph, mesh, (CommunicationCall(0, "world", "reduce", (4,), "float32", root=0, domain="cpu"),),
             layout=layout, cpu_buckets={"reduce": "bucket"})
        self.assertEqual(dict(graph.tasks["reduce"].resources), {"cpu_fabric": 1})

    def test_dma_claims_only_rank_local_pinned_paths_and_skips_cpu_execution(self):
        mesh = mesh_with_links((TopologyLink("h2d", 0, 0, resources=("pcie",)),
                                TopologyLink("d2h", 0, 0, resources=("pcie",)),
                                TopologyLink("h2d", 1, 0, resources=("remote_dma",))))
        for device_type in ("cpu", "cuda"):
            graph = task_graph(("load", Lane.H2D, None, {}), ("copy", Lane.D2H, None, {}),
                               capacities={"pcie": 1})
            bind(graph, mesh, device_type=device_type)
            for task in graph.tasks.values():
                self.assertEqual(dict(task.resources), {"pcie": 1} if device_type == "cuda" else {})

    def test_cpu_accesses_use_buffer_locations_and_conservatively_cover_cpu_tasks(self):
        mesh = mesh_with_links((TopologyLink("cpu", 0, 1, resources=("memory_fabric",)),
                                TopologyLink("cpu", 1, 0, resources=("memory_fabric",)),
                                TopologyLink("cpu", 0, 0, resources=("local_memory",))))
        buffers = tuple(SimpleNamespace(location="cpu", cpu_location=lambda _, target=target: target)
                        for target in (0, 1))
        layout = SimpleNamespace(topology=mesh.topology, groups=(), buffers_for_rank=lambda _: buffers)
        graph = task_graph(("stage", Lane.CPU, None, {}), ("reduce", Lane.CPU_COMM, None, {}),
                           ("compute", Lane.COMPUTE, None, {}),
                           capacities={"memory_fabric": 1, "local_memory": 1})
        bind(graph, mesh, layout=layout)
        for key in ("stage", "reduce"):
            self.assertEqual(dict(graph.tasks[key].resources), {"memory_fabric": 1, "local_memory": 1})
        self.assertFalse(graph.tasks["compute"].resources)
        partial = mesh_with_links((TopologyLink("cpu", 0, 1, resources=("memory_fabric",)),))
        layout.topology = partial.topology
        with self.assertRaisesRegex(ValueError, "CPU allocation access"):
            bind(graph, mesh, layout=layout)

    def test_claims_require_policy_and_capacity_but_unknown_paths_invent_nothing(self):
        call = CommunicationCall(0, "world", "send", (4,), "float32", peer=1)
        mesh = mesh_with_links((TopologyLink("device", 0, 1, resources=("fabric",)),))
        for capacities, message in ((None, "explicit SchedulingPolicy"), ({}, "scheduling capacity")):
            graph = task_graph(("send", Lane.COMM, 0, {}), capacities=capacities)
            original = graph.tasks["send"]
            with self.assertRaisesRegex(ValueError, message):
                bind(graph, mesh, (call,))
            self.assertIs(graph.tasks["send"], original)
        graph = task_graph(("send", Lane.COMM, 0, {}))
        bind(graph, mesh_with_links(), (call,))
        self.assertFalse(graph.tasks["send"].resources)

    def test_cpu_only_backend_claims_memory_on_every_lane_and_uses_cpu_communication(self):
        links = (TopologyLink("cpu", 0, 0, resources=("cpu_memory",)),
                 TopologyLink("h2d", 0, 0, resources=("pcie",)),
                 *(TopologyLink(kind, a, b, resources=(resource,))
                   for kind, resource in (("cpu", "cpu_network"), ("device", "nvlink"))
                   for a, b in ((0, 1), (1, 0))))
        mesh = mesh_with_links(links)
        layout = SimpleNamespace(topology=mesh.topology, groups=(), buffers_for_rank=lambda _: (
            SimpleNamespace(location="cpu", cpu_location=lambda _: 0),))
        graph = task_graph(("compute", Lane.COMPUTE, None, {}), ("optimizer", Lane.OPTIMIZER, None, {}),
                           ("load", Lane.H2D, None, {}), ("copy", Lane.D2H, None, {}),
                           ("collective", Lane.COMM, 0, {}), capacities={"cpu_memory": 1, "cpu_network": 1})
        bind(graph, mesh, (CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32"),),
             layout=layout, device_type="cpu")
        for key, task in graph.tasks.items():
            self.assertEqual(dict(task.resources), {"cpu_memory": 1, "cpu_network": 1}
                             if key == "collective" else {"cpu_memory": 1})

    def test_cpu_and_device_traffic_share_existing_local_admission_resources(self):
        links = tuple(TopologyLink(kind, a, b, resources=("nic",))
                      for kind in ("cpu", "device") for a, b in ((0, 1), (1, 0)))
        mesh = mesh_with_links(links)
        graph = task_graph(("cpu", Lane.CPU_COMM, 0, {}), ("device", Lane.COMM, 1, {}), capacities={"nic": 1})
        bind(graph, mesh, (CommunicationCall(0, "world", "all_reduce_sum", (4,), "float32", domain="cpu"),
                           CommunicationCall(1, "world", "send", (4,), "float32", peer=1)))
        graph.validate()
        dependencies = graph.effective_dependencies()
        self.assertTrue("cpu" in dependencies["device"] or "device" in dependencies["cpu"])

    def test_fused_contract_and_manual_demands_survive_topology_binding(self):
        mesh = mesh_with_links(tuple(TopologyLink("device", a, b, resources=("fabric",))
                                    for a, b in ((0, 1), (1, 0))))
        contract = FusedOpContract("adapter/v1", "world", "shape", ordering="launch", launch_domain="adapter")
        graph = TaskGraph(scheduling=SchedulingPolicy({"fabric": 1, "sm": 2}))
        graph.add(Task("fused", Lane.COMPUTE, lambda _: None, resources={"sm": 2},
                       communication_order=0, fused=contract))
        bind(graph, mesh, (CommunicationCall(0, "world", "fused", (), "fused", fused=contract),))
        self.assertIs(graph.tasks["fused"].fused, contract)
        self.assertEqual(dict(graph.tasks["fused"].resources), {"sm": 2, "fabric": 1})

    def test_training_preview_uses_the_same_binding_and_exports_claims(self):
        mesh = mesh_with_links((TopologyLink("h2d", 0, 0, resources=("pcie",)),), size=1)
        description = TrainingDescription(mesh,
            (ParameterDescription(ParameterPlacement("weight", 0, "dense_dp/0", 0, (4, 4), "float32")),),
            (RankDescription(0, (InvocationDescription("block", ("weight",)),)),), (),
            microbatches=1, scheduling=SchedulingPolicy({"pcie": 1}))
        preview = compile_training_preview(description, config=EngineConfig(prefetch_depth=1, optimizer_window=1))
        tasks = preview.to_dict()["ranks"][0]["tasks"]
        transfers = [task for task in tasks if task["lane"] == "h2d"]
        self.assertTrue(transfers)
        self.assertTrue(all(task["resources"] == {"pcie": 1} for task in transfers))


if __name__ == "__main__":
    unittest.main()

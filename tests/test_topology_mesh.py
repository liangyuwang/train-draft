"""Logical mesh/topology separation; static-authored definitions, not executed."""
from dataclasses import replace
import pickle
from types import SimpleNamespace
import unittest

from tierweave.compiler import describe_execution_plan
from tierweave.core import GroupSpec, Lane, ParallelMesh, Task, TaskGraph, TensorSpec, validate_manifests
from tierweave.training.parameter_contracts import ParameterPlacement
from tierweave.core.topology import ResourceTopology
from tierweave.training import PipelineGraphBuilder, StageCallbacks, plan_joint_communication


def pipeline_metadata(mesh, rank=0):
    communicator = SimpleNamespace(groups=SimpleNamespace(mesh=mesh, rank=rank))
    builder = PipelineGraphBuilder(mesh, rank,
        tuple(TensorSpec((2, 4), "float32") for _ in range(mesh.pp_degree - 1)), communicator)
    return builder.build(3, StageCallbacks(lambda *_: None, lambda *_: None),
                         input_fn=lambda _: None, loss_grad_fn=lambda *_: None,
                         synchronize_step=False)


class LogicalMeshTests(unittest.TestCase):
    def test_legacy_mesh_keeps_coordinates_groups_and_physical_host_defaults(self):
        legacy = ParallelMesh(4, 2, 2)
        explicit = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2,
                                                   topology=legacy.topology)
        self.assertEqual(legacy.shape, (2, 2, 2))
        self.assertIsNone(legacy.logical_shape)
        self.assertEqual(legacy.ep_degree, legacy.gpus_per_node)
        self.assertEqual(dict(legacy.rank_hosts), {rank: rank // 2 for rank in range(8)})
        self.assertEqual(legacy.groups(), explicit.groups())
        self.assertEqual(hash(legacy), hash(ParallelMesh(4, 2, 2)))
        self.assertEqual([legacy.coordinates(rank) for rank in range(8)],
                         [explicit.coordinates(rank) for rank in range(8)])
        extra = GroupSpec("module/custom", "module", (0, 3))
        self.assertEqual(replace(legacy, extra_groups=(extra,)).groups()[-1], extra)
        reshaped = replace(legacy, pp_degree=4)
        self.assertEqual(reshaped.shape, (1, 4, 2))
        self.assertEqual(reshaped.topology, legacy.topology)

    def test_logical_axes_do_not_infer_hosts_or_cpu_sharing(self):
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2)
        self.assertIsNone(mesh.nodes)
        self.assertIsNone(mesh.gpus_per_node)
        self.assertIsNone(mesh.topology)
        self.assertEqual(mesh.rank_hosts, {})
        self.assertEqual(mesh.dense_dp_degree, 4)
        # A pipeline can be entirely inside one physical host.
        topology = ResourceTopology.from_hosts({rank: 7 for rank in range(8)})
        local = replace(mesh, topology=topology)
        self.assertEqual(set(local.rank_hosts.values()), {7})
        self.assertEqual(local.groups(), mesh.groups())

    def test_rank_permutation_preserves_logical_peers_and_sorted_collective_order(self):
        rank_order = (7, 2, 0, 5, 4, 1, 3, 6)
        topology = ResourceTopology.from_hosts({rank: rank // 4 for rank in range(8)})
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2,
                                               rank_order=rank_order, topology=topology)
        self.assertEqual(mesh.rank(0, 0, 0), 7)
        self.assertEqual(mesh.rank(0, 1, 0), 0)
        self.assertEqual(mesh.group_for_rank("pp", 7).ranks, (0, 7))
        self.assertEqual(mesh.group_for_rank("ep", 7).ranks, (2, 7))
        self.assertEqual({mesh.rank_hosts[rank] for rank in (2, 7)}, {0, 1})
        for rank in range(mesh.world_size):
            self.assertEqual(mesh.rank(*mesh.coordinates(rank)), rank)
        for group in mesh.groups():
            self.assertEqual(group.ranks, tuple(sorted(group.ranks)))
        restored = pickle.loads(pickle.dumps(mesh))
        self.assertEqual(restored, mesh)
        self.assertEqual(hash(restored), hash(mesh))
        self.assertEqual(restored.topology.signature, topology.signature)

    def test_invalid_shapes_orders_and_topology_coverage_are_rejected(self):
        for shape in ((0, 2, 2), (1, True, 2), (1, 2), "122"):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                ParallelMesh(pp_degree=2, logical_shape=shape)
        with self.assertRaises(ValueError):
            ParallelMesh(1, 2, logical_shape=(True, 1, 2))
        with self.assertRaises(ValueError):
            ParallelMesh(pp_degree=1, logical_shape=(1, 2, 2))
        for order in ((0, 0, 2, 3), (0, 1, 2), (0, 1, 2, 4), (False, 1, 2, 3)):
            with self.subTest(order=order), self.assertRaises(ValueError):
                ParallelMesh.from_logical_shape(expert_dp_degree=1, pp_degree=2, ep_degree=2,
                                               rank_order=order)
        with self.assertRaises(TypeError):
            ParallelMesh.from_logical_shape(expert_dp_degree=1, rank_order="0")
        with self.assertRaises(ValueError):
            ParallelMesh.from_logical_shape(expert_dp_degree=1, pp_degree=2,
                                           topology=ResourceTopology.from_hosts({0: 0}))

    def test_pipeline_and_joint_communication_follow_logical_mapping(self):
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=2, pp_degree=2, ep_degree=2,
                                               rank_order=(7, 2, 0, 5, 4, 1, 3, 6))
        plans = [pipeline_metadata(mesh, rank) for rank in range(mesh.world_size)]
        reference = plans[0].manifests
        validate_manifests(mesh.groups(), reference)
        for plan in plans:
            self.assertEqual(plan.manifests, reference)
        for rank, calls in reference.items():
            replica, stage, lane = mesh.coordinates(rank)
            for call in calls:
                peers = tuple(message.peer for message in call.transfers) if call.operation == "batch_p2p" else (
                    (call.peer,) if call.operation in {"send", "recv"} else ())
                for peer in peers:
                    other = mesh.coordinates(peer)
                    self.assertEqual((other[0], other[2]), (replica, lane))
                    self.assertEqual(abs(other[1] - stage), 1)
        parameters = tuple(ParameterPlacement(
            f"stage{stage}.weight", stage, f"dense_dp/{stage}",
            mesh.group_for_rank("dense_dp", mesh.rank(0, stage, 0)).ranks[0], (4, 4), "float32",
        ) for stage in range(mesh.pp_degree))
        joint = plan_joint_communication(mesh, plans[0], parameters, microbatches=3,
                                         parameter_order=tuple(parameter.key for parameter in parameters))
        validate_manifests(mesh.groups(), joint.manifests)

    def test_preview_exports_logical_mapping_and_independent_topology(self):
        topology = ResourceTopology.from_hosts({0: 4, 1: 4})
        mesh = ParallelMesh.from_logical_shape(expert_dp_degree=1, pp_degree=2,
                                               rank_order=(1, 0), topology=topology)
        graph = TaskGraph()
        graph.add(Task("metadata", Lane.CPU, lambda _: None))
        document = describe_execution_plan({0: graph}, mesh=mesh).to_dict()["mesh"]
        self.assertEqual(document["logical_shape"], [1, 2, 1])
        self.assertEqual(document["rank_order"], [1, 0])
        self.assertIsNone(document["nodes"])
        self.assertEqual(document["topology"], topology.to_dict())


if __name__ == "__main__":
    unittest.main()

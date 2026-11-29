"""Pure-Python communication-plan validation; no PyTorch installation needed."""
import unittest

from tierweave.core import CommunicationCall, GroupSpec, ParallelMesh, validate_manifests


class MeshTests(unittest.TestCase):
    def test_ep_edp_dense_and_pipeline_are_distinct(self):
        mesh = ParallelMesh(nodes=8, gpus_per_node=8, pp_degree=2)
        self.assertEqual(mesh.expert_dp_degree, 4)
        self.assertEqual(mesh.dense_dp_degree, 32)
        self.assertEqual(mesh.group_for_rank("ep", 17).ranks, tuple(range(16, 24)))
        self.assertEqual(mesh.group_for_rank("expert_dp", 17).ranks, (1, 17, 33, 49))
        self.assertEqual(mesh.group_for_rank("pp", 17).ranks, (17, 25))
        self.assertEqual(mesh.group_for_rank("dense_dp", 17).size, 32)

    def test_coordinates_round_trip(self):
        for pp in (1, 2, 4, 8):
            mesh = ParallelMesh(8, 8, pp)
            for rank in range(mesh.world_size):
                self.assertEqual(mesh.rank(*mesh.coordinates(rank)), rank)

    def test_full_pipeline_keeps_dense_dp_inside_node(self):
        mesh = ParallelMesh(8, 8, 8)
        self.assertEqual(mesh.group_for_rank("expert_dp", 23).ranks, (23,))
        self.assertEqual(mesh.group_for_rank("dense_dp", 23).ranks, tuple(range(16, 24)))

    def test_invalid_mesh_rejected(self):
        for dimensions in ((0, 8, 1), (8, 0, 1), (8, 8, 3)):
            with self.assertRaises(ValueError):
                ParallelMesh(*dimensions)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.groups = (GroupSpec("world", "world", (0, 1)),)

    def call(self, order=0, **kwargs):
        options = dict(group="world", operation="all_reduce_sum", shape=(4,), dtype="float32")
        options.update(kwargs)
        return CommunicationCall(order, **options)

    def test_same_collective_plan_is_valid(self):
        call = self.call()
        validate_manifests(self.groups, {0: (call,), 1: (call,)})

    def test_missing_rank_and_mismatched_dtype_fail(self):
        with self.assertRaisesRegex(ValueError, "every global rank"):
            validate_manifests(self.groups, {0: (self.call(),)})
        with self.assertRaisesRegex(ValueError, "signature"):
            validate_manifests(self.groups, {0: (self.call(),), 1: (self.call(dtype="bfloat16"),)})

    def test_owner_is_global_and_must_match(self):
        groups = (GroupSpec("world", "world", (0, 1, 2, 3)), GroupSpec("subset", "expert_dp", (1, 3)))
        call = self.call(group="subset", operation="broadcast", root=3)
        validate_manifests(groups, {0: (), 1: (call,), 2: (), 3: (call,)})
        wrong = self.call(group="subset", operation="broadcast", root=0)
        with self.assertRaisesRegex(ValueError, "root"):
            validate_manifests(groups, {0: (), 1: (wrong,), 2: (), 3: (wrong,)})

    def test_order_mismatch_fails_before_nccl_launch(self):
        with self.assertRaisesRegex(ValueError, "order"):
            validate_manifests(self.groups, {0: (self.call(0),), 1: (self.call(1),)})
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            validate_manifests(self.groups, {0: (self.call(1), self.call(0)), 1: ()})

    def test_variable_all_to_all_checks_peer_counts(self):
        left = self.call(operation="all_to_all", shape=(5, 8), input_splits=(2, 3), output_splits=(2, 4))
        right = self.call(operation="all_to_all", shape=(5, 8), input_splits=(4, 1), output_splits=(3, 1))
        validate_manifests(self.groups, {0: (left,), 1: (right,)})
        wrong = self.call(operation="all_to_all", shape=(5, 8), input_splits=(4, 1), output_splits=(2, 2))
        with self.assertRaisesRegex(ValueError, "split mismatch"):
            validate_manifests(self.groups, {0: (left,), 1: (wrong,)})

    def test_pipeline_peers_must_agree_on_shape_and_direction(self):
        send = self.call(operation="send", peer=1)
        receive = self.call(operation="recv", peer=0)
        validate_manifests(self.groups, {0: (send,), 1: (receive,)})
        with self.assertRaisesRegex(ValueError, "P2P signature"):
            validate_manifests(self.groups, {0: (send,), 1: (self.call(operation="recv", peer=0, shape=(8,)),)})


if __name__ == "__main__":
    unittest.main()

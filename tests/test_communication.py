"""Pure-Python communication-plan validation; no PyTorch installation needed."""
import unittest
from unittest.mock import patch

import tierweave.core.communication as communication

from tierweave.core import CommunicationCall, GroupSpec, P2PMessage, ParallelMesh, validate_manifests


class MeshTests(unittest.TestCase):
    def test_explicit_module_groups_have_deterministic_creation_order(self):
        first = GroupSpec("module/a", "module_internal", (0, 2))
        second = GroupSpec("module/b", "module_internal", (1, 3))
        mesh = ParallelMesh(4, 1, 2, extra_groups=(second, first))
        self.assertEqual(mesh.extra_groups, (first, second))
        self.assertEqual(mesh.groups()[-2:], (first, second))
        call = CommunicationCall(0, first.name, "all_reduce_sum", (4,), "float32")
        validate_manifests(mesh.groups(), {0: (call,), 1: (), 2: (call,), 3: ()})

    def test_explicit_groups_reject_collisions_and_outside_ranks(self):
        for groups in ((GroupSpec("world", "custom", (0,)),),
                       (GroupSpec("module/a", "custom", (2,)),),
                       (GroupSpec("module/a", "custom", (1, 0)),),
                       (GroupSpec("a", "custom", (0,)), GroupSpec("a", "custom", (1,)))):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                ParallelMesh(2, 1, extra_groups=groups)
        with self.assertRaises(TypeError):
            ParallelMesh(2, 1, extra_groups=("not a GroupSpec",))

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

    def test_only_declared_peer_pairs_are_matched_in_group_order(self):
        group = GroupSpec("world", "world", tuple(reversed(range(1024))))
        common = self.call()
        manifests = dict.fromkeys(group.ranks, (common,))
        observed = []
        pairs = communication._peer_pairs

        def observe(spec, directed):
            for pair in pairs(spec, directed):
                observed.append(pair)
                yield pair

        with patch.object(communication, "_peer_pairs", new=observe):
            validate_manifests((group,), manifests)
            self.assertEqual(observed, [])
            manifests[0] += (self.call(1, operation="send", peer=4),
                             self.call(3, operation="recv", peer=900),
                             self.call(5, operation="recv", peer=4))
            manifests[4] += (self.call(7, operation="recv", peer=0), self.call(8, operation="send", peer=0))
            manifests[900] += (self.call(2, operation="send", peer=0),)
            validate_manifests((group,), manifests)
            self.assertEqual(observed, [(900, 0), (4, 0)])
        # Both declarations at the earlier endpoints disappear. Keep the first
        # diagnostic in group order even when only the later endpoint remains.
        manifests[4] = manifests[900] = (common,)
        with self.assertRaisesRegex(ValueError, "Unmatched P2P count: 900, 0"):
            validate_manifests((group,), manifests)

    def test_peer_streams_with_the_same_endpoints_stay_in_their_declared_groups(self):
        groups = (*self.groups, GroupSpec("extra", "pipeline", (0, 1)))
        send = self.call(1, operation="send", peer=1)
        recv = self.call(2, operation="recv", peer=0, group="extra")
        with self.assertRaisesRegex(ValueError, "Unmatched P2P count"):
            validate_manifests(groups, {0: (send,), 1: (recv,)})

    def test_bidirectional_exchange_is_one_atomic_completion(self):
        left = CommunicationCall(3, "world", "batch_p2p", (), "batch", transfers=(
            P2PMessage("send", 1, (2, 8), "bfloat16"),
            P2PMessage("recv", 1, (2, 8), "float32"),
        ))
        right = CommunicationCall(7, "world", "batch_p2p", (), "batch", transfers=(
            P2PMessage("recv", 0, (2, 8), "bfloat16"),
            P2PMessage("send", 0, (2, 8), "float32"),
        ))
        # Manifest preflight permits peer-local ordinal numbering, as for
        # individual P2P. Joint graph certification additionally aligns ordinals.
        validate_manifests(self.groups, {0: (left,), 1: (right,)})
        from dataclasses import replace

        for bad in (
            replace(right, transfers=right.transfers[::-1]),
            replace(right, transfers=(right.transfers[0], replace(right.transfers[1], shape=(4, 8)))),
            self.call(7, operation="recv", peer=0, shape=(2, 8), dtype="bfloat16"),
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "P2P batch"):
                validate_manifests(self.groups, {0: (left,), 1: (bad,)})

    def test_atomic_batch_declarations_reject_ambiguous_signatures(self):
        messages = [P2PMessage("send", 1, (4,), "float32"), P2PMessage("recv", 1, (4,), "float32")]
        call = CommunicationCall(0, "world", "batch_p2p", (), "batch", transfers=messages)
        messages.clear()
        self.assertEqual(len(call.transfers), 2)
        for transfers in ((), call.transfers[:1], (
            P2PMessage("send", 1, (4,), "float32"), P2PMessage("recv", 2, (4,), "float32"),
        )):
            with self.assertRaises(ValueError):
                CommunicationCall(0, "world", "batch_p2p", (), "batch", transfers=transfers)
        with self.assertRaisesRegex(ValueError, "Only batch_p2p"):
            CommunicationCall(0, "world", "send", (4,), "float32", peer=1, transfers=call.transfers)
        with self.assertRaisesRegex(ValueError, "signatures belong"):
            CommunicationCall(0, "world", "batch_p2p", (4,), "float32", transfers=call.transfers)


if __name__ == "__main__":
    unittest.main()

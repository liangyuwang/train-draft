"""Cross-rank communication dependency checks without a distributed runtime."""
import unittest

from tierweave.core import CommunicationCall, GroupSpec, ParallelMesh, validate_manifests


def p2p(order, direction, peer):
    return CommunicationCall(order, "world", direction, (2, 4), "float32", peer=peer)


class CommunicationCompositionTests(unittest.TestCase):
    def test_pairwise_matching_send_first_ring_is_rejected(self):
        groups = (GroupSpec("world", "world", (0, 1, 2)),)
        manifests = {
            0: (p2p(0, "send", 1), p2p(1, "recv", 2)),
            1: (p2p(0, "send", 2), p2p(1, "recv", 0)),
            2: (p2p(0, "send", 0), p2p(1, "recv", 1)),
        }
        with self.assertRaisesRegex(ValueError, "communication dependency cycle"):
            validate_manifests(groups, manifests)

    def test_collective_and_p2p_inversion_is_rejected(self):
        groups = (GroupSpec("world", "world", (0, 1)),)
        collective = CommunicationCall(2, "world", "all_reduce_sum", (1,), "float32")
        manifests = {
            0: (p2p(0, "send", 1), collective),
            1: (collective, p2p(3, "recv", 0)),
        }
        with self.assertRaisesRegex(ValueError, "communication dependency cycle"):
            validate_manifests(groups, manifests)

    def test_peer_local_orders_need_not_be_identical(self):
        groups = (GroupSpec("world", "world", (0, 1)),)
        manifests = {
            0: (p2p(3, "send", 1), p2p(5, "recv", 1), p2p(8, "send", 1)),
            1: (p2p(0, "recv", 0), p2p(1, "send", 0), p2p(2, "recv", 0)),
        }
        validate_manifests(groups, manifests)

    def test_valid_ring_with_ordered_matching_endpoints(self):
        groups = (GroupSpec("world", "world", (0, 1, 2)),)
        manifests = {
            0: (p2p(0, "send", 1), p2p(3, "recv", 2)),
            1: (p2p(1, "recv", 0), p2p(2, "send", 2)),
            2: (p2p(4, "recv", 1), p2p(5, "send", 0)),
        }
        validate_manifests(groups, manifests)

    def test_group_rank_must_exist_in_world(self):
        groups = (GroupSpec("world", "world", (0, 1)), GroupSpec("bad", "custom", (0, 2)))
        with self.assertRaisesRegex(ValueError, "declared world"):
            validate_manifests(groups, {0: (), 1: ()})

    def test_rank_and_dimension_types_are_integer(self):
        for values in ((True, 1, 1), (2, .5, 1), (2, 1, False)):
            with self.assertRaises(ValueError):
                ParallelMesh(*values)
        with self.assertRaises(ValueError):
            GroupSpec("world", "world", (0, True))
        with self.assertRaises(ValueError):
            CommunicationCall(True, "world", "send", (1,), "float32", peer=1)
        with self.assertRaises(ValueError):
            CommunicationCall(0, "world", "send", (1.5,), "float32", peer=1)
        with self.assertRaises(ValueError):
            ParallelMesh(1, 2).coordinates(True)


if __name__ == "__main__":
    unittest.main()

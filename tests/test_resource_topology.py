"""Topology metadata contracts; definitions only during source-only development."""
import json
import pickle
import unittest

from tierweave.core import MemoryDomain, ResourceTopology, TopologyLink


class ResourceTopologyTests(unittest.TestCase):
    def test_shared_domain_membership_does_not_follow_machine_boundaries(self):
        merged = ResourceTopology({0: 0, 1: 1}, (MemoryDomain("pool", (0, 1), "coherent"),))
        self.assertIs(merged.cpu_domain(0), merged.cpu_domain(1))
        split = ResourceTopology({0: 0, 1: 0}, (
            MemoryDomain("first", (0,)), MemoryDomain("second", (1,)),
        ))
        self.assertNotEqual(split.cpu_domain(0), split.cpu_domain(1))
        self.assertEqual(split.ranks, (0, 1))

    def test_physical_compatibility_adapter_and_immutable_control_exchange(self):
        hosts = {1: 7, 0: 7, 2: 8}
        topology = ResourceTopology.from_hosts(hosts)
        original = topology.signature
        hosts[0] = 99
        self.assertEqual(topology.cpu_domain(0).ranks, (0, 1))
        self.assertEqual(topology.cpu_domain(2).backend, "posix")
        with self.assertRaises(TypeError):
            topology.rank_hosts[0] = 99
        restored = pickle.loads(pickle.dumps(topology))
        self.assertEqual(restored.signature, original)
        self.assertEqual(hash(restored), hash(topology))
        self.assertEqual({topology: "metadata"}[restored], "metadata")
        document = topology.to_dict()
        json.dumps(document, allow_nan=False)
        document["cpu_domains"][0]["ranks"].clear()
        self.assertEqual(topology.signature, original)

    def test_domains_require_disjoint_rank_coverage_and_valid_capacity(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            ResourceTopology({}, (MemoryDomain("a", (0, 1)), MemoryDomain("b", (1,))))
        with self.assertRaisesRegex(ValueError, "ids must be unique"):
            ResourceTopology({}, (MemoryDomain("a", (0,)), MemoryDomain("a", (1,))))
        with self.assertRaisesRegex(ValueError, "outside"):
            ResourceTopology({1: 0}, (MemoryDomain("a", (0,)),))
        for size in (-1, True):
            with self.subTest(size=size), self.assertRaises(ValueError):
                MemoryDomain("a", (0,), capacity_bytes=size)

    def test_link_direction_cost_and_unknown_capabilities_are_explicit(self):
        path = TopologyLink("h2d", 0, 1, 1000, 0.25)
        topology = ResourceTopology({0: 0, 1: 1}, (MemoryDomain("pool", (0, 1), "coherent"),), (path,))
        self.assertIs(topology.link("h2d", 0, 1), path)
        self.assertIsNone(topology.link("d2h", 1, 0))
        self.assertIsNone(topology.link("device", 0, 1))
        self.assertEqual(path.transfer_seconds(500), 0.75)
        self.assertIsNone(TopologyLink("cpu", 0, 1).transfer_seconds(500))
        self.assertNotEqual(topology.signature, ResourceTopology(topology.rank_hosts, topology.cpu_domains).signature)
        with self.assertRaisesRegex(ValueError, "unique"):
            ResourceTopology(topology.rank_hosts, topology.cpu_domains, (path, path))
        with self.assertRaisesRegex(ValueError, "declared ranks"):
            ResourceTopology(topology.rank_hosts, topology.cpu_domains, (TopologyLink("cpu", 0, 2),))
        for bandwidth in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(bandwidth=bandwidth), self.assertRaises((TypeError, ValueError)):
                TopologyLink("h2d", 0, 0, bandwidth)


if __name__ == "__main__":
    unittest.main()

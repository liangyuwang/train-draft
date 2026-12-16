"""One forward pass of unequal sharded blocks, using only declared sizes and times."""
from dataclasses import replace
import unittest

from tierweave.training.planning import InfeasiblePlacementError, InvocationProfile, ShardedWeightPlanner
from tests.test_hsdp_preview import hybrid_mesh
from tests.test_sliced_preview import GROUP, MIB, description


class ShardedWindowTests(unittest.TestCase):
    def test_unequal_blocks_trade_wait_for_live_views(self):
        sizes = (128, 1024, 256)
        layout = description(*((mib * MIB // 4,) for mib in sizes), size=64).layout_plan
        planner = ShardedWeightPlanner(layout)
        a = InvocationProfile("A", ("w0",), .001, 0)
        b = InvocationProfile("B", ("w1",), .008, 0)
        c = InvocationProfile("C", ("w2",), .001, 0)

        def plan(*calls, **options):
            timings = {"A": .002, "B": .004, "C": .002}
            return planner.plan(calls, rank=63, gather_seconds=timings, **options)

        baseline = plan(a, b, c)
        self.assertEqual({planner.plan((a, b, c), rank=r).shard_bytes for r in range(64)}, {22 * MIB})
        self.assertEqual(baseline.persistent_bytes, 88 * MIB)  # master, gradient, two moments
        self.assertEqual(baseline.peak_live_weight_bytes, 1024 * MIB)
        self.assertAlmostEqual(baseline.wait_seconds, .008)
        overlap = plan(a, b, c, prefetch=True)
        self.assertEqual([w.weight_bytes for w in overlap.windows], [n * MIB for n in sizes])
        self.assertEqual(overlap.peak_live_weight_bytes, 1280 * MIB)
        self.assertAlmostEqual(overlap.windows[1].wait_seconds, .003)
        self.assertAlmostEqual(overlap.wait_seconds, .005)

        slow = replace(a, forward_seconds=.008)
        self.assertAlmostEqual(plan(slow, b, c, prefetch=True).wait_seconds, .002)
        capped = plan(slow, b, c, prefetch=True, max_sharded_weight_bytes=1152 * MIB)
        self.assertEqual([w.prefetched for w in capped.windows], [False, True, False])
        self.assertEqual(capped.peak_live_weight_bytes, 1152 * MIB)
        self.assertEqual(capped.windows[1].wait_seconds, 0)
        self.assertAlmostEqual(capped.windows[2].wait_seconds, .002)
        reordered = plan(b, slow, c, prefetch=True, max_sharded_weight_bytes=1152 * MIB)
        self.assertEqual([w.invocation_id for w in reordered.windows], ["B", "A", "C"])
        self.assertEqual([w.prefetched for w in reordered.windows], [False, True, True])
        self.assertEqual(reordered.shard_bytes, baseline.shard_bytes)
        self.assertEqual(reordered.peak_live_weight_bytes, 1152 * MIB)
        self.assertAlmostEqual(reordered.wait_seconds, .004)

        split = plan(a, b, c, max_gather_bytes=64 * MIB)
        self.assertEqual([w.gather_rounds for w in split.windows], [2, 16, 4])
        self.assertEqual([w.max_gather_input_bytes for w in split.windows], [MIB] * 3)
        self.assertEqual(split.peak_live_weight_bytes, baseline.peak_live_weight_bytes)
        self.assertEqual(split.wait_seconds, baseline.wait_seconds)
        with self.assertRaises(InfeasiblePlacementError):
            plan(a, b, c, max_gather_bytes=64 * MIB, max_sharded_weight_bytes=1024 * MIB - 1)

    def test_tied_retained_views_charge_padding_per_use_and_valid_shards_once(self):
        planner = ShardedWeightPlanner(description((5,)).layout_plan)
        first = InvocationProfile("first", ("w0",), .01, 0, activation_policy="retain")
        calls = (first, replace(first, id="second"), replace(first, id="last", activation_policy="recompute"))
        plan = planner.plan(calls, rank=1, max_gather_bytes=13,
                            gather_seconds={"first": .002, "last": .001})
        self.assertEqual((plan.shard_bytes, plan.persistent_bytes), (8, 32))
        self.assertEqual(plan.peak_live_weight_bytes, 72)
        self.assertEqual(plan.windows[-1].live_weight_bytes, 72)
        # Each round must fit one FP32 value from each participant.
        self.assertEqual([w.gather_rounds for w in plan.windows], [3, 3, 3])
        self.assertIsNone(plan.windows[1].wait_seconds)
        self.assertIsNone(plan.wait_seconds)
        for cap in ({"max_sharded_weight_bytes": 71}, {"max_gather_bytes": 7}):
            with self.subTest(cap=cap), self.assertRaises(InfeasiblePlacementError):
                planner.plan(calls, rank=1, **cap)

    def test_empty_shard_still_gathers_but_local_hybrid_row_does_not(self):
        layout = description((1,), size=4).layout_plan
        calls = (InvocationProfile("use", ("w0",), 0, 0),)

        def plan(degree):
            return ShardedWeightPlanner(layout, hybrid_groups={GROUP: hybrid_mesh(degree)[1]}).plan(calls, rank=3)

        empty = plan(2)
        self.assertEqual((empty.shard_bytes, empty.persistent_bytes, empty.peak_live_weight_bytes), (0, 0, 8))
        self.assertEqual(empty.windows[0].gather_rounds, 1)
        self.assertIsNone(empty.wait_seconds)
        local = plan(1)
        self.assertEqual((local.shard_bytes, local.persistent_bytes, local.peak_live_weight_bytes), (4, 16, 4))
        self.assertEqual((local.windows[0].gather_rounds, local.wait_seconds), (0, 0))

    def test_multiple_keys_share_a_view_window_but_gather_separately(self):
        planner = ShardedWeightPlanner(description((5,), (3,)).layout_plan)
        calls = (InvocationProfile("both", ("w0", "w1"), 0, 0),)
        plan = planner.plan(calls, rank=1, max_gather_bytes=16)
        window, = plan.windows
        self.assertEqual((plan.shard_bytes, plan.persistent_bytes), (12, 48))
        self.assertEqual((window.weight_bytes, window.gather_rounds, window.max_gather_input_bytes), (40, 3, 8))

    def test_invalid_profiles_limits_and_measurements_are_rejected(self):
        planner = ShardedWeightPlanner(description((5,)).layout_plan)
        use = InvocationProfile("use", ("w0",), .001, 0)
        for calls in ((), (None,), (use, use), (replace(use, parameters=("missing",)),)):
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                planner.plan(calls, rank=0)
        for options in ({"rank": 2}, {"rank": False}, {"prefetch": 1}, {"max_sharded_weight_bytes": -1},
                        {"max_gather_bytes": True}, {"gather_seconds": []}, {"gather_seconds": {"other": .01}},
                        {"gather_seconds": {"use": "1"}}, {"gather_seconds": {"use": True}},
                        {"gather_seconds": {"use": float("nan")}}, {"gather_seconds": {"use": -.01}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                planner.plan((use,), **{"rank": 0, **options})

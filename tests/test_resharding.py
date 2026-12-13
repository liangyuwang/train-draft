"""Metadata-only resharding semantics across layouts, namespaces and replicas."""
from dataclasses import FrozenInstanceError, replace
from itertools import product
import subprocess
import sys
import unittest

from tierweave.core.parameter_sharding import ParameterShard
from tierweave.resharding import Copy, Layout, Piece, ReshardPlan, Shard, Slot, TensorLayout, plan_reshard


def tensor(shape, *shards, identity=("weight",), dtype="float32"):
    return TensorLayout(identity, shape, dtype, shards)


class ReshardingTests(unittest.TestCase):
    def test_cross_axis_qkv_has_correct_local_offsets_and_bounded_target(self):
        # Two TP ranks hold concatenated Q, K and V head slices. The receiver
        # owns only the right two columns of the global matrix.
        shape = (12, 4)
        sources = []
        for rank in range(2):
            ranges = tuple((4 * i + rank * 2, 4 * i + rank * 2 + 2) for i in range(3))
            shard = ParameterShard("qkv", shape, 0, ranges)
            sources.append(Shard.from_parameter_shard(shard, (Slot(rank, "qkv"),)))
        dst = Slot(0, "renamed")
        target = Shard.from_parameter_shard(ParameterShard("out", shape, 1, ((2, 4),)), (dst,))
        plan = plan_reshard(Layout((tensor(shape, *sources),)), Layout((tensor(shape, target),)))
        self.assertEqual(len(plan.copies), 6)
        actual = {}
        for copy in plan.copies:
            self.assertEqual(copy.extent, (2, 2))
            source, = copy.source_slots
            self.assertEqual(copy.target_slot, dst)
            for i, j in product(range(2), repeat=2):
                row, col = copy.source_offset[0] + i, copy.source_offset[1] + j
                global_row = row // 2 * 4 + source.participant * 2 + row % 2
                target_point = copy.target_offset[0] + i, copy.target_offset[1] + j
                self.assertNotIn(target_point, actual)
                actual[target_point] = (global_row, col)
        self.assertEqual(actual, {(i, j): (i, j + 2) for i in range(12) for j in range(2)})
        self.assertIn(Copy(("weight",), (Slot(0, "qkv"),), (2, 2), dst, (4, 0), (2, 2)), plan.copies)

    def test_multidimensional_tiles_and_explicit_local_reordering(self):
        # A rank holds two diagonally opposite quadrants in reverse global order.
        src = Slot(4, "a")
        diagonal = Shard((4, 2), (Piece((2, 2), (0, 0), (2, 2)),
                                  Piece((0, 0), (2, 0), (2, 2))), (src,))
        targets = (Slot(0, "crop"), Slot(9, "crop"))
        dst = Shard((2, 1), (Piece((1, 1), (0, 0), (1, 1)),
                             Piece((2, 2), (1, 0), (1, 1))), targets)
        plan = plan_reshard(Layout((tensor((4, 4), diagonal),)), Layout((tensor((4, 4), dst),)))
        self.assertEqual(plan.copies, tuple(
            Copy(("weight",), (src,), source, slot, dest, (1, 1))
            for slot in targets for source, dest in (((3, 1), (0, 0)), ((0, 0), (1, 0)))
        ))

    def test_replica_candidates_and_target_copy_order_are_deterministic(self):
        shape = (4,)
        src = Shard.full(shape, (Slot(9, "copy"), Slot(2, "src")))
        dst = Shard.full(shape, (Slot(7, "recv"), Slot(1, "out")))
        extra = tensor((), Shard.full((), (Slot(1, "step"),)), identity=("optimizer", "step"))
        source = Layout((extra, tensor(shape, src)))
        target = Layout((tensor(shape, dst),))
        plan = plan_reshard(source, target)
        self.assertEqual(plan, ReshardPlan(tuple(Copy(("weight",), src.slots, (0,), slot, (0,), shape)
                                                 for slot in dst.slots)))
        reverse = Layout((tensor(shape, replace(src, slots=src.slots[::-1])), extra))
        self.assertEqual(plan_reshard(reverse, target), plan)
        self.assertEqual(plan_reshard(source, Layout(())), ReshardPlan(()))

    def test_equivalent_mapping_ignores_replica_slots_and_piece_boundaries(self):
        original = Shard((4, 2), (Piece((3, 1), (0, 0), (4, 2)),), (Slot(1, "a"),))
        by_rows = Shard((4, 2), (Piece((3, 1), (0, 0), (2, 2)),
                                 Piece((5, 1), (2, 0), (2, 2))), (Slot(2, "b"),))
        by_columns = Shard((4, 2), (Piece((3, 1), (0, 0), (4, 1)),
                                    Piece((3, 2), (0, 1), (4, 1))), (Slot(0, "c"),))
        self.assertTrue(original.same_mapping(by_rows))
        self.assertTrue(by_rows.same_mapping(by_columns))
        reversed_rows = replace(by_rows, pieces=(Piece((3, 1), (2, 0), (2, 2)),
                                                  Piece((5, 1), (0, 0), (2, 2))))
        self.assertFalse(by_columns.same_mapping(reversed_rows))

    def test_scalar_and_disjoint_endpoint_namespaces(self):
        # The same label on both sides may refer to unrelated physical tensors.
        slot = Slot(0, "same")
        shape = ()
        layout = Layout((tensor(shape, Shard.full(shape, (slot,))),))
        plan = plan_reshard(layout, layout)
        self.assertEqual(plan.copies, (Copy(("weight",), (slot,), (), slot, (), ()),))
        self.assertEqual(Shard.from_parameter_shard(ParameterShard("x", ()), (slot,)),
                         Shard.full(shape, (slot,)))

    def test_partial_and_missing_source_regions(self):
        shape = (4,)
        subset = Shard((2,), (Piece((1,), (0,), (2,)),), (Slot(8, "subset"),))
        partial = Layout((tensor(shape, subset),))
        full = Layout((tensor(shape, Shard.full(shape, (Slot(0, "full"),))),))
        self.assertEqual(len(plan_reshard(partial, partial).copies), 1)
        with self.assertRaisesRegex(ValueError, "coverage"):
            plan_reshard(partial, full)
        with self.assertRaisesRegex(ValueError, "Missing source"):
            plan_reshard(Layout(()), full)
        for changed in (replace(full.tensors[0], id=("other",)),
                        replace(full.tensors[0], dtype="bfloat16"),
                        replace(full.tensors[0], global_shape=(6,))):
            with self.subTest(target=changed), self.assertRaises(ValueError):
                plan_reshard(full, Layout((changed,)))

    def test_ambiguous_source_overlap_rejected_and_distinct_destinations_covered(self):
        left = Shard((3,), (Piece((0,), (0,), (3,)),), (Slot(0, "left"),))
        right = Shard((3,), (Piece((1,), (0,), (3,)),), (Slot(1, "right"),))
        overlapped = Layout((tensor((4,), left, right),))
        full = Layout((tensor((4,), Shard.full((4,), (Slot(0, "src"),))),))
        with self.assertRaisesRegex(ValueError, "Overlapping source"):
            plan_reshard(overlapped, full)
        self.assertEqual([copy.source_offset for copy in plan_reshard(full, overlapped).copies], [(0,), (1,)])

    def test_layout_rejects_bad_local_coverage_global_bounds_and_slot_reuse(self):
        slot = Slot(0, "a")
        with self.assertRaisesRegex(ValueError, "complete local shape"):
            Shard((5,), (Piece((0,), (0,), (2,)),), (slot,))
        with self.assertRaisesRegex(ValueError, "overlap in local"):
            Shard((4,), (Piece((0,), (0,), (2,)), Piece((2,), (1,), (2,))), (slot,))
        with self.assertRaisesRegex(ValueError, "overlap in global"):
            Shard((4,), (Piece((0,), (0,), (2,)), Piece((1,), (2,), (2,))), (slot,))
        with self.assertRaisesRegex(ValueError, "outside global"):
            tensor((3,), Shard.full((4,), (slot,)))
        original = tensor((4,), Shard.full((4,), (slot,)))
        with self.assertRaisesRegex(ValueError, "Duplicate slot"):
            Layout((original, replace(original, id=("other",))))
        with self.assertRaisesRegex(ValueError, "Duplicate tensor identity"):
            Layout((original, original))

    def test_records_are_immutable_and_validate_coordinates(self):
        layout = Layout([tensor([4], Shard.full([4], [Slot(0, "w")]), identity=["weight"])])
        self.assertEqual(layout.tensors[0].global_shape, (4,))
        with self.assertRaises(FrozenInstanceError):
            layout.tensors = ()
        for offset, local, extent in (((-1,), (0,), (1,)), ((0,), (0,), (0,)),
                                      ((True,), (0,), (1,)), ((), (0,), (1,))):
            with self.subTest(piece=(offset, local, extent)), self.assertRaises(ValueError):
                Piece(offset, local, extent)
        with self.assertRaises(ValueError):
            Shard.full((1,), ())
        with self.assertRaises(ValueError):
            Slot(True, "a")

    def test_import_is_runtime_independent(self):
        command = ("import sys, tierweave.resharding\n"
                   "assert all(k not in sys.modules for k in "
                   "('torch', 'tierweave.runtime', 'tierweave.training', 'tierweave.inference'))")
        result = subprocess.run([sys.executable, "-B", "-c", command], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

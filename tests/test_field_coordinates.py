"""Geometry checks use only logical shapes, offsets and transfer order."""
from dataclasses import replace
from itertools import product
from math import prod
import unittest

from tierweave.core.parameter_sharding import ParameterShard
from tierweave.core.storage import ParameterRegion, StorageArena
from tierweave.resharding import Piece
from tierweave.training.state.field_coordinates import (
    FieldSlice, field_pieces, local_interval, split_transfer, validate_coverage,
)


class FieldCoordinateTests(unittest.TestCase):
    def test_disjoint_qkv_rows_use_local_offsets_in_both_directions(self):
        shard = ParameterShard("qkv", (12, 4), 0, ((0, 2), (4, 6), (8, 10)))
        middle = Piece((4, 0), (2, 0), (2, 4))
        self.assertEqual(field_pieces(shard, 8, 16), (middle,))
        self.assertEqual(local_interval(shard, (middle,)), (8, 16))
        crossing = (Piece((1, 3), (1, 3), (1, 1)), middle, Piece((8, 0), (4, 0), (1, 1)))
        self.assertEqual(field_pieces(shard, 7, 17), crossing)
        self.assertEqual(local_interval(shard, reversed(crossing)), (7, 17))
        self.assertEqual(local_interval(shard, field_pieces(shard)), (0, 24))

    def test_cut_partway_through_a_row_and_scalar(self):
        shard = ParameterShard("w", (5, 3))
        pieces = (Piece((0, 0), (0, 0), (2, 3)), Piece((2, 0), (2, 0), (1, 2)))
        self.assertEqual(field_pieces(shard, 0, 8), pieces)
        self.assertEqual(local_interval(shard, pieces), (0, 8))
        self.assertEqual(local_interval(shard, field_pieces(shard, 8)), (8, 15))
        scalar = ParameterShard("counter", ())
        self.assertEqual(field_pieces(scalar), (Piece((), (), ()),))
        self.assertEqual(local_interval(scalar, field_pieces(scalar)), (0, 1))
        self.assertEqual(field_pieces(scalar, 1, 1), ())
        with self.assertRaisesRegex(ValueError, "nonempty"):
            local_interval(scalar, ())

    def test_column_shards_stay_compressed_across_a_trillion_rows(self):
        rows = 10**12
        shard = ParameterShard("w", (rows, 12), 1, ((0, 2), (4, 6), (8, 10)))
        pieces = field_pieces(shard, 1, 6 * rows - 1)
        self.assertLessEqual(len(pieces), 9)
        self.assertIn(Piece((1, 4), (1, 2), (rows - 2, 2)), pieces)
        self.assertEqual(local_interval(shard, pieces), (1, 6 * rows - 1))

    def test_every_cut_of_a_small_three_dimensional_shard(self):
        # Independent pointwise oracle. Split the middle axis, preserving both outer planes.
        shard = ParameterShard("w", (2, 6, 3), 1, ((1, 3), (5, 6)))
        local = list(product(range(2), range(3), range(3)))
        global_points = list(product(range(2), (1, 2, 5), range(3)))
        for start in range(len(local)):
            for stop in range(start + 1, len(local) + 1):
                pieces = field_pieces(shard, start, stop)
                actual = {}
                for piece in pieces:
                    for delta in product(*map(range, piece.extent)):
                        point = tuple(x + d for x, d in zip(piece.local_offset, delta))
                        self.assertNotIn(point, actual)
                        actual[point] = tuple(x + d for x, d in zip(piece.global_offset, delta))
                self.assertEqual(actual, dict(zip(local[start:stop], global_points[start:stop])))
                self.assertEqual(local_interval(shard, pieces), (start, stop))

    def test_inverse_rejects_overlaps_holes_and_bad_translations(self):
        shard = ParameterShard("w", (6, 4), 0, ((0, 2), (4, 6)))
        first = Piece((0, 0), (0, 0), (1, 4))
        second = Piece((1, 0), (1, 0), (1, 4))
        self.assertEqual(local_interval(shard, [first, second]), (0, 8))
        for pieces, reason in (
            ((first, first), "overlap"),
            ((first, Piece((4, 0), (2, 0), (1, 4))), "gap"),
            ((replace(first, extent=(3, 4)),), "outside"),
            ((replace(second, local_offset=(0, 0)),), "local coordinates"),
            ((Piece((0,), (0,), (4,)),), "rank"),
        ):
            with self.subTest(pieces=pieces), self.assertRaisesRegex(ValueError, reason):
                local_interval(shard, pieces)

    def test_five_plus_seven_cuts_cross_storage_keys_in_transfer_order(self):
        a, b = ParameterShard("a", (5,)), ParameterShard("b", (7,))
        fields = {"x": b, "z": a}
        arena = StorageArena("transfer", "float32", 12, (0,), (
            ParameterRegion("z", 0, 5, (5,)), ParameterRegion("x", 5, 7, (7,))), "device")
        left, right = split_transfer(arena, fields, 0, 6), split_transfer(arena, fields, 6, 12)
        self.assertEqual(left, (FieldSlice("z", 0, 5, (Piece((0,), (0,), (5,)),)),
                                FieldSlice("x", 0, 1, (Piece((0,), (0,), (1,)),))))
        self.assertEqual(right, (FieldSlice("x", 1, 7, (Piece((1,), (1,), (6,)),)),))
        for key, shard in fields.items():
            cuts = [local_interval(shard, part.pieces) for part in left + right if part.key == key]
            validate_coverage(cuts, prod(shard.local_shape))
        self.assertEqual(split_transfer(arena, fields, 0, 5), left[:1])
        self.assertEqual(split_transfer(arena, fields, 12, 12), ())
        with self.assertRaisesRegex(ValueError, "padding"):
            split_transfer(arena, fields, 6, 13)

    def test_exact_coverage_is_independent_of_padding_and_rank_order(self):
        validate_coverage([(3, 5), (5, 5), (0, 3)], 5)
        validate_coverage([], 0)
        for cuts, reason in (([(0, 3), (2, 5)], "overlap"), ([(0, 2), (3, 5)], "gap"),
                             ([(0, 4)], "gap"), ([(0, 6)], "padding")):
            with self.subTest(cuts=cuts), self.assertRaisesRegex(ValueError, reason):
                validate_coverage(cuts, 5)
        shard = ParameterShard("a", (8,), 0, ((2, 7),))
        for bounds in ((0, 6), (-1, 0), (2, 1), (True, 1), (0, 1.5)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                field_pieces(shard, *bounds)

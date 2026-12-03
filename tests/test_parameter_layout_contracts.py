"""Tensor-library-free physical layout metadata and scoped execution bindings."""
from dataclasses import FrozenInstanceError, replace
import unittest

from tierweave.core import ParameterPack, ParameterRegion, get_parameter_view
from tierweave.core.parameter_layout import bind_parameter_views, parameter_transfer_blocks


class ParameterLayoutContractTests(unittest.TestCase):
    def layout(self):
        return ParameterPack.from_shapes("qk", (("q", (2, 3)), ("k", (2, 3))),
                                         (2, 2, 3), permutation=(1, 2, 0), alignment_bytes=16)

    def test_binding_preserves_complete_units_and_round_trip_metadata(self):
        layout = self.layout()
        self.assertEqual(layout.keys, ("q", "k"))
        self.assertEqual(layout.numel, 12)
        self.assertEqual(layout.members[1].offset_elements, 6)
        bound = layout.bind({"q": "block.q", "k": "block.k"}, name="block.qk")
        self.assertEqual(bound.keys, ("block.q", "block.k"))
        document = bound.to_dict()
        restored = ParameterPack(document["name"], tuple(ParameterRegion(**member)
                                  for member in document["members"]), document["shape"],
                                  document["permutation"], document["alignment_bytes"])
        self.assertEqual(restored.signature, bound.signature)
        with self.assertRaises(FrozenInstanceError):
            bound.shape = (12,)

    def test_gaps_aliases_and_invalid_views_are_rejected(self):
        layout = self.layout()
        invalid = ({"members": ()}, {"name": " "}, {"shape": (11,)}, {"shape": (True, 12)},
                   {"permutation": (0, 0, 1)}, {"permutation": (0, 1)},
                   {"alignment_bytes": 3}, {"alignment_bytes": 512}, {"alignment_bytes": True},
                   {"members": (layout.members[0], replace(layout.members[1], offset_elements=7))},
                   {"members": (layout.members[0], replace(layout.members[1], key="q"))})
        for change in invalid:
            with self.subTest(change=change), self.assertRaises((ValueError, TypeError)):
                replace(layout, **change)
        with self.assertRaises(ValueError):
            layout.bind({"q": "shared", "k": "shared"})

    def test_nested_bindings_restore_on_exception_without_persistent_views(self):
        module, first, second = object(), object(), object()
        self.assertIsNone(get_parameter_view(module, "qk"))
        with bind_parameter_views({(id(module), "qk"): first}):
            self.assertIs(get_parameter_view(module, "qk"), first)
            with self.assertRaisesRegex(RuntimeError, "test"):
                with bind_parameter_views({(id(module), "qk"): second}):
                    self.assertIs(get_parameter_view(module, "qk"), second)
                    raise RuntimeError("test")
            self.assertIs(get_parameter_view(module, "qk"), first)
        self.assertIsNone(get_parameter_view(module, "qk"))

    def test_transfer_padding_uses_typed_offsets_and_preserves_pack_order(self):
        layout = ParameterPack.from_shapes("pack", (("a", (3, 3)), ("b", (3, 3))),
                                           (2, 3, 3), alignment_bytes=16)
        values = {"unpacked": (9, "float32"), "b": (9, "float32"),
                  "half": (3, "float16"), "a": (9, "float32")}
        self.assertEqual(parameter_transfer_blocks(values, (layout,)), (
            ("unpacked", 9, "float32"), ("half", 3, "float16"),
            (None, 3, "float32"), ("a", 18, "float32"),
        ))
        with self.assertRaisesRegex(ValueError, "one dtype"):
            parameter_transfer_blocks({**values, "b": (9, "float16")}, (layout,))


if __name__ == "__main__":
    unittest.main()

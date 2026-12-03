"""Complete, unknown, nested and aliased layout declarations at the adapter boundary."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest import mock


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
class UniversalParameterLayoutTests(unittest.TestCase):
    def setUp(self):
        import torch
        from tierweave.core.parameter_layout import declare_parameter_layout
        from tierweave.runtime.weights import WeightLease
        from tierweave.training.adapters.functional import FunctionalBlock

        self.torch, self.declare = torch, declare_parameter_layout
        self.Lease, self.Block = WeightLease, FunctionalBlock
        torch.manual_seed(57)

    def adapter(self, module, **kwargs):
        return self.Block(module, {name: name for name, _ in module.named_parameters(remove_duplicate=False)}, **kwargs)

    def packed_module(self, *, complete=True, alias=False):
        torch, declare = self.torch, self.declare
        from tierweave.core.parameter_layout import ParameterPack, get_parameter_view

        class Expert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(3, 3, bias=False)
                self.up = torch.nn.Linear(3, 3, bias=False)
                declare(self, "test.expert.direct.v1")

        class Packed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.expert = Expert()
                if alias:
                    self.alias = self.expert.gate.weight
                self.layout = ParameterPack.from_shapes("projections", (
                    ("expert.gate.weight", (3, 3)), ("expert.up.weight", (3, 3))), (2, 3, 3))
                if complete:
                    declare(self, "test.outer.packed.v1", packs=(self.layout,))

            def parameter_layouts(self):
                return (self.layout,)

            def forward(self, value):
                packed = get_parameter_view(self, "projections")
                if packed is None:
                    packed = torch.stack((self.expert.gate.weight, self.expert.up.weight))
                gate, up = torch.nn.functional.linear(value, packed.reshape(6, 3)).chunk(2, -1)
                output = gate.sigmoid() * up
                return output + torch.nn.functional.linear(value, self.alias) if alias else output

        return Packed()

    def test_direct_injection_checks_shape_stride_without_allocating_or_hashing(self):
        torch = self.torch
        from tierweave.core.parameter_layout import ParameterLayoutContract

        module = self.declare(torch.nn.Linear(3, 3), "test.linear.direct.v1")
        block = self.adapter(module)
        contract = dict(block.parameter_layout_contracts)[""]
        self.assertIsInstance(contract, ParameterLayoutContract)
        self.assertEqual(contract.kind, "direct")
        self.assertEqual(block.parameter_layouts, ())
        values = {name: parameter.detach().clone() for name, parameter in module.named_parameters()}
        lease = self.Lease(values, tuple(values), 0)
        with mock.patch.object(module, "named_parameters", side_effect=AssertionError("hot-path parameter walk")), \
                mock.patch("tierweave.training.adapters.layouts.sha256", side_effect=AssertionError("hot-path hashing")), \
                mock.patch("torch.empty", side_effect=AssertionError("allocation")), \
                mock.patch("torch.Tensor.clone", side_effect=AssertionError("copy")):
            parameters, unique, views, layouts = block._parameters(lease, grad=True)
        self.assertFalse(views)
        self.assertFalse(layouts)
        for key in values:
            self.assertEqual(parameters[key].data_ptr(), values[key].data_ptr())
            self.assertIs(parameters[key], unique[key])
        for invalid in (values["weight"].t(), torch.ones(2, 3)):
            bad = self.Lease({**values, "weight": invalid}, tuple(values), 0)
            with self.assertRaisesRegex(ValueError, "Direct parameter.*contiguous"):
                block._parameters(bad, grad=True)

    def test_known_empty_unknown_and_legacy_packs_stay_distinct(self):
        torch = self.torch
        unknown = self.adapter(torch.nn.Identity())
        empty = self.adapter(self.declare(torch.nn.Identity(), "test.empty.v1"))
        legacy = self.adapter(self.packed_module(complete=False))
        self.assertIsNone(dict(unknown.parameter_layout_contracts)[""])
        self.assertEqual(dict(empty.parameter_layout_contracts)[""].direct, ())
        self.assertEqual(dict(empty.parameter_layout_contracts)[""].packs, ())
        self.assertIsNone(dict(legacy.parameter_layout_contracts)[""])
        self.assertEqual(len(legacy.parameter_layouts), 1)
        self.assertEqual(unknown.parameter_layouts, ())
        self.assertEqual(empty.parameter_layouts, ())

    def test_explicit_unknown_disables_own_legacy_packs_but_keeps_known_descendants(self):
        torch = self.torch
        for method in (False, True):
            with self.subTest(method=method):
                module = self.packed_module(complete=False)
                legacy = self.adapter(module)
                self.assertEqual(len(legacy.parameter_layouts), 1)
                if method:
                    module.parameter_layout_contract = lambda: None
                else:
                    self.declare(module, None)
                with self.assertRaisesRegex(RuntimeError, "declarations changed"):
                    legacy._check_layout_declarations()
                block = self.adapter(module)
                self.assertIsNone(dict(block.parameter_layout_contracts)[""])
                self.assertEqual(block.parameter_layouts, ())
        outer = self.declare(torch.nn.Sequential(self.packed_module()), None)
        block = self.adapter(outer)
        self.assertIsNone(dict(block.parameter_layout_contracts)[""])
        self.assertEqual(len(block.parameter_layouts), 1)

    def test_declaration_and_unknown_module_replacement_are_detected(self):
        torch = self.torch
        for original, replacement in ((None, "test.known.v1"), ("test.known.v1", None),
                                      ("test.known.v1", "test.changed.v2")):
            with self.subTest(original=original, replacement=replacement):
                module = self.declare(torch.nn.Identity(), original)
                block = self.adapter(module)
                self.declare(module, replacement)
                with self.assertRaisesRegex(RuntimeError, "declarations changed"):
                    block._parameters(self.Lease({}, (), 0), grad=False)
        module = torch.nn.Sequential(torch.nn.Identity())
        block = self.adapter(module)
        module[0] = torch.nn.Identity()
        with self.assertRaisesRegex(RuntimeError, "declarations changed"):
            block._parameters(self.Lease({}, (), 0), grad=False)

    def test_collection_revalidates_snapshot_before_providing_planner_metadata(self):
        from tierweave.training.adapters.layouts import collect_parameter_layouts

        module = self.packed_module()
        block = self.adapter(module)
        invocation = SimpleNamespace(block=block)
        with mock.patch.object(block, "validate_parameter_layouts", wraps=block.validate_parameter_layouts) as validate:
            self.assertEqual(collect_parameter_layouts((invocation, invocation)), block.parameter_layouts)
        self.assertEqual(validate.call_count, 1)
        self.declare(module, "test.changed.packed.v2", packs=(module.layout,))
        with self.assertRaisesRegex(RuntimeError, "declarations changed"):
            collect_parameter_layouts((invocation,))

    def test_complete_contract_cannot_hide_nested_packed_requirements(self):
        torch = self.torch
        for known_child in (False, True):
            with self.subTest(known_child=known_child):
                outer = torch.nn.Sequential(self.packed_module(complete=known_child))
                self.declare(outer, "test.outer.direct.v1")
                with self.assertRaisesRegex(ValueError, "cannot hide nested parameter packs"):
                    self.adapter(outer)
        outer = torch.nn.Sequential(self.packed_module())
        block = self.adapter(outer)  # Unknown wrapper may expose the known child's complete pack.
        self.assertIsNone(dict(block.parameter_layout_contracts)[""])
        self.assertEqual(len(block.parameter_layouts), 1)

    def test_tied_direct_aliases_share_one_injected_leaf(self):
        torch = self.torch
        module = torch.nn.Module()
        module.left = torch.nn.Linear(3, 3, bias=False)
        module.right = module.left
        self.declare(module, "test.tied.direct.v1")
        block = self.Block(module, {"left.weight": "shared", "right.weight": "shared"})
        weight = module.left.weight.detach().clone()
        parameters, unique, _, _ = block._parameters(self.Lease({"shared": weight}, ("shared",), 0), grad=True)
        self.assertEqual(tuple(unique), ("shared",))
        self.assertIs(parameters["left.weight"], parameters["right.weight"])
        self.assertEqual(block._direct_parameter_views, (("shared", (3, 3)),))

    def test_shared_store_key_cannot_have_conflicting_direct_shapes(self):
        torch = self.torch
        module = torch.nn.Module()
        module.a = torch.nn.Parameter(torch.ones(2, 3))
        module.b = torch.nn.Parameter(torch.ones(3, 2))
        self.declare(module, "test.conflicting.direct.v1")
        with self.assertRaisesRegex(ValueError, "matching shapes"):
            self.Block(module, {"a": "shared", "b": "shared"})

    def test_nested_direct_and_packed_alias_match_reference_both_policies(self):
        torch = self.torch
        from tierweave.runtime.parameter_layout import split_packed

        class Sink:
            def __init__(self):
                self.gradients, self.packed = {}, 0

            def parameter_version(self, key):
                return 0

            def accumulate(self, key, gradient):
                self.gradients[key] = gradient

            def accumulate_packed(self, layout, gradient):
                self.packed += 1
                self.gradients.update(split_packed(gradient, layout))

        for policy in ("retain", "recompute"):
            for alias in (False, True):
                with self.subTest(policy=policy, alias=alias):
                    module = self.packed_module(alias=alias)
                    names = {name: name for name, _ in module.named_parameters(remove_duplicate=False)}
                    if alias:
                        names["alias"] = names["expert.gate.weight"]
                    block = self.Block(module, names, activation_policy=policy)
                    layout, = block.parameter_layouts
                    storage = torch.stack((module.expert.gate.weight, module.expert.up.weight)).detach()
                    lease = self.Lease(split_packed(storage, layout), layout.keys, 0, parameter_layouts=(layout,))
                    value = torch.randn(4, 3, requires_grad=True)
                    dy = torch.randn_like(value)
                    expected = module(value)
                    expected_gradients = torch.autograd.grad(expected, (value, module.expert.gate.weight,
                                                                        module.expert.up.weight), dy)
                    sink = Sink()
                    with mock.patch("torch.stack", side_effect=AssertionError("planned path packed weights")):
                        record = block.forward(value.detach(), lease, 0)
                        actual_input = block.backward(record, dy, lease, sink)
                    torch.testing.assert_close(record.output, expected)
                    torch.testing.assert_close(actual_input, expected_gradients[0])
                    torch.testing.assert_close(sink.gradients["expert.gate.weight"], expected_gradients[1])
                    torch.testing.assert_close(sink.gradients["expert.up.weight"], expected_gradients[2])
                    self.assertEqual(sink.packed, 1)
                    record.release()


if __name__ == "__main__":
    unittest.main()
